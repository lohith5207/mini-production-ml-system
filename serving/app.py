"""FastAPI online inference service.

Run:  uvicorn serving.app:app --host 127.0.0.1 --port 8000
Endpoints:
    GET  /health          liveness + which models are loaded
    POST /predict         one transaction  -> Prediction
    POST /predict/batch   up to 1000       -> BatchResponse
    GET  /metrics         in-process system metrics (counts, fallback rate, latency p50/p95/p99)
"""
import logging
import time
from collections import deque
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.predictor import Predictor
from serving.schemas import BatchRequest, BatchResponse, Health, Prediction, Transaction

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load artifacts ONCE at startup, not per request.
    STATE["predictor"] = Predictor()
    STATE["started"] = time.time()
    STATE["latencies_ms"] = deque(maxlen=10_000)
    STATE["counts"] = {"requests": 0, "predictions": 0, "degraded": 0, "validation_errors": 0, "errors": 0}
    yield
    STATE.clear()


app = FastAPI(title="Credit-card fraud scoring", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Process-Time-ms"] = f"{ms:.3f}"
    if request.url.path.startswith("/predict") and "counts" in STATE:
        STATE["counts"]["requests"] += 1
        STATE["latencies_ms"].append(ms)
    return response


@app.exception_handler(RequestValidationError)
async def on_validation_error(request: Request, exc: RequestValidationError):
    if "counts" in STATE:
        STATE["counts"]["validation_errors"] += 1
    errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "validation_error", "detail": errors})


@app.exception_handler(Exception)
async def on_unexpected_error(request: Request, exc: Exception):
    logging.getLogger("fraud.api").exception("unhandled error")
    if "counts" in STATE:
        STATE["counts"]["errors"] += 1
    return JSONResponse(status_code=500, content={"error": "internal_error"})


def _score(transactions: list[Transaction]) -> list[dict]:
    out = STATE["predictor"].predict([t.model_dump() for t in transactions])
    STATE["counts"]["predictions"] += len(out)
    STATE["counts"]["degraded"] += sum(p["degraded"] for p in out)
    return out


@app.get("/health", response_model=Health)
def health():
    p: Predictor = STATE["predictor"]
    return Health(status="ok" if p.primary is not None else "degraded", model_version=p.version,
                  primary_loaded=p.primary is not None, fallback_loaded=p.fallback is not None,
                  uptime_s=round(time.time() - STATE["started"], 1))


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    return _score([tx])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    t0 = time.perf_counter()
    preds = _score(req.transactions)
    return BatchResponse(predictions=preds, count=len(preds),
                         latency_ms=round((time.perf_counter() - t0) * 1000, 3))


@app.get("/metrics")
def metrics():
    lat = np.array(STATE["latencies_ms"]) if STATE["latencies_ms"] else np.array([0.0])
    c = STATE["counts"]
    return {
        **c,
        "fallback_rate": round(c["degraded"] / c["predictions"], 4) if c["predictions"] else 0.0,
        "latency_ms": {q: round(float(np.percentile(lat, v)), 3) for q, v in (("p50", 50), ("p95", 95), ("p99", 99))},
        "window": int(len(STATE["latencies_ms"])),
    }
