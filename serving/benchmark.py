"""Phase 4 - latency / throughput benchmark + robustness probe against the real HTTP server.
"""
import argparse
import json
import platform
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, FIGURES_DIR, PROCESSED_DIR, RAW_FEATURES, REPORTS_DIR, ROOT


def pct(a) -> dict:
    a = np.asarray(a)
    return {"n": int(a.size), "mean": round(float(a.mean()), 3),
            **{f"p{q}": round(float(np.percentile(a, q)), 3) for q in (50, 95, 99)},
            "max": round(float(a.max()), 3)}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server():
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "serving.app:app", "--host", "127.0.0.1",
                             "--port", str(port), "--log-level", "warning"], cwd=ROOT)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                return proc, url
        except httpx.HTTPError:
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("server did not start")


def timed_post(client: httpx.Client, path: str, payload) -> tuple[float, int]:
    t0 = time.perf_counter()
    r = client.post(path, json=payload)
    return (time.perf_counter() - t0) * 1000, r.status_code


def robustness_cases(base: dict) -> list[tuple[str, object]]:
    many_missing = {**base, **{f"V{i}": None for i in range(1, 10)}}
    no_amount = {k: v for k, v in base.items() if k != "Amount"}
    return [
        ("valid", base),
        ("2 missing PCA features (null)", {**base, "V3": None, "V9": None}),
        ("9 missing PCA features", many_missing),
        ("missing required Amount", no_amount),
        ("negative Amount", {**base, "Amount": -10}),
        ("string in numeric field", {**base, "V1": "abc"}),
        ("unknown extra field", {**base, "merchant": "X"}),
        ("extreme outlier Amount=999999, V1=-80", {**base, "Amount": 999_999, "V1": -80}),
        ("empty object", {}),
        ("JSON array instead of object", [base]),
    ]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--url")
    args = ap.parse_args(argv)

    rows = pd.read_parquet(PROCESSED_DIR / "test.parquet")[RAW_FEATURES].sample(
        args.n, replace=len(pd.read_parquet(PROCESSED_DIR / "test.parquet")) < args.n, random_state=0)
    payloads = [{k: float(v) for k, v in r.items()} for r in rows.to_dict("records")]

    proc, url = (None, args.url) if args.url else start_server()
    out = {"env": {"python": platform.python_version(), "platform": platform.platform(),
                   "cpu": platform.processor(), "server": "uvicorn, 1 worker", "url": url}}
    try:
        with httpx.Client(base_url=url, timeout=10) as c:
            for p in payloads[:50]:                      # warm-up (not measured)
                c.post("/predict", json=p)

            seq = [timed_post(c, "/predict", p) for p in payloads]
            out["sequential_single"] = pct([ms for ms, _ in seq]) | {
                "errors": sum(s != 200 for _, s in seq),
                "throughput_rps": round(len(seq) / (sum(ms for ms, _ in seq) / 1000), 1)}

            t0 = time.perf_counter()
            with ThreadPoolExecutor(args.concurrency) as ex:
                conc = list(ex.map(lambda p: timed_post(c, "/predict", p), payloads))
            wall = time.perf_counter() - t0
            out["concurrent_single"] = pct([ms for ms, _ in conc]) | {
                "concurrency": args.concurrency, "errors": sum(s != 200 for _, s in conc),
                "throughput_rps": round(len(conc) / wall, 1)}

            out["batch"] = {}
            for size in (100, 1000):
                batch = {"transactions": payloads[:size]}
                lat = [timed_post(c, "/predict/batch", batch)[0] for _ in range(20)]
                out["batch"][str(size)] = pct(lat) | {
                    "records_per_sec": round(size / (np.median(lat) / 1000), 0)}

            out["robustness"] = [{"case": name, "status": c.post("/predict", json=body).status_code}
                                 for name, body in robustness_cases(payloads[0])]
            out["server_metrics"] = c.get("/metrics").json()
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=10)

    # Pure model compute (no HTTP) to separate model cost from serving overhead.
    model = joblib.load(ARTIFACTS_DIR / "model.joblib")
    one = rows.iloc[[0]]
    for _ in range(20):
        model.predict_proba(one)
    lat = []
    for i in range(min(args.n, 500)):
        t0 = time.perf_counter()
        model.predict_proba(rows.iloc[[i]])
        lat.append((time.perf_counter() - t0) * 1000)
    out["in_process_model_single"] = pct(lat)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "benchmark.json").write_text(json.dumps(out, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.8))
    s = np.array([ms for ms, _ in seq])
    ax.hist(s, bins=60, color="steelblue")
    for q, col in ((50, "green"), (95, "orange"), (99, "red")):
        v = np.percentile(s, q)
        ax.axvline(v, color=col, ls="--", label=f"p{q} = {v:.2f} ms")
    ax.set(xlabel="End-to-end latency (ms)", ylabel="Requests",
           title=f"/predict sequential latency (n={len(s)})")
    ax.legend(); fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "latency_hist.png", dpi=150); plt.close(fig)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
