import copy

import pytest

from tests.conftest import requires_artifacts

pytestmark = requires_artifacts


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["primary_loaded"] and body["fallback_loaded"]


def test_predict_valid(client, valid_payload, model_card):
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["model_used"] == "primary" and body["degraded"] is False
    assert body["model_version"] == model_card["model_version"]
    assert body["is_fraud"] == (body["fraud_probability"] >= body["threshold"])


@pytest.mark.parametrize("mutate, reason", [
    (lambda p: p.pop("Amount"), "missing required field"),
    (lambda p: p.update(Amount=-5.0), "negative amount"),
    (lambda p: p.update(V1="abc"), "non-numeric feature"),
    (lambda p: p.update(Time=-1), "negative time"),
    (lambda p: p.update(unexpected=1), "unknown field"),
    (lambda p: [p.update({f"V{i}": None}) for i in range(1, 7)], "too many missing features"),
])
def test_predict_rejects_malformed(client, valid_payload, mutate, reason):
    payload = copy.deepcopy(valid_payload)
    mutate(payload)
    r = client.post("/predict", json=payload)
    assert r.status_code == 422, reason
    assert r.json()["error"] == "validation_error"


def test_predict_rejects_non_json(client):
    r = client.post("/predict", content=b"not json", headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_rejects_infinity(client, valid_payload):
    import json
    body = json.dumps({**valid_payload, "V1": float("inf")})  # serialises as bare Infinity
    assert "Infinity" in body
    r = client.post("/predict", content=body.encode(), headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert any("V1" in e["loc"] for e in r.json()["detail"])


def test_missing_values_tolerated(client, valid_payload):
    payload = {**valid_payload, "V3": None, "V7": None}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    assert r.json()["missing_features"] == 2


def test_extreme_amount_outlier(client, valid_payload):
    r = client.post("/predict", json={**valid_payload, "Amount": 999_999.0, "V1": -50.0})
    assert r.status_code == 200
    assert 0.0 <= r.json()["fraud_probability"] <= 1.0


def test_batch(client, sample_rows):
    from src.config import RAW_FEATURES
    txs = [{k: float(v) for k, v in row.items()} for row in sample_rows[RAW_FEATURES].to_dict("records")]
    r = client.post("/predict/batch", json={"transactions": txs})
    assert r.status_code == 200
    assert r.json()["count"] == len(txs)


def test_batch_size_limit(client, valid_payload):
    r = client.post("/predict/batch", json={"transactions": [valid_payload] * 1001})
    assert r.status_code == 422


def test_metrics_counts_requests(client, valid_payload):
    client.post("/predict", json=valid_payload)
    m = client.get("/metrics").json()
    assert m["requests"] >= 1 and m["predictions"] >= 1
    assert set(m["latency_ms"]) == {"p50", "p95", "p99"}
