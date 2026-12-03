# Mini Production ML System: Credit-Card Fraud Detection

MLME Graded Assignment-1 . G V Lohith Reddy (2025em1200340).

This is an end-to-end, reproducible ML system that scores card transactions for fraud. It covers:
- a leakage-safe data pipeline with a time-based split;
- a baseline model and a main model, with the decision threshold tuned to business cost;
- a FastAPI service with schema validation and a three-tier fallback chain;
- a latency/throughput benchmark with profiling-driven optimisation;
- PSI/KS drift monitoring.

Dataset: [OpenML 1597](https://www.openml.org/d/1597), the ULB credit-card fraud data. It holds 284,807 European card transactions over 2 days in September 2013, of which 0.17% are fraud. V1–V28 are anonymised PCA components.

---

## Results at a glance

| | Value |
|---|---|
| Test PR-AUC, LightGBM / LogReg baseline / prior baseline | **0.769** / 0.699 / 0.001 |
| Test precision / recall at the cost-tuned threshold (0.09) | 0.75 / 0.75 |
| Test business cost: LightGBM / LogReg / "approve everything" | **2,502** / 2,542 / 6,429 |
| `/predict` latency, sequential, p50 / p95 / p99 | **6.7 / 9.3 / 10.5 ms** |
| `/predict` under 16 concurrent clients, p95 / throughput | 118 ms / 170 req/s |
| Offline batch scoring (42,560 test rows, `predict_batch.py`) | ~26k records/s |
| Robustness: malformed inputs rejected with 422 (not 500) | 8 / 8 malformed cases (plus 2 valid edge cases → 200) |
| Tests | 22 passing |

All numbers are produced by the scripts below and stored in `reports/*.json`.

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline
        A[OpenML 1597<br/>parquet] --> B[data_pipeline.py<br/>validate · dedupe · time split<br/>leakage audit]
        B --> C[train.py<br/>LogReg baseline + LightGBM<br/>threshold tuned on val cost]
        C --> D[(artifacts/<br/>model.joblib · fallback_lr.joblib<br/>model_card.json · reference_stats.json)]
        D --> E[evaluate.py<br/>test scored once]
        D --> F[drift.py<br/>PSI + KS]
        D --> G[predict_batch.py<br/>offline batch scoring]
    end
    subgraph Online
        H[Client] -->|JSON| I[FastAPI app.py<br/>Pydantic schema → 422]
        I --> J[Predictor<br/>primary LightGBM<br/>→ fallback LogReg<br/>→ amount rule]
        J --> I
        I --> K["/metrics<br/>p50/p95/p99 · fallback rate"]
    end
    D -. loaded once at startup .-> J
```

The feature engineering (`src/features.py`) is part of the serialised sklearn `Pipeline`. Training, batch scoring and the API therefore run exactly the same transformation, which prevents training/serving skew.

---

## Repository layout

```
src/
  config.py          paths, feature lists, split fractions, business-cost constants
  data_pipeline.py   download → schema validation → dedupe → chronological split → leakage audit
  features.py        shared feature engineering (log_amount, hour_of_day)
  train.py           dummy + logistic-regression baseline + LightGBM; threshold tuning; artifacts
  evaluate.py        one-time test evaluation, PR curve, confusion matrix, cost-vs-threshold
  drift.py           PSI/KS drift monitoring on real later periods and simulated shifts
  fallback_eval.py   test-set quality/speed of each fallback tier
serving/
  schemas.py         Pydantic request/response contract (bounds, missing-value policy, no extras)
  predictor.py       model loading + fallback chain (primary → fallback_lr → rule)
  app.py             FastAPI: /health, /predict, /predict/batch, /metrics
  predict_batch.py   offline batch scoring CLI
  benchmark.py       latency / throughput / robustness benchmark
tests/               API contract, leakage, skew, fallback and drift tests
artifacts/           trained models + model card + drift reference (committed, ~1.5 MB)
reports/             JSON results + figures used in the report
examples/            sample request bodies
```

---

## Quickstart

Requires Python 3.11+ . Docker is not required.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate 
pip install -r requirements.txt
```

### Reproduce everything (about 2 minutes)

```bash
python -m src.data_pipeline      # downloads data, writes data/processed/*.parquet + reports/data_audit.json
python -m src.train              # writes artifacts/*
python -m src.evaluate           # writes reports/metrics_test.json + figures
python -m src.drift              # writes reports/drift_report.json + figure
python -m src.fallback_eval      # writes reports/fallback_tiers.json
python -m pytest                 # 22 tests
python -m serving.benchmark      # starts the API, writes reports/benchmark.json + figure
python -m serving.predict_batch --input data/processed/test.parquet --output reports/scored_test.csv
```

The trained artifacts are committed, so you can start the API straight after `pip install`. The benchmark, the batch CLI and some tests also need `data/processed/`, so run `python -m src.data_pipeline` first.

### Run the API

```bash
uvicorn serving.app:app --port 8000
```

Interactive docs are at http://127.0.0.1:8000/docs.

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @examples/sample_fraud.json
```

```json
{"fraud_probability": 0.985361, "is_fraud": true, "decision": "block", "threshold": 0.09,
 "model_version": "1.0.0", "model_used": "primary", "degraded": false, "missing_features": 0}
```

Invalid input returns a structured `422`, not a crash:

```json
{"error": "validation_error",
 "detail": [{"loc": ["body", "Amount"], "msg": "Input should be greater than or equal to 0", "type": "greater_than_equal"}]}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness, model version, and which tiers are loaded |
| `POST /predict` | One transaction → probability, decision (`approve` / `review` / `block`), model tier used |
| `POST /predict/batch` | 1–1,000 transactions per call |
| `GET /metrics` | Request/error counts, fallback rate, and rolling p50/p95/p99 latency |

The environment variables `MODEL_DIR` and `FORCE_TIER=fallback_lr|rule` can be used to test degraded modes.

---

## Key design decisions

1. **Chronological split, 70/15/15.**
   - The model is always evaluated on transactions that happen *later* than its training data, as it would be in production.
   - Exact duplicates are removed before the split, and the leakage audit (`reports/data_audit.json`) checks time ordering and that the splits share no rows.
2. **No absolute `Time` feature.** It only means "seconds since the dump started" and would not generalise, so only `hour_of_day` is kept.
3. **Imbalance (0.18% fraud).**
   - Searching `scale_pos_weight` on validation PR-AUC showed that heavy re-weighting hurts the ranking: weight 1 gave 0.868, weight 23 gave 0.832, and weight 542 gave 0.696.
   - Imbalance is therefore handled by **tuning the decision threshold** to a business cost (false positive = 5 for review; false negative = transaction amount + 5). The threshold is tuned on validation only.
   - The logistic-regression baseline uses `class_weight="balanced"` for contrast.
4. **Metrics.**
   - Accuracy is useless here, because "approve everything" scores 99.88%.
   - We therefore report PR-AUC, precision, recall, F1, recall at 80% precision, and the business cost.
5. **Fallback chain.**
   - If the LightGBM model fails to load or errors, the API uses the logistic-regression fallback.
   - If that also fails, a transparent rule applies: amounts ≥ 200 go to `review`.
   - Responses carry `model_used` and `degraded`, and `/metrics` tracks the fallback rate.
   - On the test set (`reports/fallback_tiers.json`):
     - LightGBM: cost 2,502, recall 0.75;
     - LogReg fallback: cost 2,542, recall 0.75 (almost as good);
     - rule: cost 18,982, recall 0.17. It sends 3,553 transactions to review, so it only keeps the service available for a short outage.
6. **Input contract.**
   - Required fields: `Time` ≥ 0 and 0 ≤ `Amount` ≤ 1e6.
   - Up to 5 of the V-features may be `null`; the models impute them. More than 5 nulls returns 422.
   - NaN/Infinity, unknown fields and wrong types are all rejected with 422.

## Performance optimisation (profiling-driven)

The first benchmark showed that the pandas feature code took about 11 ms per request, while LightGBM itself took only 0.85 ms. Two changes fixed this:
- the feature code was vectorised with numpy (the output was verified identical, so no retraining was needed);
- LightGBM was pinned to `n_jobs=1` at serving time, to avoid thread oversubscription under concurrency.

| Scenario | Metric | Before | After |
|---|---|---|---|
| Sequential `/predict` | p50 / p95 / p99 (ms) | 17.6 / 21.2 / 23.3 | **6.7 / 9.3 / 10.5** |
| Sequential `/predict` | throughput (req/s) | 56 | **145** |
| 16 concurrent clients | p95 / p99 (ms) | 1,167 / 1,632 | **118 / 125** |
| 16 concurrent clients | throughput (req/s) | 36 | **170** |
| `/predict/batch` of 1,000 | records/s | 8,711 | **12,129** |

Source: `reports/latency_tuning_comparison.json`. The benchmark used 1,000 requests per scenario after a 50-request warm-up, with a single uvicorn worker on a laptop CPU.

## Monitoring

`python -m src.drift` computes PSI (10 quantile bins from training) and the KS statistic for every model feature and for the model score.

| Window | Reference | Alert | Drifted features (PSI) | Score PSI | PR-AUC / recall (delayed labels) |
|---|---|---|---|---|---|
| Validation period | train | major | 14 (V1 0.94, V3 0.78, V28 0.53, …) | 0.047 | 0.868 / 0.84 |
| Test period | train | major | 14 (V1 1.01, V3 0.75, V28 0.53, …) | 0.047 | 0.769 / 0.75 |
| Test, unchanged | test | none | – | 0.000 | 0.769 / 0.75 |
| Test, Amount × 1.5 | test | minor | log_amount 0.16 | 0.001 | 0.765 / 0.75 (cost +47%) |
| Test, V14 + 1σ | test | major | V14 1.35 | 0.095 | 0.766 / 0.73 |

What this shows:
- The real later periods have strong input drift, yet the score distribution and performance hold up. Input drift alone is a signal to *investigate*, not an automatic retrain.
- The simulated shifts show that the monitor pinpoints exactly the feature that changed, and raises no false alarm on unchanged data.

**Blueprint for production:**

| Layer | Signal | Alert threshold | Action |
|---|---|---|---|
| System | p95 / p99 latency, error rate, fallback rate (`/metrics`) | p99 > 100 ms, errors > 1%, fallback > 0 for 5 min | Page on-call; scale out workers; check model load |
| Data | Feature PSI, KS D, null rate, schema-422 rate (hourly, vs same-period reference) | PSI > 0.1 watch; > 0.2 on a top-10 feature investigate | Check upstream pipeline; compare with last week |
| Prediction | Score PSI, flag rate | Score PSI > 0.2, or flag rate ×2 | Investigate; consider threshold recalibration |
| Model (delayed labels) | Precision, recall, PR-AUC and cost on charge-back labels (weekly) | Recall < 0.70 or cost +20% vs baseline for 2 weeks | Retrain on recent data; shadow-test before promotion |

## Limitations

- The test set has only 52 frauds, so the test metrics have wide uncertainty. The cost is dominated by a few large missed amounts.
- On the test set, the tuned threshold's cost (2,502) is about the same as at 0.5 (2,493). This comes from the drift and the small sample. We report it as is, rather than re-tuning on test.
- The data covers only 2 days, so weekly seasonality and true concept drift cannot be studied.
- The V-features are anonymised, so feature-level explanations are limited.
