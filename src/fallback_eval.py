"""Quality and speed of each degradation tier on the test set.

Answers "what do we lose when we fall back?": primary LightGBM vs logistic-regression
fallback vs amount rule.  Output: reports/fallback_tiers.json
"""
import json
import time

import numpy as np

from serving.predictor import Predictor
from src.config import REPORTS_DIR
from src.train import business_cost, load_split


def main() -> dict:
    X, y = load_split("test")
    amounts = X["Amount"].to_numpy()
    records = X.to_dict("records")
    results = []
    for tier in (None, "fallback_lr", "rule"):
        predictor = Predictor(force_tier=tier)
        t0 = time.perf_counter()
        out = predictor.predict(records)
        elapsed = time.perf_counter() - t0
        # The rule never says "block"; anything it routes to review counts as flagged.
        flagged = np.array([o["decision"] != "approve" for o in out]) if tier == "rule" \
            else np.array([o["is_fraud"] for o in out])
        tp = int((flagged & (y == 1)).sum())
        results.append({
            "tier": out[0]["model_used"],
            "flagged": int(flagged.sum()),
            "true_positives": tp,
            "precision": round(tp / max(int(flagged.sum()), 1), 4),
            "recall": round(tp / int(y.sum()), 4),
            "business_cost": round(business_cost(y, flagged.astype(int), amounts), 2),
            "records_per_sec": round(len(records) / elapsed),
        })
    report = {"test_rows": len(records), "test_frauds": int(y.sum()), "tiers": results}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "fallback_tiers.json").write_text(json.dumps(report, indent=2))
    for r in results:
        print(r)
    return report


if __name__ == "__main__":
    main()
