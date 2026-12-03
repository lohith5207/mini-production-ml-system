"""Model loading + inference with a graceful-degradation chain.

primary LightGBM  --(load/predict error)-->  logistic-regression fallback  -->  amount rule
Every response says which tier answered (`model_used`) and sets `degraded=True` when
the primary was not used, so monitoring can alert on fallback rate.
"""
import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, RAW_FEATURES

log = logging.getLogger("fraud.predictor")

RULE_REVIEW_AMOUNT = 200.0   # last-resort rule: route large transactions to manual review


class Predictor:
    def __init__(self, model_dir: Path | str | None = None, force_tier: str | None = None):
        self.model_dir = Path(model_dir or os.getenv("MODEL_DIR", ARTIFACTS_DIR))
        self.force_tier = force_tier or os.getenv("FORCE_TIER")  # "fallback_lr" | "rule" (demo/testing)
        self.primary = self.fallback = None
        self.card: dict = {}
        self.threshold = self.fallback_threshold = None
        self._load()

    def _load(self) -> None:
        try:
            self.card = json.loads((self.model_dir / "model_card.json").read_text())
            self.threshold = float(self.card["decision_threshold"])
            self.fallback_threshold = float(self.card["fallback"]["threshold"])
        except Exception as exc:  # noqa: BLE001
            log.error("model card unavailable: %s", exc)
        if self.force_tier not in ("fallback_lr", "rule"):
            self.primary = self._safe_load("model.joblib")
            if self.primary is not None:
                # One thread per prediction: avoids OpenMP oversubscription when the
                # server handles many small requests concurrently.
                self.primary.named_steps["clf"].set_params(n_jobs=1)
        if self.force_tier != "rule":
            self.fallback = self._safe_load("fallback_lr.joblib")

    def _safe_load(self, name: str):
        try:
            return joblib.load(self.model_dir / name)
        except Exception as exc:  # noqa: BLE001
            log.error("failed to load %s: %s", name, exc)
            return None

    @property
    def version(self) -> str:
        return self.card.get("model_version", "unknown")

    def predict(self, records: list[dict]) -> list[dict]:
        df = pd.DataFrame.from_records(records, columns=RAW_FEATURES).astype("float64")
        missing = df.drop(columns=["Time", "Amount"]).isna().sum(axis=1).to_numpy()

        for tier, model, thr in (("primary", self.primary, self.threshold),
                                 ("fallback_lr", self.fallback, self.fallback_threshold)):
            if model is None or thr is None:
                continue
            try:
                proba = model.predict_proba(df)[:, 1]
                if not np.all(np.isfinite(proba)):
                    raise ValueError("non-finite probability")
                return [self._format(p, thr, tier, m) for p, m in zip(proba, missing)]
            except Exception as exc:  # noqa: BLE001
                log.exception("%s model failed, degrading: %s", tier, exc)

        return [self._rule(a, m) for a, m in zip(df["Amount"].to_numpy(), missing)]

    def _format(self, p: float, thr: float, tier: str, missing: int) -> dict:
        p = float(p)
        decision = "block" if p >= thr else ("review" if p >= thr / 2 else "approve")
        return {"fraud_probability": round(p, 6), "is_fraud": p >= thr, "decision": decision,
                "threshold": thr, "model_version": self.version, "model_used": tier,
                "degraded": tier != "primary", "missing_features": int(missing)}

    def _rule(self, amount: float, missing: int) -> dict:
        return {"fraud_probability": None, "is_fraud": False,
                "decision": "review" if amount >= RULE_REVIEW_AMOUNT else "approve",
                "threshold": None, "model_version": self.version, "model_used": "rule",
                "degraded": True, "missing_features": int(missing)}
