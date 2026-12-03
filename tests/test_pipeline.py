import numpy as np
import pandas as pd

from serving.predictor import Predictor
from src.config import RAW_FEATURES, TARGET
from src.data_pipeline import chronological_split
from src.features import engineer_features
from tests.conftest import requires_artifacts


def _toy(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df["Time"] = rng.permutation(np.arange(n) * 10.0)
    df["Amount"] = rng.exponential(50, n)
    df[TARGET] = (rng.random(n) < 0.01).astype(int)
    return df


def test_chronological_split_has_no_time_leakage():
    tr, va, te = chronological_split(_toy())
    assert tr["Time"].max() <= va["Time"].min() <= va["Time"].max() <= te["Time"].min()
    assert len(tr) + len(va) + len(te) == 1000


def test_features_do_not_use_target_or_absolute_time():
    feats = engineer_features(_toy())
    assert TARGET not in feats.columns and "Time" not in feats.columns
    assert feats["hour_of_day"].between(0, 23).all()


@requires_artifacts
def test_serialized_model_reproduces_offline_scores(sample_rows):
    """Training-serving skew guard: the artifact loaded by the service must give the
    same probabilities as the offline pipeline call."""
    p = Predictor()
    online = [r["fraud_probability"] for r in p.predict(sample_rows[RAW_FEATURES].to_dict("records"))]
    offline = p.primary.predict_proba(sample_rows[RAW_FEATURES])[:, 1]
    np.testing.assert_allclose(online, offline, atol=1e-6)


@requires_artifacts
def test_fallback_chain(sample_rows):
    recs = sample_rows[RAW_FEATURES].to_dict("records")
    lr = Predictor(force_tier="fallback_lr").predict(recs)
    assert all(r["model_used"] == "fallback_lr" and r["degraded"] for r in lr)
    rule = Predictor(force_tier="rule").predict(recs)
    assert all(r["model_used"] == "rule" and r["fraud_probability"] is None for r in rule)


@requires_artifacts
def test_primary_failure_degrades_gracefully(sample_rows):
    p = Predictor()

    class Broken:
        def predict_proba(self, X):
            raise RuntimeError("boom")

    p.primary = Broken()
    out = p.predict(sample_rows[RAW_FEATURES].to_dict("records"))
    assert all(r["model_used"] == "fallback_lr" for r in out)


def test_missing_artifacts_fall_back_to_rule(tmp_path):
    p = Predictor(model_dir=tmp_path)
    rec = {c: 0.0 for c in RAW_FEATURES} | {"Amount": 500.0}
    out = p.predict([rec])[0]
    assert out["model_used"] == "rule" and out["decision"] == "review"


def test_psi_detects_shift_but_not_resampling():
    from src.drift import PSI_MAJOR, PSI_MINOR, psi

    rng = np.random.default_rng(1)
    ref_values = rng.normal(size=20_000)
    edges = np.unique(np.quantile(ref_values, np.linspace(0, 1, 11)))
    counts, _ = np.histogram(ref_values, bins=edges)
    ref = {"edges": edges.tolist(), "proportions": (counts / counts.sum()).tolist()}

    assert psi(ref, rng.normal(size=5_000)) < PSI_MINOR
    assert psi(ref, rng.normal(loc=1.0, size=5_000)) > PSI_MAJOR
    # values outside the reference range must still be counted (open-ended end bins)
    assert psi(ref, np.full(1_000, 100.0)) > PSI_MAJOR
