"""Phase 2 - baselines + main model, imbalance handling, cost-based threshold, artifacts.

Reads data/processed/{train,val}.parquet (test is NOT touched here).
Writes artifacts/:
    model.joblib            main LightGBM pipeline (features -> model)
    fallback_lr.joblib      interpretable logistic-regression pipeline (serving fallback)
    model_card.json         version, threshold, features, validation metrics, selection log
    reference_stats.json    training feature distributions for PSI/KS drift monitoring
"""
import json
import time
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    AMOUNT_COL, ARTIFACTS_DIR, COST_FALSE_POSITIVE, COST_FN_HANDLING, MODEL_FEATURES,
    PROCESSED_DIR, RANDOM_STATE, RAW_FEATURES, TARGET,
)
from src.features import engineer_features, feature_transformer

MODEL_VERSION = "1.0.0"
PSI_BINS = 10


def load_split(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")
    return df[RAW_FEATURES], df[TARGET].to_numpy()


def business_cost(y_true, y_pred, amounts) -> float:
    """FP -> fixed review cost; FN -> lost amount + handling (charge-back)."""
    y_true, y_pred, amounts = map(np.asarray, (y_true, y_pred, amounts))
    fp = (y_pred == 1) & (y_true == 0)
    fn = (y_pred == 0) & (y_true == 1)
    return float(fp.sum() * COST_FALSE_POSITIVE + (amounts[fn] + COST_FN_HANDLING).sum())


def tune_threshold(y_true, scores, amounts) -> tuple[float, float]:
    """Pick the threshold that minimises business cost on the VALIDATION set."""
    candidates = np.unique(np.concatenate([np.quantile(scores, np.linspace(0.90, 1.0, 400)),
                                           np.linspace(0.01, 0.99, 99)]))
    costs = [business_cost(y_true, (scores >= t).astype(int), amounts) for t in candidates]
    i = int(np.argmin(costs))
    return float(candidates[i]), float(costs[i])


def classification_metrics(y_true, scores, threshold, amounts) -> dict:
    y_pred = (scores >= threshold).astype(int)
    return {
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "flagged": int(y_pred.sum()),
        "business_cost": round(business_cost(y_true, y_pred, amounts), 2),
    }


def build_logreg() -> Pipeline:
    return Pipeline([
        ("features", feature_transformer()),
        # Train has no nulls, but serving may receive some; medians are learned on train only.
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
    ])


def build_lgbm(scale_pos_weight: float) -> Pipeline:
    return Pipeline([
        ("features", feature_transformer()),
        ("clf", lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            scale_pos_weight=scale_pos_weight, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        )),
    ])


def reference_stats(X_train: pd.DataFrame, train_scores: np.ndarray) -> dict:
    """Decile bin edges + proportions per feature (and for the model score) for PSI."""
    feats = engineer_features(X_train)
    stats = {}
    for col in MODEL_FEATURES:
        values = feats[col].to_numpy()
        edges = np.unique(np.quantile(values, np.linspace(0, 1, PSI_BINS + 1)))
        counts, _ = np.histogram(values, bins=edges)
        stats[col] = {"edges": edges.tolist(), "proportions": (counts / counts.sum()).tolist(),
                      "mean": float(values.mean()), "std": float(values.std())}
    edges = np.unique(np.quantile(train_scores, np.linspace(0, 1, PSI_BINS + 1)))
    counts, _ = np.histogram(train_scores, bins=edges)
    stats["__score__"] = {"edges": edges.tolist(), "proportions": (counts / counts.sum()).tolist(),
                          "mean": float(train_scores.mean()), "std": float(train_scores.std())}
    return stats


def run() -> dict:
    X_tr, y_tr = load_split("train")
    X_va, y_va = load_split("val")
    amt_va = X_va[AMOUNT_COL].to_numpy()
    neg_pos = float((y_tr == 0).sum() / (y_tr == 1).sum())
    results, log = {}, []

    # --- Baseline 0: predict the prior (sanity floor for PR-AUC = fraud rate)
    dummy = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
    s = dummy.predict_proba(X_va)[:, 1]
    results["dummy_prior"] = classification_metrics(y_va, s, 0.5, amt_va)

    # --- Baseline 1: interpretable class-weighted logistic regression
    t0 = time.perf_counter()
    logreg = build_logreg().fit(X_tr, y_tr)
    lr_fit_s = time.perf_counter() - t0
    s_lr = logreg.predict_proba(X_va)[:, 1]
    lr_thr, _ = tune_threshold(y_va, s_lr, amt_va)
    results["logreg_balanced"] = classification_metrics(y_va, s_lr, lr_thr, amt_va) | {
        "threshold": round(lr_thr, 6), "fit_seconds": round(lr_fit_s, 2)}

    # --- Main model: LightGBM, imbalance handled by loss re-weighting (no oversampling).
    # Small, justified search over the positive-class weight, selected on validation PR-AUC.
    best = None
    for spw in (1.0, round(np.sqrt(neg_pos), 1), round(neg_pos, 1)):
        t0 = time.perf_counter()
        model = build_lgbm(spw).fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        s_va = model.predict_proba(X_va)[:, 1]
        pr = float(average_precision_score(y_va, s_va))
        log.append({"scale_pos_weight": spw, "val_pr_auc": round(pr, 4), "fit_seconds": round(fit_s, 2)})
        if best is None or pr > best[0]:
            best = (pr, spw, model, s_va, fit_s)
    _, best_spw, lgbm, s_lgb, lgb_fit_s = best
    thr, _ = tune_threshold(y_va, s_lgb, amt_va)
    results["lightgbm"] = classification_metrics(y_va, s_lgb, thr, amt_va) | {
        "threshold": round(thr, 6), "scale_pos_weight": best_spw, "fit_seconds": round(lgb_fit_s, 2)}
    results["lightgbm_at_0.5"] = classification_metrics(y_va, s_lgb, 0.5, amt_va)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(lgbm, ARTIFACTS_DIR / "model.joblib")
    joblib.dump(logreg, ARTIFACTS_DIR / "fallback_lr.joblib")

    card = {
        "model_name": "fraud-lightgbm",
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "LightGBM (gradient-boosted trees) in sklearn Pipeline",
        "raw_input_features": RAW_FEATURES,
        "model_features": MODEL_FEATURES,
        "decision_threshold": round(thr, 6),
        "fallback": {"model": "fallback_lr.joblib", "threshold": round(lr_thr, 6)},
        "imbalance_handling": f"scale_pos_weight={best_spw} (neg/pos ratio in train = {neg_pos:.1f})",
        "threshold_policy": f"minimise validation business cost (FP={COST_FALSE_POSITIVE}, "
                            f"FN=amount+{COST_FN_HANDLING})",
        "train_rows": int(len(y_tr)), "train_fraud_rate": round(float(y_tr.mean()), 6),
        "validation_metrics": results,
        "scale_pos_weight_search": log,
    }
    (ARTIFACTS_DIR / "model_card.json").write_text(json.dumps(card, indent=2))

    ref = reference_stats(X_tr, lgbm.predict_proba(X_tr)[:, 1])
    (ARTIFACTS_DIR / "reference_stats.json").write_text(json.dumps(ref))
    return card


if __name__ == "__main__":
    card = run()
    print(json.dumps({k: card[k] for k in ("decision_threshold", "imbalance_handling",
                                           "validation_metrics", "scale_pos_weight_search")}, indent=2))
