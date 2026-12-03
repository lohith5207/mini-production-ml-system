"""Phase 3 - data-drift monitoring (PSI + KS) on real and simulated production windows.

Part A - real temporal drift. Reference = training split (bins saved by train.py in
artifacts/reference_stats.json); windows = the later val and test periods, i.e. what
the monitor would have seen in production.

Part B - simulated drift. Reference = the test window itself (a "rolling" reference,
e.g. last week vs this week); windows = the same rows with one controlled change:
    amount_inflation   Amount x 1.5 (price changes / currency issue)
    v14_shift          V14 + 1 training std (V14 is a top fraud feature: a new fraud
                       pattern or an upstream pipeline bug)
This checks that the monitor flags exactly the feature that was changed and shows the
effect on the model.

PSI rule of thumb (course W5_L5_V2): < 0.1 no drift, 0.1-0.2 moderate (watch),
> 0.2 significant (investigate / retrain). KS is a second opinion; with thousands of
rows its p-value flags even tiny differences, so we alert on the KS statistic D.

hour_of_day is reported but excluded from alerting: a few-hour window can never match a
24-hour reference, so its PSI is always huge (traffic mix, not drift).

Because test labels exist we also show model quality per window. In production these
labels arrive late (charge-backs), so input/score drift is the early warning and
precision/recall the confirmation.
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, precision_score, recall_score

from src.config import AMOUNT_COL, ARTIFACTS_DIR, FIGURES_DIR, MODEL_FEATURES, REPORTS_DIR
from src.features import engineer_features
from src.train import business_cost, load_split, reference_stats

PSI_MINOR, PSI_MAJOR = 0.1, 0.2
KS_D_ALERT = 0.1
NOT_ALERTED = {"hour_of_day"}
EPS = 1e-6


def psi(ref: dict, values: np.ndarray) -> float:
    """Population Stability Index of `values` against reference bins (edges + proportions)."""
    edges = np.asarray(ref["edges"], dtype=float).copy()
    edges[0], edges[-1] = -np.inf, np.inf  # out-of-range values still land in the end bins
    counts, _ = np.histogram(values[~np.isnan(values)], bins=edges)
    actual = np.clip(counts / max(counts.sum(), 1), EPS, None)
    expected = np.clip(np.asarray(ref["proportions"], dtype=float), EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_status(value: float) -> str:
    if value > PSI_MAJOR:
        return "major"
    if value > PSI_MINOR:
        return "minor"
    return "none"


def window_report(name, ref_stats, ref_feats, X_raw, y, model, threshold) -> dict:
    feats = engineer_features(X_raw)
    scores = model.predict_proba(X_raw)[:, 1]

    per_feature = {}
    for col in MODEL_FEATURES:
        cur = feats[col].to_numpy()
        p = psi(ref_stats[col], cur)
        ks = ks_2samp(ref_feats[col].to_numpy(), cur)
        per_feature[col] = {"psi": round(p, 4), "psi_status": psi_status(p),
                            "ks_d": round(float(ks.statistic), 4), "ks_p": float(ks.pvalue),
                            "ks_alert": bool(ks.statistic > KS_D_ALERT)}
    score_psi = psi(ref_stats["__score__"], scores)

    alerted = {k: v for k, v in per_feature.items() if k not in NOT_ALERTED}
    drifted = sorted([k for k, v in alerted.items() if v["psi_status"] != "none"],
                     key=lambda k: -alerted[k]["psi"])
    if score_psi > PSI_MAJOR or any(alerted[k]["psi_status"] == "major" for k in drifted):
        alert = "major"
    elif score_psi > PSI_MINOR or drifted:
        alert = "minor"
    else:
        alert = "none"

    pred = (scores >= threshold).astype(int)
    return {
        "window": name, "rows": int(len(X_raw)),
        "alert_level": alert,
        "drifted_features": drifted,
        "features_major": sum(alerted[k]["psi_status"] == "major" for k in drifted),
        "features_minor": sum(alerted[k]["psi_status"] == "minor" for k in drifted),
        "score_psi": round(score_psi, 4), "score_psi_status": psi_status(score_psi),
        "flag_rate": round(float(pred.mean()), 6),
        "delayed_label_performance": {
            "fraud_rate": round(float(y.mean()), 6),
            "pr_auc": round(float(average_precision_score(y, scores)), 4),
            "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
            "business_cost": round(float(business_cost(y, pred, X_raw[AMOUNT_COL].to_numpy())), 2),
        },
        "per_feature": per_feature,
    }


def plot_heatmap(real: list, simulated: list, path) -> None:
    labels = MODEL_FEATURES + ["model score"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 10), sharey=True)
    for ax, results, title in [(axes[0], real, "A: later periods vs training"),
                               (axes[1], simulated, "B: simulated shift vs test window")]:
        mat = np.array([[r["per_feature"][c]["psi"] for r in results] for c in MODEL_FEATURES]
                       + [[r["score_psi"] for r in results]])
        im = ax.imshow(np.minimum(mat, 0.5), cmap="RdYlGn_r", vmin=0, vmax=0.5, aspect="auto")
        ax.set_xticks(range(len(results)), [r["window"] for r in results], rotation=20, ha="right")
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.6, label="PSI (capped at 0.5);  >0.1 minor, >0.2 major")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def run() -> dict:
    train_ref = json.loads((ARTIFACTS_DIR / "reference_stats.json").read_text())
    card = json.loads((ARTIFACTS_DIR / "model_card.json").read_text())
    model = joblib.load(ARTIFACTS_DIR / "model.joblib")
    thr = card["decision_threshold"]

    X_tr, _ = load_split("train")
    X_va, y_va = load_split("val")
    X_te, y_te = load_split("test")
    train_feats = engineer_features(X_tr)

    real = [window_report(n, train_ref, train_feats, X, y, model, thr)
            for n, X, y in [("val_period", X_va, y_va), ("test_period", X_te, y_te)]]

    test_ref = reference_stats(X_te, model.predict_proba(X_te)[:, 1])
    test_feats = engineer_features(X_te)
    X_amt = X_te.copy()
    X_amt[AMOUNT_COL] = X_amt[AMOUNT_COL] * 1.5
    X_v14 = X_te.copy()
    X_v14["V14"] = X_v14["V14"] + train_feats["V14"].std()
    simulated = [window_report(n, test_ref, test_feats, X, y_te, model, thr)
                 for n, X in [("no_change", X_te), ("amount_inflation", X_amt), ("v14_shift", X_v14)]]

    report = {
        "rules": {"psi_minor": PSI_MINOR, "psi_major": PSI_MAJOR, "ks_d_alert": KS_D_ALERT,
                  "not_alerted": sorted(NOT_ALERTED), "source": "PSI thresholds per course W5_L5_V2"},
        "real_vs_train": real,
        "simulated_vs_test_window": simulated,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "drift_report.json").write_text(json.dumps(report, indent=2))
    plot_heatmap(real, simulated, FIGURES_DIR / "drift_psi_heatmap.png")

    rows = [{"part": part, "window": r["window"], "alert": r["alert_level"],
             "n_major": r["features_major"], "n_minor": r["features_minor"],
             "top_drifted": ",".join(f'{f}({r["per_feature"][f]["psi"]})' for f in r["drifted_features"][:4]) or "-",
             "score_psi": r["score_psi"], "flag_rate": r["flag_rate"],
             **{k: r["delayed_label_performance"][k] for k in ("pr_auc", "precision", "recall", "business_cost")}}
            for part, group in (("A", real), ("B", simulated)) for r in group]
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(pd.DataFrame(rows).to_string(index=False))
    return report


if __name__ == "__main__":
    run()
