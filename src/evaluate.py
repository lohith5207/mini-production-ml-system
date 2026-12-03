"""Phase 2 - final, one-time evaluation on the held-out (latest-in-time) test split."""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_curve

from src.config import AMOUNT_COL, ARTIFACTS_DIR, FIGURES_DIR, REPORTS_DIR
from src.train import business_cost, classification_metrics, load_split


def recall_at_precision(y_true, scores, min_precision=0.80) -> float:
    p, r, _ = precision_recall_curve(y_true, scores)
    ok = r[p >= min_precision]
    return float(ok.max()) if ok.size else 0.0


def run() -> dict:
    card = json.loads((ARTIFACTS_DIR / "model_card.json").read_text())
    model = joblib.load(ARTIFACTS_DIR / "model.joblib")
    fallback = joblib.load(ARTIFACTS_DIR / "fallback_lr.joblib")
    X_te, y_te = load_split("test")
    amt = X_te[AMOUNT_COL].to_numpy()

    s_main = model.predict_proba(X_te)[:, 1]
    s_lr = fallback.predict_proba(X_te)[:, 1]
    thr, lr_thr = card["decision_threshold"], card["fallback"]["threshold"]

    results = {
        "dummy_no_fraud": {"business_cost": round(business_cost(y_te, np.zeros_like(y_te), amt), 2),
                           "pr_auc": round(float(y_te.mean()), 4)},
        "logreg_balanced": classification_metrics(y_te, s_lr, lr_thr, amt)
                           | {"recall_at_p80": round(recall_at_precision(y_te, s_lr), 4)},
        "lightgbm": classification_metrics(y_te, s_main, thr, amt)
                    | {"recall_at_p80": round(recall_at_precision(y_te, s_main), 4)},
        "lightgbm_at_0.5": classification_metrics(y_te, s_main, 0.5, amt),
    }
    out = {"test_rows": int(len(y_te)), "test_frauds": int(y_te.sum()),
           "model_version": card["model_version"], "results": results}
    (REPORTS_DIR / "metrics_test.json").write_text(json.dumps(out, indent=2))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # PR curves
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, s in (("LightGBM", s_main), ("LogReg (balanced)", s_lr)):
        p, r, _ = precision_recall_curve(y_te, s)
        ax.plot(r, p, label=f"{name}  AP={results['lightgbm' if name == 'LightGBM' else 'logreg_balanced']['pr_auc']}")
    ax.axhline(y_te.mean(), ls="--", c="grey", label=f"Prior = {y_te.mean():.4f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall on test (latest 15% of time)")
    ax.legend(loc="lower left"); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pr_curve_test.png", dpi=150); plt.close(fig)

    # Confusion matrix at tuned threshold
    cm = confusion_matrix(y_te, (s_main >= thr).astype(int))
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ConfusionMatrixDisplay(cm, display_labels=["legit", "fraud"]).plot(ax=ax, colorbar=False, values_format="d")
    ax.set_title(f"LightGBM @ threshold {thr}"); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_test.png", dpi=150); plt.close(fig)

    # Cost vs threshold (validation-chosen threshold marked)
    grid = np.linspace(0.005, 0.95, 120)
    costs = [business_cost(y_te, (s_main >= t).astype(int), amt) for t in grid]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(grid, costs); ax.axvline(thr, ls="--", c="red", label=f"val-tuned threshold {thr}")
    ax.set(xlabel="Decision threshold", ylabel="Business cost (test)", title="Cost vs threshold")
    ax.legend(); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cost_vs_threshold_test.png", dpi=150); plt.close(fig)
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
