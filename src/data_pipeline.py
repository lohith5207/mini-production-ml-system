"""Phase 1 - data ingestion, validation, chronological split and leakage audit.
Outputs:
    data/raw/creditcard.parquet            (downloaded once from OpenML 1597)
    data/processed/{train,val,test}.parquet
    reports/data_audit.json                 (split stats + leakage checks)
"""
import json
import urllib.request

import numpy as np
import pandas as pd

from src.config import (
    OPENML_PARQUET_URL, PROCESSED_DIR, RAW_FEATURES, RAW_PATH, REPORTS_DIR,
    SPLIT_FRACTIONS, TARGET, TIME_COL,
)


def download_raw(force: bool = False) -> None:
    if RAW_PATH.exists() and not force:
        return
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {OPENML_PARQUET_URL} ...")
    urllib.request.urlretrieve(OPENML_PARQUET_URL, RAW_PATH)


def load_raw() -> pd.DataFrame:
    df = pd.read_parquet(RAW_PATH)
    # OpenML may store the label as a categorical/string ("0"/"1").
    df[TARGET] = df[TARGET].astype(str).str.strip("'\"").astype(int)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    missing = set(RAW_FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[RAW_FEATURES].isna().any().any():
        raise ValueError("Unexpected nulls in raw features")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("Target must be binary 0/1")
    if (df["Amount"] < 0).any():
        raise ValueError("Negative Amount found")


def chronological_split(df: pd.DataFrame, fractions=SPLIT_FRACTIONS):
    """Order by event time and cut - no shuffling, so the model is always
    evaluated on transactions that happen AFTER everything it was trained on."""
    df = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)
    n = len(df)
    n_train = int(n * fractions[0])
    n_val = int(n * fractions[1])
    train = df.iloc[:n_train]
    val = df.iloc[n_train:n_train + n_val]
    test = df.iloc[n_train + n_val:]
    return train, val, test


def _split_stats(name: str, part: pd.DataFrame) -> dict:
    return {
        "split": name,
        "rows": int(len(part)),
        "frauds": int(part[TARGET].sum()),
        "fraud_rate_pct": round(100 * part[TARGET].mean(), 4),
        "time_min_s": float(part[TIME_COL].min()),
        "time_max_s": float(part[TIME_COL].max()),
    }


def leakage_audit(train, val, test) -> dict:
    feat = RAW_FEATURES
    key = lambda d: pd.util.hash_pandas_object(d[feat], index=False)
    k_tr, k_va, k_te = set(key(train)), set(key(val)), set(key(test))
    return {
        "time_ordering_ok": bool(train[TIME_COL].max() <= val[TIME_COL].min()
                                 and val[TIME_COL].max() <= test[TIME_COL].min()),
        "row_overlap_train_val": len(k_tr & k_va),
        "row_overlap_train_test": len(k_tr & k_te),
        "row_overlap_val_test": len(k_va & k_te),
        "target_in_features": TARGET in feat,
        "notes": [
            "Exact duplicate rows removed before splitting.",
            "Scaler / model fit on train only (inside sklearn Pipeline).",
            "Decision threshold tuned on validation only; test scored once.",
            "Absolute Time not used as a feature (only hour-of-day).",
        ],
    }


def run() -> dict:
    download_raw()
    df = load_raw()
    validate_schema(df)
    n_before = len(df)
    df = df.drop_duplicates(subset=RAW_FEATURES + [TARGET]).reset_index(drop=True)
    n_dupes = n_before - len(df)

    train, val, test = chronological_split(df)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)

    audit = {
        "source": "OpenML 1597 (ULB credit-card fraud, Sept 2013, 2 days)",
        "rows_raw": n_before,
        "duplicates_removed": n_dupes,
        "rows_clean": int(len(df)),
        "overall_fraud_rate_pct": round(100 * df[TARGET].mean(), 4),
        "splits": [_split_stats(n, p) for n, p in (("train", train), ("val", val), ("test", test))],
        "leakage_checks": leakage_audit(train, val, test),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "data_audit.json").write_text(json.dumps(audit, indent=2))
    return audit


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
