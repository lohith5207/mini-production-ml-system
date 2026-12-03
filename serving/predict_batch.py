"""Offline batch scoring CLI (the batch-serving alternative to the API).
"""
import argparse
import time
from pathlib import Path

import pandas as pd

from serving.predictor import Predictor
from src.config import RAW_FEATURES


def read_any(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix in (".parquet", ".pq") else pd.read_csv(path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--chunk-size", type=int, default=50_000)
    args = ap.parse_args(argv)

    df = read_any(args.input)
    missing_cols = [c for c in ("Time", "Amount") if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"Input is missing required columns: {missing_cols}")
    for c in RAW_FEATURES:
        if c not in df.columns:
            df[c] = float("nan")
    df[RAW_FEATURES] = df[RAW_FEATURES].apply(pd.to_numeric, errors="coerce")

    predictor = Predictor()
    t0 = time.perf_counter()
    parts = []
    for start in range(0, len(df), args.chunk_size):
        chunk = df.iloc[start:start + args.chunk_size]
        preds = pd.DataFrame(predictor.predict(chunk[RAW_FEATURES].to_dict("records")), index=chunk.index)
        parts.append(preds)
    elapsed = time.perf_counter() - t0
    out = pd.concat([df, pd.concat(parts)], axis=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Scored {len(df):,} rows in {elapsed:.2f}s ({len(df) / elapsed:,.0f} records/sec) "
          f"-> {args.output}; flagged={int(out['is_fraud'].sum())}, degraded={int(out['degraded'].sum())}")


if __name__ == "__main__":
    main()
