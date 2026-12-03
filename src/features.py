"""Feature engineering shared by training AND serving (single source of truth).

Keeping this inside the serialized sklearn Pipeline prevents training-serving skew:
the exact same code transforms a row offline and online.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer

from src.config import AMOUNT_COL, MODEL_FEATURES, PCA_COLS, TIME_COL


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw columns (Time, V1..V28, Amount) -> model features.

    * log_amount  : log1p compresses the heavy right tail of Amount (outlier robustness).
    * hour_of_day : Time is seconds since the first transaction in the dump; the
      absolute value would not generalise to future data, the hour-of-day cycle does.

    Vectorised with numpy: building the frame column-by-column cost ~11 ms per
    single-row request, dominating online latency (see report, profiling section).
    """
    pca = df[PCA_COLS].to_numpy(dtype="float64")
    amount = np.clip(df[AMOUNT_COL].to_numpy(dtype="float64"), 0, None)
    hour = (df[TIME_COL].to_numpy(dtype="float64") // 3600) % 24
    arr = np.column_stack([pca, np.log1p(amount), hour])
    return pd.DataFrame(arr, columns=MODEL_FEATURES, index=df.index)


def feature_transformer() -> FunctionTransformer:
    return FunctionTransformer(engineer_features, validate=False)
