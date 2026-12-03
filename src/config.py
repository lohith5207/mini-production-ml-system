"""Central paths and constants shared by training, evaluation, serving and monitoring."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "creditcard.parquet"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

OPENML_DATASET_ID = 1597
OPENML_PARQUET_URL = "https://openml.org/datasets/0000/1597/dataset_1597.pq"

TARGET = "Class"
TIME_COL = "Time"
AMOUNT_COL = "Amount"
PCA_COLS = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = [TIME_COL, *PCA_COLS, AMOUNT_COL]
MODEL_FEATURES = [*PCA_COLS, "log_amount", "hour_of_day"]

# Chronological split fractions (train / validation / test).
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
RANDOM_STATE = 42

# Business cost model used for threshold selection (see report §3.3).
# A false positive costs a manual review + customer friction; a false negative
# costs the transaction amount (charge-back) plus the same handling fee.
COST_FALSE_POSITIVE = 5.0
COST_FN_HANDLING = 5.0
