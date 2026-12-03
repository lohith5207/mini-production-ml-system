import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.config import ARTIFACTS_DIR, PROCESSED_DIR, RAW_FEATURES

requires_artifacts = pytest.mark.skipif(
    not (ARTIFACTS_DIR / "model.joblib").exists() or not (PROCESSED_DIR / "test.parquet").exists(),
    reason="run `python -m src.data_pipeline` and `python -m src.train` first",
)


@pytest.fixture(scope="session")
def sample_rows() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    fraud = df[df["Class"] == 1].head(3)
    legit = df[df["Class"] == 0].head(3)
    return pd.concat([fraud, legit])


@pytest.fixture()
def valid_payload(sample_rows) -> dict:
    return {k: float(v) for k, v in sample_rows.iloc[-1][RAW_FEATURES].items()}


@pytest.fixture()
def client():
    from serving.app import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def model_card() -> dict:
    return json.loads((ARTIFACTS_DIR / "model_card.json").read_text())
