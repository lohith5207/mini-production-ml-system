"""Request / response contracts. Pydantic rejects malformed payloads with HTTP 422
before they ever reach the model."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

MAX_MISSING_PCA = 5      # more missing V-features than this -> reject (too little signal)
MAX_BATCH = 1000

_STRICT = ConfigDict(extra="forbid", allow_inf_nan=False)

_pca_fields = {
    f"V{i}": (Optional[float], Field(default=None, description=f"PCA component {i}; null allowed (treated as missing)"))
    for i in range(1, 29)
}

_TransactionBase = create_model(
    "_TransactionBase",
    __config__=_STRICT,
    Time=(float, Field(..., ge=0, description="Seconds since start of the observation window")),
    Amount=(float, Field(..., ge=0, le=1_000_000, description="Transaction amount (EUR)")),
    **_pca_fields,
)


class Transaction(_TransactionBase):
    @model_validator(mode="after")
    def _limit_missing(self):
        missing = sum(getattr(self, f"V{i}") is None for i in range(1, 29))
        if missing > MAX_MISSING_PCA:
            raise ValueError(f"{missing} PCA features missing; at most {MAX_MISSING_PCA} allowed")
        return self

    def missing_count(self) -> int:
        return sum(getattr(self, f"V{i}") is None for i in range(1, 29))


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(..., min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    fraud_probability: Optional[float]
    is_fraud: bool
    decision: Literal["approve", "block", "review"]
    threshold: Optional[float]
    model_version: str
    model_used: Literal["primary", "fallback_lr", "rule"]
    degraded: bool
    missing_features: int


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    count: int
    latency_ms: float


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model_version: str
    primary_loaded: bool
    fallback_loaded: bool
    uptime_s: float
