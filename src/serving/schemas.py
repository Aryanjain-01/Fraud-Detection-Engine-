"""Request and response models for fraud scoring."""

from typing import Literal

from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    transaction_id: str
    cc_num: str
    merchant: str
    category: str
    amt: float = Field(gt=0)
    merch_lat: float = Field(ge=-90, le=90)
    merch_long: float = Field(ge=-180, le=180)
    unix_time: int


class ReasonCode(BaseModel):
    feature: str
    impact: float
    description: str


class ScoreResponse(BaseModel):
    transaction_id: str
    decision: Literal["APPROVE", "STEP_UP_OTP", "BLOCK"]
    risk_score: float
    model_version: str
    triggered_rules: list[str]
    reason_codes: list[ReasonCode]
    latency_ms: float
