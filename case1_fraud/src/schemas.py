"""Typed schemas for Case 1 predictions, evaluation, and analyst review."""

from typing import Literal
from pydantic import BaseModel, Field


class PredictionRecord(BaseModel):
    """Single transaction risk prediction returned by batch inference."""

    transaction_id: str
    customer_ref: str = Field(description="Pseudonymized customer reference, never raw PII.")
    risk_score: float = Field(ge=0.0, le=1.0)
    risk_rank: int = Field(ge=1)
    reason_codes: list[str] = Field(default_factory=list)
    model_version: str
    review_status: Literal["PENDING_ANALYST_REVIEW", "BELOW_THRESHOLD"] = "PENDING_ANALYST_REVIEW"


class AnalystReviewItem(BaseModel):
    """Queue item presented to a human analyst; never auto-confirms fraud."""

    transaction_id: str
    customer_ref: str
    risk_score: float = Field(ge=0.0, le=1.0)
    risk_rank: int = Field(ge=1)
    reason_codes: list[str]
    analyst_decision: Literal["PENDING", "CONFIRMED_FRAUD", "FALSE_POSITIVE", "NEEDS_INFO"] = "PENDING"
    analyst_notes: str = ""
