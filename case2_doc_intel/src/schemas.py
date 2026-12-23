"""Pydantic validation schemas for Case 2 document extraction."""

from datetime import date
from typing import Literal
from pydantic import BaseModel, Field, model_validator


class ExtractedInvoice(BaseModel):
    """Structured invoice payload (>= 5 required business fields) with review flags."""

    invoice_number: str | None = None
    vendor_name: str | None = None
    invoice_date: date | None = None
    currency: str | None = Field(default=None, min_length=3, max_length=3)
    total_amount: float | None = Field(default=None, ge=0.0)
    tax_amount: float | None = Field(default=None, ge=0.0)

    # Uncalibrated heuristic score from extractor; never presented as calibrated probability.
    heuristic_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    missing_fields: list[str] = Field(default_factory=list)
    needs_manual_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def flag_missing_or_low_confidence(self) -> "ExtractedInvoice":
        """Mark missing required fields and route incomplete results to manual review."""
        required = ("invoice_number", "vendor_name", "invoice_date", "currency", "total_amount")
        missing = [field for field in required if getattr(self, field) is None]
        self.missing_fields = missing
        if missing:
            self.needs_manual_review = True
            msg = f"Missing fields: {', '.join(missing)}"
            if msg not in self.review_reasons:
                self.review_reasons.append(msg)
        return self


class ExtractionResult(BaseModel):
    """Pipeline response envelope including safe failure status, privacy mode, and usage."""

    source_file: str
    status: Literal["ok", "manual_review", "rejected_invalid_file", "blocked_by_policy"]
    sensitivity: Literal["standard", "confidential"] = "standard"
    llm_backend_used: str = "none"
    extracted: ExtractedInvoice | None = None
    error_message: str | None = None
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
