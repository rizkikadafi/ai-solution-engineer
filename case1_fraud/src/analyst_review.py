"""Human-analyst review queue builder for Case 1."""

from case1_fraud.src.schemas import AnalystReviewItem, PredictionRecord


def build_review_queue(
    predictions: list[PredictionRecord],
    review_capacity: int,
) -> list[AnalystReviewItem]:
    """Convert top-ranked flagged predictions into analyst review items without auto-confirming fraud."""
    flagged = [p for p in predictions if p.review_status == "PENDING_ANALYST_REVIEW"]
    flagged.sort(key=lambda item: item.risk_rank)
    selected = flagged[: max(review_capacity, 0)]

    return [
        AnalystReviewItem(
            transaction_id=item.transaction_id,
            customer_ref=item.customer_ref,
            risk_score=item.risk_score,
            risk_rank=item.risk_rank,
            reason_codes=item.reason_codes,
            analyst_decision="PENDING",
            analyst_notes=(
                "Verify recent login device/IP history and promo redemption pattern before "
                "confirming fraud or releasing hold."
            ),
        )
        for item in selected
    ]
