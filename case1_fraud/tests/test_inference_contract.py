"""Inference output contract & analyst-review tests for Case 1."""

import json
from pathlib import Path
from case1_fraud.src.data_gen import generate_synthetic_tables
from case1_fraud.src.predict import build_parser, run_batch_predict
from case1_fraud.src.schemas import AnalystReviewItem, PredictionRecord
from case1_fraud.src.train import run_training


def test_end_to_end_training_and_batch_prediction_contract(tmp_path: Path) -> None:
    """Run synthetic generation -> training -> batch prediction and verify contracts."""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "outputs"
    generate_synthetic_tables(output_dir=raw_dir, seed=42, n_transactions=400, n_customers=80)
    comparison = run_training(raw_dir=raw_dir, outputs_dir=out_dir)

    assert set(comparison["test_metrics"].keys()) == {
        "rule_baseline",
        "logistic_regression",
        "hist_gradient_boosting",
    }
    assert (out_dir / "model_artifact.joblib").exists()

    pred_path = out_dir / "predictions.json"
    records = run_batch_predict(
        input_dir=raw_dir,
        output_path=pred_path,
        top_k=15,
        artifact_path=out_dir / "model_artifact.joblib",
    )
    assert len(records) > 0
    assert [r.risk_rank for r in records] == list(range(1, len(records) + 1))
    assert all(0.0 <= r.risk_score <= 1.0 for r in records)
    assert all(r.model_version == "fraud-v0.1.0" for r in records)
    assert all(len(r.reason_codes) >= 1 for r in records[:15])

    queue_data = json.loads((out_dir / "analyst_review_queue.json").read_text(encoding="utf-8"))
    assert len(queue_data) <= 15
    for item in queue_data:
        parsed = AnalystReviewItem.model_validate(item)
        assert parsed.analyst_decision == "PENDING"


def test_prediction_record_requires_review_not_auto_fraud_label() -> None:
    """Flagged predictions must route to analyst review, never auto-confirm fraud."""
    record = PredictionRecord(
        transaction_id="tx_001",
        customer_ref="cust_abc123",
        risk_score=0.87,
        risk_rank=1,
        reason_codes=["HIGH_TX_VELOCITY_1H"],
        model_version="fraud-v0.1.0",
    )
    assert record.review_status == "PENDING_ANALYST_REVIEW"


def test_predict_cli_parser_accepts_expected_arguments() -> None:
    """CLI contract check for predict.py."""
    args = build_parser().parse_args(["--top-k", "25"])
    assert args.top_k == 25
