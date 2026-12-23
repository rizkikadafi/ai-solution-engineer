"""Batch prediction CLI for Case 1."""

import argparse
import json
from pathlib import Path
import joblib
import pandas as pd

from case1_fraud.src.analyst_review import build_review_queue
from case1_fraud.src.config import DATA_RAW_DIR, OUTPUTS_DIR, FraudConfig
from case1_fraud.src.features import build_point_in_time_features
from case1_fraud.src.schemas import PredictionRecord
from case1_fraud.src.train import load_raw_tables


def derive_reason_codes(row: pd.Series) -> list[str]:
    """Map behavioral feature triggers to human-readable analyst reason codes."""
    codes: list[str] = []
    if float(row["tx_count_1h"]) >= 1:
        codes.append("HIGH_TX_VELOCITY_1H")
    if float(row["tx_count_24h"]) >= 3:
        codes.append("HIGH_TX_VELOCITY_24H")
    if float(row["amount_vs_hist_ratio"]) >= 2.5:
        codes.append("AMOUNT_SPIKE_VS_HISTORY")
    if float(row["failed_login_count_24h"]) >= 1:
        codes.append("RECENT_FAILED_LOGINS_24H")
    if float(row["most_recent_login_is_new_device"]) >= 1:
        codes.append("NEW_DEVICE_LOGIN")
    if float(row["is_high_risk_campaign"]) >= 1:
        codes.append("HIGH_RISK_PROMO_CAMPAIGN")
    if float(row["promo_reuse_count_7d"]) >= 2:
        codes.append("REPEATED_PROMO_USAGE_7D")
    return codes or ["ELEVATED_COMPOSITE_RISK"]


def run_batch_predict(
    input_dir: Path,
    output_path: Path,
    top_k: int,
    artifact_path: Path | None = None,
    holdout_only: bool = True,
) -> list[PredictionRecord]:
    """Score transactions and emit risk scores, ranks, reason codes, and analyst review queue."""
    artifact_file = artifact_path or (OUTPUTS_DIR / "model_artifact.joblib")
    artifact = joblib.load(artifact_file)

    customers, transactions, device_logins, promotions = load_raw_tables(input_dir)
    features_df = build_point_in_time_features(customers, transactions, device_logins, promotions)

    # By default score the holdout test window so evaluation predictions do not overlap training rows
    if holdout_only and "test_start_ts" in artifact:
        test_start = pd.Timestamp(artifact["test_start_ts"])
        features_df = features_df[features_df["event_ts"] >= test_start].reset_index(drop=True)

    feature_cols: list[str] = artifact["feature_columns"]
    model = artifact["model"]
    scores = model.predict_proba(features_df[feature_cols])[:, 1]

    scored = features_df.copy()
    scored["risk_score"] = scores
    scored = scored.sort_values(by=["risk_score", "transaction_id"], ascending=[False, True], kind="mergesort").reset_index(drop=True)

    threshold = float(artifact.get("threshold", FraudConfig().risk_threshold))
    model_version = str(artifact.get("model_version", FraudConfig().model_version))

    records: list[PredictionRecord] = []
    for idx, row in scored.iterrows():
        rank = idx + 1
        score_val = round(float(row["risk_score"]), 6)
        flagged = rank <= top_k or score_val >= threshold
        records.append(
            PredictionRecord(
                transaction_id=str(row["transaction_id"]),
                customer_ref=str(row["customer_ref"]),
                risk_score=score_val,
                risk_rank=rank,
                reason_codes=derive_reason_codes(row),
                model_version=model_version,
                review_status="PENDING_ANALYST_REVIEW" if flagged else "BELOW_THRESHOLD",
            )
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps([r.model_dump() for r in records[: max(top_k * 2, 100)]], indent=2),
        encoding="utf-8",
    )

    queue = build_review_queue(records, review_capacity=top_k)
    queue_path = output_path.parent / "analyst_review_queue.json"
    queue_path.write_text(json.dumps([q.model_dump() for q in queue], indent=2), encoding="utf-8")
    return records


def build_parser() -> argparse.ArgumentParser:
    cfg = FraudConfig()
    parser = argparse.ArgumentParser(description="Run batch fraud risk prediction.")
    parser.add_argument("--input-dir", type=Path, default=DATA_RAW_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUTS_DIR / "predictions.json")
    parser.add_argument("--top-k", type=int, default=cfg.review_capacity)
    parser.add_argument("--artifact", type=Path, default=OUTPUTS_DIR / "model_artifact.joblib")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    records = run_batch_predict(
        input_dir=args.input_dir,
        output_path=args.output,
        top_k=args.top_k,
        artifact_path=args.artifact,
    )
    flagged_count = sum(1 for r in records if r.review_status == "PENDING_ANALYST_REVIEW")
    print(f"Scored {len(records)} transactions; flagged {flagged_count} for analyst review (top_k={args.top_k}).")


if __name__ == "__main__":
    main()
