"""Privacy-by-Design & negative security tests for Case 1 (>= 2 tests required)."""

from pathlib import Path
import pandas as pd
import pytest
from case1_fraud.src.data_gen import generate_synthetic_tables
from case1_fraud.src.features import build_point_in_time_features
from case1_fraud.src.privacy import (
    drop_pii_columns,
    hash_ip_address,
    pseudonymize_identifier,
    sanitize_log_message,
)
from case1_fraud.src.train import load_raw_tables


def test_pii_is_excluded_from_features_and_pseudonymized(tmp_path: Path) -> None:
    """Control: raw email, IP addresses, and customer_id are removed from model features."""
    raw_dir = tmp_path / "raw"
    generate_synthetic_tables(output_dir=raw_dir, seed=42, n_transactions=120, n_customers=30)
    customers, transactions, device_logins, promotions = load_raw_tables(raw_dir)
    features_df = build_point_in_time_features(customers, transactions, device_logins, promotions)

    assert "email" not in features_df.columns
    assert "ip_address" not in features_df.columns
    assert "customer_id" not in features_df.columns
    assert "customer_ref" in features_df.columns
    assert features_df["customer_ref"].str.startswith("cust_").all()

    hashed_ip = hash_ip_address("198.51.100.42")
    assert "198.51.100.42" not in hashed_ip
    assert pseudonymize_identifier("cust_0001") != "cust_0001"


def test_negative_pii_does_not_leak_to_logs_and_invalid_schema_fails_safely() -> None:
    """Negative security tests: log sanitization masks email/IP and bad schema fails cleanly."""
    log_line = sanitize_log_message(
        "Review failed for user jane.doe@example.com from IP 203.0.113.55"
    )
    assert "jane.doe@example.com" not in log_line
    assert "203.0.113.55" not in log_line
    assert "[REDACTED_EMAIL]" in log_line
    assert "[REDACTED_IP]" in log_line

    assert drop_pii_columns(["transaction_id", "amount", "email", "ip_address"]) == [
        "transaction_id",
        "amount",
    ]

    bad_tx = pd.DataFrame([{"transaction_id": "tx_1"}])
    with pytest.raises(ValueError, match="missing required columns"):
        build_point_in_time_features(
            customers=pd.DataFrame([{"customer_id": "c1", "signup_ts": "2026-09-01", "segment": "std"}]),
            transactions=bad_tx,
            device_logins=pd.DataFrame(
                [{"login_id": "l1", "customer_id": "c1", "login_ts": "2026-09-01", "device_id": "d1", "login_success": 1}]
            ),
        )
