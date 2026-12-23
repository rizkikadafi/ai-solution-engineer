"""Leakage, duplicate-event, and time-correctness tests for Case 1."""

import pandas as pd
from case1_fraud.src.features import FEATURE_COLUMNS, build_point_in_time_features, deduplicate_events
from case1_fraud.src.train import time_based_split


def _sample_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    customers = pd.DataFrame(
        [
            {
                "customer_id": "cust_0001",
                "signup_ts": "2026-08-01T00:00:00+00:00",
                "segment": "standard",
                "account_status": "active",
                "email": "cust1@example.test",
            }
        ]
    )
    transactions = pd.DataFrame(
        [
            {
                "transaction_id": "tx_1",
                "customer_id": "cust_0001",
                "event_ts": "2026-09-01T10:00:00+00:00",
                "amount": 100.0,
                "channel": "web",
                "promo_code": "",
                "is_confirmed_fraud": 0,
            },
            {
                "transaction_id": "tx_2",
                "customer_id": "cust_0001",
                "event_ts": "2026-09-01T10:30:00+00:00",
                "amount": 200.0,
                "channel": "mobile",
                "promo_code": "WELCOME10",
                "is_confirmed_fraud": 0,
            },
        ]
    )
    logins = pd.DataFrame(
        [
            {
                "login_id": "lg_1",
                "customer_id": "cust_0001",
                "login_ts": "2026-09-01T09:50:00+00:00",
                "device_id": "dev_a",
                "login_success": 1,
                "ip_address": "10.0.0.1",
            }
        ]
    )
    return customers, transactions, logins


def test_point_in_time_features_ignore_future_transactions() -> None:
    """Mutating or adding future transactions must never alter earlier transaction features."""
    customers, tx_base, logins = _sample_tables()
    feat_before = build_point_in_time_features(customers, tx_base, logins)

    future_tx = pd.DataFrame(
        [
            {
                "transaction_id": "tx_future",
                "customer_id": "cust_0001",
                "event_ts": "2026-09-01T12:00:00+00:00",
                "amount": 99999.0,
                "channel": "web",
                "promo_code": "PAYDAY20",
                "is_confirmed_fraud": 1,
            }
        ]
    )
    feat_after = build_point_in_time_features(customers, pd.concat([tx_base, future_tx], ignore_index=True), logins)
    past_after = feat_after[feat_after["transaction_id"].isin(["tx_1", "tx_2"])].reset_index(drop=True)

    pd.testing.assert_frame_equal(feat_before[FEATURE_COLUMNS], past_after[FEATURE_COLUMNS])


def test_point_in_time_features_ignore_future_logins() -> None:
    """Failed logins occurring after event_ts must not leak into earlier transaction features."""
    customers, tx_base, logins_base = _sample_tables()
    feat_before = build_point_in_time_features(customers, tx_base, logins_base)

    future_login = pd.DataFrame(
        [
            {
                "login_id": "lg_future_fail",
                "customer_id": "cust_0001",
                "login_ts": "2026-09-01T10:45:00+00:00",
                "device_id": "dev_evil",
                "login_success": 0,
                "ip_address": "198.51.100.9",
            }
        ]
    )
    feat_after = build_point_in_time_features(
        customers,
        tx_base,
        pd.concat([logins_base, future_login], ignore_index=True),
    )
    pd.testing.assert_frame_equal(feat_before[FEATURE_COLUMNS], feat_after[FEATURE_COLUMNS])


def test_duplicate_events_are_removed_before_aggregation() -> None:
    """Duplicate transaction_id and login_id rows must not inflate counts or sums."""
    customers, tx_base, logins_base = _sample_tables()
    dup_tx = pd.concat([tx_base, tx_base.iloc[[0]]], ignore_index=True)
    dup_logins = pd.concat([logins_base, logins_base.iloc[[0]]], ignore_index=True)

    deduped = deduplicate_events(dup_tx, key_col="transaction_id", timestamp_col="event_ts")
    assert len(deduped) == 2

    feat_clean = build_point_in_time_features(customers, tx_base, logins_base)
    feat_dup = build_point_in_time_features(customers, dup_tx, dup_logins)
    pd.testing.assert_frame_equal(feat_clean[FEATURE_COLUMNS], feat_dup[FEATURE_COLUMNS])


def test_time_based_split_prevents_temporal_overlap() -> None:
    """Train timestamps must strictly precede validation and holdout test timestamps."""
    rows = pd.DataFrame(
        {
            "transaction_id": [f"tx_{i}" for i in range(20)],
            "event_ts": pd.date_range("2026-09-01", periods=20, freq="D", tz="UTC"),
        }
    )
    train_df, val_df, test_df = time_based_split(rows)
    assert train_df["event_ts"].max() < val_df["event_ts"].min()
    assert val_df["event_ts"].max() < test_df["event_ts"].min()
