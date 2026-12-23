"""Data cleaning, deduplication, and point-in-time feature engineering for Case 1."""

from bisect import bisect_left
import logging
import numpy as np
import pandas as pd
from case1_fraud.src.privacy import (
    drop_pii_columns,
    pseudonymize_identifier,
    sanitize_log_message,
    validate_required_columns,
)

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "amount",
    "tx_count_1h",
    "tx_count_24h",
    "tx_sum_24h",
    "cust_hist_tx_count",
    "amount_vs_hist_ratio",
    "minutes_since_prev_tx",
    "promo_reuse_count_7d",
    "login_count_24h",
    "failed_login_count_24h",
    "distinct_devices_7d",
    "most_recent_login_is_new_device",
    "minutes_since_last_login",
    "account_age_hours",
    "has_promo",
    "promo_discount_pct",
    "is_high_risk_campaign",
    "is_web_channel",
    "is_mobile_channel",
]


def deduplicate_events(df: pd.DataFrame, key_col: str, timestamp_col: str) -> pd.DataFrame:
    """Remove duplicate event records deterministically after sorting by timestamp."""
    if df.empty:
        return df.copy()
    ordered = df.sort_values(by=[timestamp_col, key_col], kind="mergesort")
    return ordered.drop_duplicates(subset=[key_col], keep="first").reset_index(drop=True)


def _canonicalize_id(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.strip().str.lower()
    return cleaned.replace({"": pd.NA, "nan": pd.NA, "none": pd.NA})


def clean_tables(
    customers: pd.DataFrame,
    transactions: pd.DataFrame,
    device_logins: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Validate schemas, canonicalize IDs, drop invalid rows, and deduplicate events."""
    validate_required_columns(customers.columns, ["customer_id", "signup_ts", "segment"], "customers")
    validate_required_columns(
        transactions.columns,
        ["transaction_id", "customer_id", "event_ts", "amount", "channel"],
        "transactions",
    )
    validate_required_columns(
        device_logins.columns,
        ["login_id", "customer_id", "login_ts", "device_id", "login_success"],
        "device_logins",
    )

    cust = customers[drop_pii_columns(list(customers.columns))].copy()
    cust["customer_id"] = _canonicalize_id(cust["customer_id"])
    cust["signup_ts"] = pd.to_datetime(cust["signup_ts"], utc=True, errors="coerce")
    cust = cust.dropna(subset=["customer_id", "signup_ts"]).drop_duplicates(subset=["customer_id"], keep="first")

    tx = transactions[drop_pii_columns(list(transactions.columns))].copy()
    raw_tx_count = len(tx)
    tx["customer_id"] = _canonicalize_id(tx["customer_id"])
    tx["event_ts"] = pd.to_datetime(tx["event_ts"], utc=True, errors="coerce")
    tx["amount"] = pd.to_numeric(tx["amount"], errors="coerce")
    tx["promo_code"] = tx.get("promo_code", pd.Series("", index=tx.index)).fillna("").astype(str).str.strip().str.upper()

    tx = tx.dropna(subset=["transaction_id", "customer_id", "event_ts", "amount"])
    tx = tx[tx["amount"] > 0].copy()
    valid_after_clean = len(tx)
    tx = deduplicate_events(tx, key_col="transaction_id", timestamp_col="event_ts")

    logins = device_logins[drop_pii_columns(list(device_logins.columns))].copy()
    raw_login_count = len(logins)
    logins["customer_id"] = _canonicalize_id(logins["customer_id"])
    logins["login_ts"] = pd.to_datetime(logins["login_ts"], utc=True, errors="coerce")
    logins["device_id"] = logins["device_id"].fillna("unknown").astype(str).str.strip()
    logins["login_success"] = pd.to_numeric(logins["login_success"], errors="coerce").fillna(0).astype(int)
    logins = logins.dropna(subset=["login_id", "customer_id", "login_ts"])
    logins = deduplicate_events(logins, key_col="login_id", timestamp_col="login_ts")

    stats = {
        "transactions_raw": int(raw_tx_count),
        "transactions_dropped_invalid": int(raw_tx_count - valid_after_clean),
        "transactions_deduplicated_removed": int(valid_after_clean - len(tx)),
        "transactions_clean": int(len(tx)),
        "logins_raw": int(raw_login_count),
        "logins_clean": int(len(logins)),
    }
    logger.info(sanitize_log_message(f"Cleaned Case 1 tables: {stats}"))
    return cust, tx, logins, stats


def _compute_customer_tx_history(
    cust_tx: pd.DataFrame,
) -> dict[str, list[float]]:
    """Compute strictly prior (< event_ts) transaction behavioral features for one customer."""
    ts_list = (cust_tx["event_ts"].astype("int64") // 10**9).tolist()
    amounts = cust_tx["amount"].astype(float).tolist()
    promos = cust_tx["promo_code"].tolist()

    # Prefix sums allow O(log N) window sums strictly over indices < idx_before
    prefix_sum = [0.0]
    for amt in amounts:
        prefix_sum.append(prefix_sum[-1] + amt)

    out: dict[str, list[float]] = {
        "tx_count_1h": [],
        "tx_count_24h": [],
        "tx_sum_24h": [],
        "cust_hist_tx_count": [],
        "amount_vs_hist_ratio": [],
        "minutes_since_prev_tx": [],
        "promo_reuse_count_7d": [],
    }
    for i, t in enumerate(ts_list):
        idx_before = bisect_left(ts_list, t)
        idx_1h = bisect_left(ts_list, t - 3600, 0, idx_before)
        idx_24h = bisect_left(ts_list, t - 86400, 0, idx_before)
        idx_7d = bisect_left(ts_list, t - 7 * 86400, 0, idx_before)

        hist_count = idx_before
        hist_sum = prefix_sum[idx_before]
        hist_mean = (hist_sum / hist_count) if hist_count > 0 else amounts[i]
        minutes_prev = ((t - ts_list[idx_before - 1]) / 60.0) if idx_before > 0 else 99999.0
        promo_7d = sum(1 for p in promos[idx_7d:idx_before] if p != "")

        out["tx_count_1h"].append(float(idx_before - idx_1h))
        out["tx_count_24h"].append(float(idx_before - idx_24h))
        out["tx_sum_24h"].append(float(prefix_sum[idx_before] - prefix_sum[idx_24h]))
        out["cust_hist_tx_count"].append(float(hist_count))
        out["amount_vs_hist_ratio"].append(float(amounts[i] / max(hist_mean, 1.0)))
        out["minutes_since_prev_tx"].append(float(minutes_prev))
        out["promo_reuse_count_7d"].append(float(promo_7d))
    return out


def _compute_customer_login_history(
    tx_ts_list: list[int],
    cust_logins: pd.DataFrame,
) -> dict[str, list[float]]:
    """Compute strictly prior (< event_ts) login and device features for one customer."""
    if cust_logins.empty:
        n = len(tx_ts_list)
        return {
            "login_count_24h": [0.0] * n,
            "failed_login_count_24h": [0.0] * n,
            "distinct_devices_7d": [0.0] * n,
            "most_recent_login_is_new_device": [0.0] * n,
            "minutes_since_last_login": [99999.0] * n,
        }

    login_ts = (cust_logins["login_ts"].astype("int64") // 10**9).tolist()
    devices = cust_logins["device_id"].tolist()
    successes = cust_logins["login_success"].tolist()

    # Precompute whether each login introduced a device unseen in all earlier logins
    seen_devices: set[str] = set()
    login_is_new_dev: list[int] = []
    for dev in devices:
        login_is_new_dev.append(0 if dev in seen_devices else 1)
        seen_devices.add(dev)

    out: dict[str, list[float]] = {
        "login_count_24h": [],
        "failed_login_count_24h": [],
        "distinct_devices_7d": [],
        "most_recent_login_is_new_device": [],
        "minutes_since_last_login": [],
    }
    for t in tx_ts_list:
        idx_before = bisect_left(login_ts, t)
        idx_24h = bisect_left(login_ts, t - 86400, 0, idx_before)
        idx_7d = bisect_left(login_ts, t - 7 * 86400, 0, idx_before)

        out["login_count_24h"].append(float(idx_before - idx_24h))
        out["failed_login_count_24h"].append(float(sum(1 for s in successes[idx_24h:idx_before] if s == 0)))
        out["distinct_devices_7d"].append(float(len(set(devices[idx_7d:idx_before]))))
        if idx_before > 0:
            out["most_recent_login_is_new_device"].append(float(login_is_new_dev[idx_before - 1]))
            out["minutes_since_last_login"].append(float((t - login_ts[idx_before - 1]) / 60.0))
        else:
            out["most_recent_login_is_new_device"].append(0.0)
            out["minutes_since_last_login"].append(99999.0)
    return out


def build_point_in_time_features(
    customers: pd.DataFrame,
    transactions: pd.DataFrame,
    device_logins: pd.DataFrame,
    promotions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Join tables and engineer behavioral features strictly using events prior to transaction time."""
    cust, tx, logins, _ = clean_tables(customers, transactions, device_logins)
    if tx.empty:
        raise ValueError("No valid transactions remain after cleaning.")

    tx = tx.sort_values(by=["customer_id", "event_ts", "transaction_id"], kind="mergesort").reset_index(drop=True)
    logins = logins.sort_values(by=["customer_id", "login_ts", "login_id"], kind="mergesort").reset_index(drop=True)

    login_groups = {cid: grp for cid, grp in logins.groupby("customer_id", sort=False)}
    feature_parts: list[pd.DataFrame] = []

    for cid, cust_tx in tx.groupby("customer_id", sort=False):
        tx_hist = _compute_customer_tx_history(cust_tx)
        tx_ts_list = (cust_tx["event_ts"].astype("int64") // 10**9).tolist()
        cust_logins = login_groups.get(cid, pd.DataFrame())
        login_hist = _compute_customer_login_history(tx_ts_list, cust_logins)

        part = cust_tx.copy()
        for col, vals in {**tx_hist, **login_hist}.items():
            part[col] = vals
        feature_parts.append(part)

    enriched = pd.concat(feature_parts, ignore_index=True)
    enriched = enriched.merge(cust[["customer_id", "signup_ts"]], on="customer_id", how="left")
    age_hours = (enriched["event_ts"] - enriched["signup_ts"]).dt.total_seconds() / 3600.0
    enriched["account_age_hours"] = np.clip(age_hours.fillna(0.0), 0.0, None)

    if promotions is not None and not promotions.empty:
        promos = promotions.copy()
        promos["promo_code"] = promos["promo_code"].astype(str).str.strip().str.upper()
        enriched = enriched.merge(
            promos[["promo_code", "discount_pct", "is_high_risk_campaign"]],
            on="promo_code",
            how="left",
        )
    else:
        enriched["discount_pct"] = 0.0
        enriched["is_high_risk_campaign"] = 0

    enriched["has_promo"] = (enriched["promo_code"] != "").astype(float)
    enriched["promo_discount_pct"] = enriched["discount_pct"].fillna(0.0).astype(float)
    enriched["is_high_risk_campaign"] = enriched["is_high_risk_campaign"].fillna(0.0).astype(float)
    enriched["is_web_channel"] = (enriched["channel"] == "web").astype(float)
    enriched["is_mobile_channel"] = (enriched["channel"] == "mobile").astype(float)

    # Replace raw customer_id with non-reversible pseudonym before returning
    enriched["customer_ref"] = enriched["customer_id"].astype(str).map(pseudonymize_identifier)
    enriched = enriched.sort_values(by=["event_ts", "transaction_id"], kind="mergesort").reset_index(drop=True)

    keep_cols = ["transaction_id", "customer_ref", "event_ts"] + FEATURE_COLUMNS
    if "is_confirmed_fraud" in enriched.columns:
        keep_cols.append("is_confirmed_fraud")
    return enriched[keep_cols]
