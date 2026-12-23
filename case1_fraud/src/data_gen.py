"""Synthetic multi-table dataset generator CLI for Case 1."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import numpy as np
import pandas as pd
from case1_fraud.src.config import DATA_RAW_DIR, FraudConfig

import logging
import os

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _build_customers(
    rng: np.random.Generator, n_customers: int, start_dt: datetime
) -> pd.DataFrame:
    segments = rng.choice(
        ["standard", "premium", "new_user"], size=n_customers, p=[0.6, 0.25, 0.15]
    )
    signup_offsets = rng.integers(1, 180, size=n_customers)
    rows = []
    for idx in range(n_customers):
        cust_id = f"cust_{idx:04d}"
        signup_ts = start_dt - timedelta(days=int(signup_offsets[idx]))
        # ~5% blocked accounts, many of which are KYC/velocity holds, not confirmed fraud
        status = "blocked" if rng.random() < 0.05 else "active"
        rows.append(
            {
                "customer_id": cust_id,
                "signup_ts": signup_ts.isoformat(),
                "segment": str(segments[idx]),
                "account_status": status,
                "email": f"synthetic.user{idx}@example.test",
            }
        )
    logger.info(f"Generated {n_customers} customer data.")
    return pd.DataFrame(rows)


def _build_promotions() -> pd.DataFrame:
    logger.info("Generated promotions data.")
    return pd.DataFrame(
        [
            {
                "promo_code": "WELCOME10",
                "discount_pct": 10.0,
                "max_uses_per_customer": 1,
                "is_high_risk_campaign": 1,
            },
            {
                "promo_code": "PAYDAY20",
                "discount_pct": 20.0,
                "max_uses_per_customer": 2,
                "is_high_risk_campaign": 1,
            },
            {
                "promo_code": "LOYAL5",
                "discount_pct": 5.0,
                "max_uses_per_customer": 10,
                "is_high_risk_campaign": 0,
            },
            {
                "promo_code": "FLASH15",
                "discount_pct": 15.0,
                "max_uses_per_customer": 3,
                "is_high_risk_campaign": 0,
            },
        ]
    )


def generate_synthetic_tables(
    output_dir: Path,
    seed: int = 42,
    n_transactions: int = 4000,
    horizon_days: int = 60,
    n_customers: int = 500,
) -> dict[str, int]:
    """Generate 4 related synthetic CSVs with realistic overlap and data-quality issues."""
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    start_dt = datetime(2026, 9, 1, 0, 0, 0, tzinfo=timezone.utc)

    customers_df = _build_customers(rng, n_customers=n_customers, start_dt=start_dt)
    promotions_df = _build_promotions()
    promo_codes = promotions_df["promo_code"].tolist()

    cust_ids = customers_df["customer_id"].tolist()
    home_devices = {cid: f"dev_{i:04d}" for i, cid in enumerate(cust_ids)}
    cust_base_amount = {cid: float(rng.uniform(25.0, 180.0)) for cid in cust_ids}
    risky_customers = set(
        rng.choice(cust_ids, size=int(n_customers * 0.05), replace=False)
    )

    tx_rows: list[dict[str, object]] = []
    login_rows: list[dict[str, object]] = []
    login_seq = 0
    tx_seq = 0

    base_times = sorted(
        float(x) for x in rng.uniform(0, horizon_days * 86400, size=n_transactions)
    )
    i = 0
    while i < n_transactions:
        cid = str(rng.choice(cust_ids))
        event_dt = start_dt + timedelta(seconds=base_times[i])
        is_fraud_event = (cid in risky_customers and rng.random() < 0.16) or (
            rng.random() < 0.011
        )

        if is_fraud_event:
            stealth_mode = rng.random() < 0.35
            fraud_dev = (
                home_devices[cid]
                if stealth_mode
                else f"dev_unknown_{rng.integers(1000, 9999)}"
            )
            fraud_ip = f"198.51.100.{int(rng.integers(1, 254))}"

            if not stealth_mode:
                n_fails = int(rng.integers(1, 3))
                for f_idx in range(n_fails):
                    login_seq += 1
                    login_rows.append(
                        {
                            "login_id": f"lg_{login_seq:06d}",
                            "customer_id": cid,
                            "login_ts": (
                                event_dt
                                - timedelta(seconds=300 * (n_fails - f_idx) + 120)
                            ).isoformat(),
                            "device_id": fraud_dev,
                            "login_success": 0,
                            "ip_address": fraud_ip,
                        }
                    )
                login_seq += 1
                login_rows.append(
                    {
                        "login_id": f"lg_{login_seq:06d}",
                        "customer_id": cid,
                        "login_ts": (event_dt - timedelta(seconds=90)).isoformat(),
                        "device_id": fraud_dev,
                        "login_success": 1,
                        "ip_address": fraud_ip,
                    }
                )

            burst_len = 1 if stealth_mode else int(rng.integers(1, 4))
            for b in range(burst_len):
                if i >= n_transactions:
                    break
                tx_seq += 1
                burst_dt = event_dt + timedelta(seconds=b * int(rng.integers(180, 900)))
                amt_mult = (
                    float(rng.uniform(1.5, 3.0))
                    if stealth_mode
                    else float(rng.uniform(2.2, 5.5))
                )
                promo = (
                    str(rng.choice(["WELCOME10", "PAYDAY20", ""]))
                    if stealth_mode
                    else str(rng.choice(["WELCOME10", "PAYDAY20"], p=[0.5, 0.5]))
                )
                tx_rows.append(
                    {
                        "transaction_id": f"tx_{tx_seq:06d}",
                        "customer_id": cid,
                        "event_ts": burst_dt.isoformat(),
                        "amount": round(cust_base_amount[cid] * amt_mult, 2),
                        "channel": str(rng.choice(["web", "mobile"], p=[0.65, 0.35])),
                        "promo_code": promo,
                        "is_confirmed_fraud": 1,
                    }
                )
                i += 1
            continue

        # Legitimate transaction, including realistic false-positive lookalikes (~6% of legit)
        lookalike = rng.random() < 0.06
        if lookalike or rng.random() < 0.78:
            used_device = (
                f"dev_upgrade_{rng.integers(100, 999)}"
                if (lookalike and rng.random() < 0.6)
                else home_devices[cid]
            )
            ip_addr = f"10.0.{int(rng.integers(1, 200))}.{int(rng.integers(1, 254))}"
            if lookalike and rng.random() < 0.5:
                login_seq += 1
                login_rows.append(
                    {
                        "login_id": f"lg_{login_seq:06d}",
                        "customer_id": cid,
                        "login_ts": (
                            event_dt - timedelta(seconds=int(rng.integers(240, 1200)))
                        ).isoformat(),
                        "device_id": used_device,
                        "login_success": 0,
                        "ip_address": ip_addr,
                    }
                )
            login_seq += 1
            login_rows.append(
                {
                    "login_id": f"lg_{login_seq:06d}",
                    "customer_id": cid,
                    "login_ts": (
                        event_dt - timedelta(seconds=int(rng.integers(60, 5400)))
                    ).isoformat(),
                    "device_id": used_device,
                    "login_success": 1,
                    "ip_address": ip_addr,
                }
            )

        tx_seq += 1
        amt_mult = (
            float(rng.uniform(2.3, 4.2))
            if lookalike
            else float(rng.lognormal(0.0, 0.42))
        )
        use_promo = lookalike or (rng.random() < 0.22)
        tx_rows.append(
            {
                "transaction_id": f"tx_{tx_seq:06d}",
                "customer_id": cid,
                "event_ts": event_dt.isoformat(),
                "amount": round(max(5.0, cust_base_amount[cid] * amt_mult), 2),
                "channel": str(rng.choice(["web", "mobile", "pos"], p=[0.4, 0.4, 0.2])),
                "promo_code": str(rng.choice(promo_codes)) if use_promo else "",
                "is_confirmed_fraud": 0,
            }
        )
        i += 1

    tx_df = pd.DataFrame(tx_rows)
    login_df = pd.DataFrame(login_rows)

    # Inject documented data-quality issues
    n_missing_cid = max(1, int(len(tx_df) * 0.015))
    missing_idx = rng.choice(tx_df.index, size=n_missing_cid, replace=False)
    tx_df.loc[missing_idx, "customer_id"] = None

    n_dirty_cid = max(1, int(len(tx_df) * 0.02))
    dirty_idx = rng.choice(
        tx_df.dropna(subset=["customer_id"]).index, size=n_dirty_cid, replace=False
    )
    tx_df.loc[dirty_idx, "customer_id"] = (
        tx_df.loc[dirty_idx, "customer_id"]
        .astype(str)
        .str.upper()
        .apply(lambda s: f" {s} ")
    )

    n_invalid_amt = max(1, int(len(tx_df) * 0.005))
    invalid_amt_idx = rng.choice(tx_df.index, size=n_invalid_amt, replace=False)
    tx_df.loc[invalid_amt_idx, "amount"] = -15.0

    n_dup_tx = max(1, int(len(tx_df) * 0.02))
    dup_tx = tx_df.sample(n=n_dup_tx, random_state=seed)
    tx_df = (
        pd.concat([tx_df, dup_tx], ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )

    n_dup_login = max(1, int(len(login_df) * 0.02))
    dup_login = login_df.sample(n=n_dup_login, random_state=seed)
    login_df = (
        pd.concat([login_df, dup_login], ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )

    customers_df.to_csv(output_dir / "customers.csv", index=False)
    tx_df.to_csv(output_dir / "transactions.csv", index=False)
    login_df.to_csv(output_dir / "device_logins.csv", index=False)
    promotions_df.to_csv(output_dir / "promotions.csv", index=False)

    logger.info("Generated transactions data.")

    quality_report = {
        "seed": seed,
        "customers_rows": int(len(customers_df)),
        "blocked_customers_non_fraud_note": int(
            (customers_df["account_status"] == "blocked").sum()
        ),
        "transactions_raw_rows": int(len(tx_df)),
        "device_logins_raw_rows": int(len(login_df)),
        "promotions_rows": int(len(promotions_df)),
        "injected_missing_customer_id": n_missing_cid,
        "injected_inconsistent_customer_id_casing": n_dirty_cid,
        "injected_negative_amounts": n_invalid_amt,
        "injected_duplicate_transactions": n_dup_tx,
        "injected_duplicate_logins": n_dup_login,
    }
    (output_dir / "data_quality_report.json").write_text(
        json.dumps(quality_report, indent=2), encoding="utf-8"
    )
    return quality_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate synthetic fraud tables for Case 1."
    )
    parser.add_argument("--output-dir", type=Path, default=DATA_RAW_DIR)
    parser.add_argument("--seed", type=int, default=FraudConfig().random_seed)
    parser.add_argument("--n-transactions", type=int, default=4000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = generate_synthetic_tables(
        output_dir=args.output_dir,
        seed=args.seed,
        n_transactions=args.n_transactions,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
