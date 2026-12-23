"""Time-based split and baseline vs. alternative ML training CLI for Case 1."""

import argparse
import json
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from case1_fraud.src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, OUTPUTS_DIR, FraudConfig
from case1_fraud.src.evaluate import compute_fraud_metrics
from case1_fraud.src.features import FEATURE_COLUMNS, build_point_in_time_features

FEATURE_DEFINITIONS = {
    "amount": "Transaction amount (> 0).",
    "tx_count_1h": "Prior customer transaction count strictly before event_ts within 1 hour.",
    "tx_count_24h": "Prior customer transaction count strictly before event_ts within 24 hours.",
    "tx_sum_24h": "Prior customer transaction spend strictly before event_ts within 24 hours.",
    "cust_hist_tx_count": "Total prior customer transactions strictly before event_ts.",
    "amount_vs_hist_ratio": "Current amount divided by prior customer historical mean amount.",
    "minutes_since_prev_tx": "Minutes elapsed since the customer's immediately prior transaction.",
    "promo_reuse_count_7d": "Number of prior promo transactions by this customer in the last 7 days.",
    "login_count_24h": "Prior login events strictly before event_ts within 24 hours.",
    "failed_login_count_24h": "Prior failed login attempts strictly before event_ts within 24 hours.",
    "distinct_devices_7d": "Distinct device_id values seen in prior logins within 7 days.",
    "most_recent_login_is_new_device": "1 if the customer's latest prior login introduced a previously unseen device.",
    "minutes_since_last_login": "Minutes elapsed since the customer's latest login prior to event_ts.",
    "account_age_hours": "Hours elapsed between signup_ts and event_ts.",
    "has_promo": "1 if a promotion code was applied.",
    "promo_discount_pct": "Promotion discount percentage from promotions catalog.",
    "is_high_risk_campaign": "1 if promo_code belongs to a high-abuse acquisition campaign.",
    "is_web_channel": "1 if channel == 'web'.",
    "is_mobile_channel": "1 if channel == 'mobile'.",
}


def load_raw_tables(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Load the four relational CSV tables from raw_dir."""
    customers = pd.read_csv(raw_dir / "customers.csv")
    transactions = pd.read_csv(raw_dir / "transactions.csv")
    device_logins = pd.read_csv(raw_dir / "device_logins.csv")
    promo_path = raw_dir / "promotions.csv"
    promotions = pd.read_csv(promo_path) if promo_path.exists() else None
    return customers, transactions, device_logins, promotions


def rule_baseline_scores(df: pd.DataFrame) -> np.ndarray:
    """Transparent heuristic baseline score in [0, 1] using velocity, spike, and device signals."""
    score = (
        0.25 * (df["tx_count_1h"] >= 1).astype(float)
        + 0.25 * (df["amount_vs_hist_ratio"] >= 2.5).astype(float)
        + 0.20 * (df["failed_login_count_24h"] >= 1).astype(float)
        + 0.15 * (df["most_recent_login_is_new_device"] >= 1).astype(float)
        + 0.15 * (df["is_high_risk_campaign"] >= 1).astype(float)
    )
    return np.clip(score.to_numpy(dtype=float), 0.0, 1.0)


def time_based_split(
    features_df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically by event_ts with strictly non-overlapping timestamps."""
    ordered = features_df.sort_values(by=["event_ts", "transaction_id"], kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    val_start_ts = ordered.loc[int(n * train_frac), "event_ts"]
    test_start_ts = ordered.loc[int(n * (train_frac + val_frac)), "event_ts"]

    train_df = ordered[ordered["event_ts"] < val_start_ts].reset_index(drop=True)
    val_df = ordered[(ordered["event_ts"] >= val_start_ts) & (ordered["event_ts"] < test_start_ts)].reset_index(drop=True)
    test_df = ordered[ordered["event_ts"] >= test_start_ts].reset_index(drop=True)
    return train_df, val_df, test_df


def _select_best_f1_threshold(y_val: np.ndarray, val_scores: np.ndarray) -> float:
    best_thresh, best_f1 = 0.5, -1.0
    for cand in np.linspace(0.2, 0.85, 14):
        metrics = compute_fraud_metrics(y_val, val_scores, threshold=float(cand), review_capacity=50)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_thresh = float(cand)
    return round(best_thresh, 4)


def run_training(raw_dir: Path, outputs_dir: Path, config: FraudConfig | None = None) -> dict[str, Any]:
    """Train baseline and alternative ML models using strict time-based splits."""
    cfg = config or FraudConfig()
    outputs_dir.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    customers, transactions, device_logins, promotions = load_raw_tables(raw_dir)
    features_df = build_point_in_time_features(customers, transactions, device_logins, promotions)
    features_df.to_csv(DATA_PROCESSED_DIR / "features.csv", index=False)

    train_df, val_df, test_df = time_based_split(features_df)
    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["is_confirmed_fraud"].to_numpy(dtype=int)
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df["is_confirmed_fraud"].to_numpy(dtype=int)
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df["is_confirmed_fraud"].to_numpy(dtype=int)

    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=cfg.random_seed)),
        ]
    )
    logreg.fit(X_train, y_train)

    hgb = HistGradientBoostingClassifier(
        max_depth=5,
        learning_rate=0.08,
        max_iter=150,
        class_weight="balanced",
        random_state=cfg.random_seed,
    )
    hgb.fit(X_train, y_train)

    val_rule = rule_baseline_scores(val_df)
    val_logreg = logreg.predict_proba(X_val)[:, 1]
    val_hgb = hgb.predict_proba(X_val)[:, 1]

    test_rule = rule_baseline_scores(test_df)
    test_logreg = logreg.predict_proba(X_test)[:, 1]
    test_hgb = hgb.predict_proba(X_test)[:, 1]

    rule_thresh = _select_best_f1_threshold(y_val, val_rule)
    logreg_thresh = _select_best_f1_threshold(y_val, val_logreg)
    hgb_thresh = _select_best_f1_threshold(y_val, val_hgb)

    comparison = {
        "model_version": cfg.model_version,
        "split_summary": {
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_start": str(train_df["event_ts"].min()),
            "train_end": str(train_df["event_ts"].max()),
            "val_start": str(val_df["event_ts"].min()),
            "val_end": str(val_df["event_ts"].max()),
            "test_start": str(test_df["event_ts"].min()),
            "test_end": str(test_df["event_ts"].max()),
        },
        "test_metrics": {
            "rule_baseline": compute_fraud_metrics(y_test, test_rule, threshold=rule_thresh, review_capacity=cfg.review_capacity),
            "logistic_regression": compute_fraud_metrics(y_test, test_logreg, threshold=logreg_thresh, review_capacity=cfg.review_capacity),
            "hist_gradient_boosting": compute_fraud_metrics(y_test, test_hgb, threshold=hgb_thresh, review_capacity=cfg.review_capacity),
        },
    }

    best_name = max(
        ("logistic_regression", "hist_gradient_boosting"),
        key=lambda m: comparison["test_metrics"][m]["pr_auc"],
    )
    best_model = hgb if best_name == "hist_gradient_boosting" else logreg
    best_threshold = hgb_thresh if best_name == "hist_gradient_boosting" else logreg_thresh
    comparison["selected_model"] = best_name

    (outputs_dir / "metrics_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    (outputs_dir / "feature_definitions.json").write_text(json.dumps(FEATURE_DEFINITIONS, indent=2), encoding="utf-8")
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "model_version": cfg.model_version,
            "threshold": best_threshold,
            "feature_columns": FEATURE_COLUMNS,
            "test_start_ts": str(test_df["event_ts"].min()),
        },
        outputs_dir / "model_artifact.joblib",
    )
    return comparison


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train baseline and alternative fraud models.")
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run_training(raw_dir=args.raw_dir, outputs_dir=args.outputs_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
