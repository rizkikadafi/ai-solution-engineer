# Case 1 — Machine Learning: Fraud Risk Prediction

## Business Problem & Assumptions
- **Scenario**: Identify potentially suspicious transactions across relational customer, transaction, login/device, and promotion tables for prioritized human analyst review.
- **Key Assumptions**:
  - Blocked accounts (`account_status == "blocked"`) include non-fraud KYC/velocity holds and are excluded from model features so blocked status is never conflated with confirmed fraud.
  - Analyst review capacity is bounded (`top_k = 50` transactions per batch window, ~5% of the holdout window).
  - Model scores rank risk for analyst triage; **no flagged customer is automatically labeled as confirmed fraud**.

## Architecture & Data Flow
See [case1_fraud_arch.mmd](../docs/architecture/case1_fraud_arch.mmd).

```mermaid
flowchart TD
    subgraph LocalTrusted["Trusted Local Environment"]
        Raw["Synthetic Tables\n(customers, transactions, device_logins, promotions)"] --> Clean["Cleaning & Deduplication\n(privacy.py / features.py)"]
        Clean --> Features["Point-in-Time Features\n(No Future Leakage)"]
        Features --> Split["Time-Based Split\nTrain / Test"]
        Split --> Models["Baseline Rules vs ML Model\n(train.py)"]
        Models --> BatchCLI["Batch Prediction CLI\n(predict.py)"]
        BatchCLI --> Queue["Analyst Review Queue\n(Risk Score, Rank, Reason Codes)"]
        Queue --> Human["Human Fraud Analyst\n(Final Decision)"]
    end
    subgraph Controls["Privacy & Security Controls"]
        Mask["PII Masking / Pseudonymization\n+ Redacted Logs"]
    end
    Clean -.-> Mask
    BatchCLI -.-> Mask
```

## Dataset & Data-Quality Issues
See [data/data_dictionary.md](data/data_dictionary.md) and [data/raw/data_quality_report.json](data/raw/data_quality_report.json).
- **4 Related Tables**: `customers.csv` (500 rows), `transactions.csv` (4,080 raw rows -> 3,920 clean rows after dropping 60 missing `customer_id`, 20 negative `amount`, and 80 duplicate `transaction_id` rows), `device_logins.csv` (3,368 raw rows -> 3,302 clean rows), and `promotions.csv` (4 rows).
- **Casing/Whitespace Normalization**: 80 raw rows with uppercase/padded `customer_id` canonicalized cleanly.

### Synthetic Transaction & Fraud-Pattern Generation
See [src/data_gen.py](src/data_gen.py) (`seed=42`, 60 days from `2026-09-01`):
- **Base setup**: `500` customers (`cust_0000`–`cust_0499`) each get one home device (`dev_XXXX`), a base amount (`$25–$180`), and a `signup_ts`. `4,000` transaction timestamps are spread over 60 days. `25` customers (`5%`) are chosen as repeat-risk customers (`16%` fraud chance per event), plus a small `1.1%` background fraud chance for any customer. Two promos (`WELCOME10`, `PAYDAY20`) are marked as high-risk campaigns.
- **Obvious fraud (~65% of fraud events)**: `1–2` failed logins from an unknown device (`dev_unknown_XXXX`) and synthetic IP (`198.51.100.x`), a successful login `90s` later, then a burst of `1–3` transactions `3–15` minutes apart. Amounts are `2.2–5.5x` the customer's base amount and always use a high-risk promo.
- **Stealth fraud (~35% of fraud events)**: uses the customer's home device with no failed-login burst; a single transaction of `1.5–3.0x` the base amount, with no promo or a high-risk promo. These are intentionally harder to separate from normal behavior.
- **Legitimate traffic & lookalikes**: normal transactions use the home device with varied spend and `web` / `mobile` / `pos` channels. About `6%` are deliberate lookalikes (device upgrade `dev_upgrade_XXX`, occasional failed password + high-value promo purchase), so simple rules create false positives and the model must learn patterns. Blocked accounts (`24` customers) are KYC/velocity holds, not fraud labels.
- **Labels**: each transaction carries `is_confirmed_fraud` (`1` for generated fraud events, `0` otherwise); ~`3.5%` of clean rows are confirmed fraud.

## Feature Engineering & Leakage Prevention
Implemented in [src/features.py](src/features.py) and documented in [outputs/feature_definitions.json](outputs/feature_definitions.json):
- **Duplicate-Event Prevention**: Deterministic timestamp-ordered deduplication on `transaction_id` and `login_id` prior to aggregation.
- **Point-in-Time Safety**: All behavioral features (`tx_count_1h`, `tx_count_24h`, `tx_sum_24h`, `amount_vs_hist_ratio`, `promo_reuse_count_7d`, `login_count_24h`, `failed_login_count_24h`, `most_recent_login_is_new_device`, `distinct_devices_7d`) use binary search (`bisect_left`) strictly over events with `timestamp < event_ts`.

## Evaluation Results (Time-Based Holdout Test Set)
- **Split Strategy**: Chronological split by `event_ts` (no random shuffle):
  - Train: `2,352` rows (`2026-09-01` to `2026-10-06`)
  - Validation: `588` rows (`2026-10-06` to `2026-10-15`, used for F1 threshold tuning)
  - Holdout Test: `980` rows (`2026-10-15` to `2026-10-30`, `27` confirmed frauds, **2.76% base rate**)
- **Why Accuracy Alone Is Misleading**: A trivial classifier predicting all transactions as non-fraud achieves **97.24% accuracy** (`953 / 980`) while catching **0% of fraud**. PR-AUC, Recall, Precision, F1, and `Precision@50` measure actual fraud-triage value under class imbalance.
- **False Positives & Error Trade-Offs**: Legitimate lookalikes (e.g., customers upgrading devices, mistyping a password before a large promo purchase) trigger false positives in rules/linear models (`17` FP in Logistic Regression vs. `2` FP in HistGradientBoosting).

| Model | Threshold | Precision | Recall | F1 | PR-AUC | Precision@50 | Recall@50 | Confusion Matrix (TN/FP/FN/TP) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Rule Baseline | 0.60 | 0.7895 | 0.5556 | 0.6522 | 0.5632 | 0.3600 | 0.6667 | 949 / 4 / 12 / 15 |
| Logistic Regression | 0.70 | 0.5952 | 0.9259 | 0.7246 | 0.8596 | 0.5000 | 0.9259 | 936 / 17 / 2 / 25 |
| **HistGradientBoosting** *(selected)* | 0.60 | **0.9231** | **0.8889** | **0.9057** | **0.9212** | **0.5000** | **0.9259** | **951 / 2 / 3 / 24** |

## Human Analyst Review Workflow & Sample Predictions
- Batch CLI ([src/predict.py](src/predict.py)) scores holdout transactions and writes [outputs/predictions.json](outputs/predictions.json) and [outputs/analyst_review_queue.json](outputs/analyst_review_queue.json).
- Top-ranked sample prediction (`tx_003798`): `customer_ref="cust_f03a80df556e251b"`, `risk_score=0.999919`, `risk_rank=1`, `reason_codes=["HIGH_TX_VELOCITY_1H", "RECENT_FAILED_LOGINS_24H", "HIGH_RISK_PROMO_CAMPAIGN", "REPEATED_PROMO_USAGE_7D"]`, `model_version="fraud-v0.1.0"`, `review_status="PENDING_ANALYST_REVIEW"`.
- Analysts confirm or clear each `PENDING` queue item via login/device/promo verification rather than automated account conviction.

## Privacy by Design

| Control Area | Implementation & Documentation |
| --- | --- |
| **Data map** | Raw tables hold synthetic `email` (`customers.csv`) and `ip_address` (`device_logins.csv`); processed features and outputs retain only pseudonymized `customer_ref`. |
| **Data minimization** | `drop_pii_columns()` strips `email` and `ip_address` before feature engineering; `account_status` is excluded. |
| **Access control** | Analyst queue exposes pseudonymized `customer_ref` and behavioral `reason_codes` rather than raw contact details. |
| **Secure implementation** | `validate_required_columns()` enforces schema checks; `sanitize_log_message()` redacts emails/IPv4s before logging. |
| **LLM privacy** | Not applicable (100% local scikit-learn tabular ML; zero external data transfer). |
| **Security verification** | Verified in `tests/test_privacy_security.py` (PII column drop, pseudonymization, log redaction, negative schema validation test). |

## Setup, Run & Test Commands

```bash
uv run python -m case1_fraud.src.data_gen
uv run python -m case1_fraud.src.train
uv run python -m case1_fraud.src.predict
uv run pytest case1_fraud/tests -v
```

## Limitations & Cost Assumptions
- **Limitations**: Synthetic distribution is stationary over 60 days; real production fraud adapts over time (*concept drift*) and requires delayed chargeback/analyst feedback loops and periodic recalibration.
- **Operating Cost Estimate**: Negligible compute cost — batch feature engineering, training, and scoring 4,000 rows run on a single local CPU core in under 10 seconds (< $0.01/day on commodity cloud VM if scheduled daily).
- **Next Improvements**: Add out-of-time calibration monitoring, SHAP/per-prediction feature attribution, and analyst feedback ingestion to retrain on confirmed outcomes.
