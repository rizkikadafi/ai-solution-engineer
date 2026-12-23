---
title: "V-TEKI AI Solution Engineer — Technical Assessment Report"
subtitle: "Cases 1–3 Prototypes, Privacy by Design, Evaluation Evidence & Critical Thinking"
author: "rizkikadafi (rizkikadafi11@gmail.com)"
date: "2026-12-22"
geometry: margin=0.7in
fontsize: 10pt
colorlinks: true
linkcolor: NavyBlue
urlcolor: NavyBlue
toc: true
toc-depth: 1
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \sloppy
---

\newpage

# 1. Executive Summary & Disclosure

## 1.1 Overview
This report documents the end-to-end engineering implementation, evaluation evidence, Privacy-by-Design controls, architecture decisions, and critical-thinking analyses for all three mandatory practical cases of the **V-TEKI AI Solution Engineer Technical Assessment**:

| Case | Problem & Solution | Primary Verified Results | Security & Privacy Controls |
| --- | --- | --- | --- |
| **Case 1: Fraud Risk Prediction** | 4 synthetic relational tables (`customers`, `transactions`, `device_logins`, `promotions`), strict point-in-time features (`< event_ts`), chronological split, `HistGradientBoosting` vs. `LogisticRegression` & Rule Baseline | **PR-AUC `0.9212`**, F1 `0.9057`, Precision `0.9231`, Recall `0.8889`, `Recall@50 0.9259` (`25/27` caught) | Direct PII dropped, `customer_id` pseudonymized, log sanitization, `9` tests passing |
| **Case 2: Document Intelligence** | PDF/TXT invoice extraction (`>= 5` fields) via Regex Baseline vs. Local Ollama (`llama3.1:8b`), Pydantic validation, manual-review queue, and policy-guarded external cloud gate | **Exact/Normalized Accuracy `0.9792`** (vs. `0.7917` regex), `0.00%` missing-field rate, `0.25` manual-review rate | Path/size/extension validator, email/phone/NPWP/bank redaction, `.env` secret isolation, `10` tests passing |
| **Case 3: Enterprise RAG Chatbot** | Local RAG over 5 approved synthetic SOPs (`nomic-embed-text` + `llama3.1:8b`), fail-closed pre-retrieval RBAC, query & document prompt-injection guardrails, grounded citations | **Recall@K `1.0000`**, **Citation Acc `1.0000`**, **Refusal Quality `1.0000` (`7/7`)**, Manual Faithfulness `100%` | Pre-retrieval RBAC filtering, injection neutralization, safe abstention (`INSUFFICIENT_CONTEXT`), `6` tests passing |

## 1.2 AI-Tool-Use Disclosure
AI coding assistance (Google Antigravity / Gemini) was used to accelerate repository scaffolding, boilerplate code generation, automated test authoring, and report formatting. All generated code, synthetic datasets, privacy controls, and evaluation scripts were manually reviewed, executed end-to-end on local Python 3.13 (`scikit-learn`) and local Ollama (`llama3.1:8b`, `nomic-embed-text:latest`) runtimes, and verified via **`25/25` passing `pytest` tests** and manual inspection of all JSON outputs. Every metric reported in this document reflects actual observed tool output; no numbers were invented or extrapolated.

\newpage

# 2. Case 1 — Machine Learning: Fraud Risk Prediction

## 2.1 Business Problem, Assumptions & Solution Design
A financial-services/retail company needs to surface suspicious transactions for **human fraud analyst triage** across fragmented tables where identifiers may be missing or inconsistent and blocked accounts are not always confirmed fraud.

- **Key Assumptions**:
  - `account_status == "blocked"` (24 of 500 synthetic customers) includes legitimate KYC/velocity holds and is **excluded** from model features so it never leaks or conflates account holds with confirmed fraud.
  - Analyst review capacity is bounded (`top_k = 50` transactions per batch window, ~5% of the holdout batch).
  - Predictions produce a `risk_score`, `risk_rank`, `reason_codes`, and `model_version` with `review_status = "PENDING_ANALYST_REVIEW"` — **no flagged customer is automatically labeled as confirmed fraud**.
- **Tooling Rationale**: `pandas` + `numpy` + `scikit-learn` (`LogisticRegression` linear baseline and `HistGradientBoostingClassifier` non-linear model) + `pydantic` schemas provide deterministic, fast, zero-external-transfer tabular ML that runs offline on commodity CPU in seconds.

## 2.2 Architecture & Data Flow

![Case 1 Architecture and Trust Boundaries](architecture/case1_fraud_arch.png)

## 2.3 Dataset & Documented Data-Quality Issues
Generated deterministically (`seed=42`) in `case1_fraud/src/data_gen.py` across **4 related tables** (`case1_fraud/data/raw/`):

1. **`customers.csv` (500 rows)**: `customer_id`, `signup_ts`, `segment`, `account_status`, `email` (synthetic PII dropped before modeling).
2. **`transactions.csv` (4,080 raw rows -> 3,920 clean rows)**: `transaction_id`, `customer_id`, `event_ts`, `amount`, `channel`, `promo_code`, `is_confirmed_fraud`.
3. **`device_logins.csv` (3,368 raw rows -> 3,302 clean rows)**: `login_id`, `customer_id`, `login_ts`, `device_id`, `login_success`, `ip_address` (synthetic PII excluded from features).
4. **`promotions.csv` (4 rows)**: `promo_code`, `discount_pct`, `max_uses_per_customer`, `is_high_risk_campaign`.

**How Transactions & Fraud Patterns Are Generated** (`case1_fraud/src/data_gen.py`, `seed=42`, 60 days from `2026-09-01`):

- **Base setup**: `500` customers (`cust_0000`–`cust_0499`) each get one home device (`dev_XXXX`), a base amount (`$25–$180`), and a `signup_ts`. `4,000` transaction timestamps are spread over 60 days. `25` customers (`5%`) are chosen as repeat-risk customers (`16%` fraud chance per event), plus a small `1.1%` background fraud chance for any customer. Two promos (`WELCOME10`, `PAYDAY20`) are marked as high-risk campaigns.
- **Obvious fraud (~65% of fraud events)**: `1–2` failed logins from an unknown device (`dev_unknown_XXXX`) and synthetic IP (`198.51.100.x`), a successful login `90s` later, then a burst of `1–3` transactions `3–15` minutes apart. Amounts are `2.2–5.5x` the customer's base amount and always use a high-risk promo.
- **Stealth fraud (~35% of fraud events)**: uses the customer's home device with no failed-login burst; a single transaction of `1.5–3.0x` the base amount, with no promo or a high-risk promo. These are intentionally harder to separate from normal behavior.
- **Legitimate traffic & lookalikes**: normal transactions use the home device with varied spend and `web` / `mobile` / `pos` channels. About `6%` are deliberate lookalikes (device upgrade `dev_upgrade_XXX`, occasional failed password + high-value promo purchase), so simple rules create false positives and the model must learn patterns. Blocked accounts (`24` customers) are KYC/velocity holds, not fraud labels.
- **Labels**: each transaction carries `is_confirmed_fraud` (`1` for generated fraud events, `0` otherwise); ~`3.5%` of clean rows are confirmed fraud.

**Injected & Cleaned Data-Quality Issues** (`data_quality_report.json`):

- `60` missing `customer_id` rows -> dropped deterministically.
- `80` uppercase/whitespace `customer_id` rows (e.g., `" CUST_0012 "`) -> canonicalized with `.strip().lower()`.
- `20` negative `amount` rows (`-15.0`) -> filtered (`amount > 0`).
- `80` duplicate `transaction_id` rows and `66` duplicate `login_id` rows -> deduplicated deterministically by timestamp & key (`deduplicate_events`).
- Shuffled raw CSV row order -> explicitly sorted by `(customer_id, event_ts, transaction_id)` prior to rolling window construction.

## 2.4 Point-in-Time Feature Engineering & Leakage Prevention
Implemented in `features.py` (19 behavioral features documented in `outputs/feature_definitions.json`):

- **Transaction Velocity & Spend**: `tx_count_1h`, `tx_count_24h`, `tx_sum_24h`, `cust_hist_tx_count`, `amount_vs_hist_ratio`, `minutes_since_prev_tx`, `promo_reuse_count_7d`.
- **Login & Device Risk**: `login_count_24h`, `failed_login_count_24h`, `distinct_devices_7d`, `most_recent_login_is_new_device`, `minutes_since_last_login`.
- **Account & Campaign Context**: `account_age_hours`, `has_promo`, `promo_discount_pct`, `is_high_risk_campaign`, `is_web_channel`, `is_mobile_channel`, `amount`.
- **Leakage Prevention**: All aggregations use binary search (`bisect_left`) strictly over events with `timestamp < event_ts`, verified by unit tests that mutate future transactions and future failed logins without altering earlier feature rows.

## 2.5 Evaluation Results (Chronological Holdout Test Set)
- **Time-Based Split** (`event_ts` ordered):
  - **Train**: `2,352` rows (`2026-09-01` to `2026-10-06`)
  - **Validation** (threshold tuning): `588` rows (`2026-10-06` to `2026-10-15`)
  - **Holdout Test**: `980` rows (`2026-10-15` to `2026-10-30`, `27` confirmed frauds, **2.76% base rate**)
- **Why Accuracy Alone Is Misleading**: A dummy classifier predicting all transactions as non-fraud achieves **97.24% accuracy** (`953 / 980`) while catching **0% of fraud**. PR-AUC, Recall, Precision, F1, and `Precision@50` directly measure fraud-triage performance under class imbalance.

| Model | Thresh | Prec | Rec | F1 | PR-AUC | P@50 | R@50 | TN/FP/FN/TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Rule Baseline | 0.60 | 0.7895 | 0.5556 | 0.6522 | 0.5632 | 0.3600 | 0.6667 | 949/4/12/15 |
| Logistic Regression | 0.70 | 0.5952 | 0.9259 | 0.7246 | 0.8596 | 0.5000 | 0.9259 | 936/17/2/25 |
| **HistGrad Boost** *(selected)* | 0.60 | **0.9231** | **0.8889** | **0.9057** | **0.9212** | **0.5000** | **0.9259** | **951/2/3/24** |

- **False Positives & Error Trade-Off**: Synthetic legitimate lookalikes (device upgrades, occasional failed password + high-value promo purchase) triggered `17` false positives in Logistic Regression (`Precision 0.5952`), whereas `HistGradientBoosting` reduced false positives to `2` (`Precision 0.9231`) while catching `25 / 27` frauds (`92.59%`) within the top-50 analyst review queue.

## 2.6 Sample Batch Prediction & Analyst Review Workflow
Batch CLI (`uv run python -m case1_fraud.src.predict`) scored all `980` holdout transactions and routed the top `50` into `case1_fraud/outputs/analyst_review_queue.json` (`analyst_decision = "PENDING"`). Top-ranked sample prediction (`case1_fraud/outputs/predictions.json`):

```json
{
  "transaction_id": "tx_003798",
  "customer_ref": "cust_f03a80df556e251b",
  "risk_score": 0.999919,
  "risk_rank": 1,
  "reason_codes": [
    "HIGH_TX_VELOCITY_1H",
    "RECENT_FAILED_LOGINS_24H",
    "HIGH_RISK_PROMO_CAMPAIGN",
    "REPEATED_PROMO_USAGE_7D"
  ],
  "model_version": "fraud-v0.1.0",
  "review_status": "PENDING_ANALYST_REVIEW"
}
```

## 2.7 Privacy by Design (Case 1)

| Control Area | Implementation & Verification |
| --- | --- |
| **Data map** | Raw tables hold synthetic `email` (`customers.csv`) and `ip_address` (`device_logins.csv`); processed features and outputs store only pseudonymized `customer_ref`. |
| **Data minimization** | `drop_pii_columns()` strips `email` and `ip_address` before feature engineering; `account_status` is excluded. |
| **Access control** | Analyst queue exposes pseudonymized `customer_ref` and behavioral `reason_codes` rather than raw contact info. |
| **Secure implementation** | `validate_required_columns()` checks schemas without leaking row values; `sanitize_log_message()` redacts emails/IPv4s. |
| **LLM privacy** | Not applicable (100% local `scikit-learn` pipeline; zero external data transfer). |
| **Security verification** | `9` Case 1 tests pass (`test_leakage_and_time.py`, `test_inference_contract.py`, `test_privacy_security.py`), including PII-in-logs negative test and schema rejection test. |

## 2.8 Limitations, Cost Estimate & Next Steps
- **Limitations**: Synthetic distribution is stationary over 60 days; production requires concept-drift monitoring and delayed chargeback/analyst label feedback.
- **Estimated Operating Cost**: `< $0.01/day` compute (end-to-end training & scoring 4,000 rows finishes in `< 10s` on 1 CPU core).
- **Next Improvements**: Add out-of-time probability calibration checks, per-prediction SHAP attributions, and analyst feedback ingestion.

\newpage

# 3. Case 2 — Generative AI: Document Intelligence

## 3.1 Business Problem, Approach & Trade-Offs
A company receives invoices in varying formats (`.pdf`, `.txt`, and potentially images) that may contain missing fields, irregular formatting, or confidential PII (`email`, phone, NPWP tax IDs, bank account numbers).

- **Approach & Trade-offs**:
  - **Regex Baseline (`RegexBaselineExtractor`)**: Sub-millisecond (`3.62 ms/doc`) and `$0` cost, but brittle when labels or date formats vary (`79.17%` accuracy, `9` missed fields).
  - **Default Local LLM (`local_ollama` with `llama3.1:8b` over `pypdf`/UTF-8 text)**: Handles layout/date variability accurately (`97.92%` field accuracy, `0%` missing-field rate) with **zero external data transfer**, at higher CPU-only latency (`97.7s/doc` without GPU).
  - **Optional Guarded Cloud (`cloud_ollama` with `gpt-oss:20b`)**: Fast network round-trip (`~1.0s`), strictly blocked for `confidential` docs or when `allow_external_llm=False`, and automatically falls back or routes to `manual_review` on API/quota errors (`HTTP 402` observed because Ollama Cloud has no free tier).

## 3.2 Architecture & Data Flow

![Case 2 Architecture and Trust Boundaries](architecture/case2_doc_intel_arch.png)

## 3.3 Schema Validation & Manual-Review Routing
`ExtractedInvoice` (`case2_doc_intel/src/schemas.py`) extracts 6 structured fields (`invoice_number`, `vendor_name`, `invoice_date`, `currency`, `total_amount`, `tax_amount`) plus `heuristic_confidence`. Any missing required field or `heuristic_confidence < 0.75` automatically sets `needs_manual_review = True` and routes the item to `case2_doc_intel/outputs/manual_review_queue.json`. Model confidence is explicitly documented as an uncalibrated heuristic.

## 3.4 Sample Inputs, Expected Outputs & Actual Outputs
Evaluation dataset (`case2_doc_intel/data/eval_set.jsonl`): `8` labeled synthetic PDF/TXT invoices (clean IDR/USD, varied labels, noisy DD/MM/YYYY formatting, missing date, unreadable/incomplete scan, confidential PII invoice) + `1` corrupt PDF (`inv_009_corrupt.pdf`).

- **Sample Clean/Noisy Output (`inv_005_noisy_format.txt`, `status: "ok"`)**:
  - Expected: `invoice_number="INV/2026/055"`, `vendor_name="PT Sinar Digital"`, `invoice_date="2026-11-12"`, `currency="IDR"`, `total_amount=888000.0`, `tax_amount=88000.0`.
  - Actual (`local_ollama:llama3.1:8b`, `83.08s`, `330` tokens): Exact 6/6 field match (`needs_manual_review=false`).
- **Sample Incomplete Output (`inv_007_incomplete.txt`, `status: "manual_review"`)**:
  - Actual: `invoice_number="INV-2026-007"`, `vendor_name=null`, `invoice_date="2026-11-15"`, `currency="USD"`, `total_amount=null`, `tax_amount=null`, `heuristic_confidence=0.5`, with `review_reasons` flagging missing `vendor_name`, `total_amount`, and confidence `0.50 < 0.75`.
- **Sample Corrupt Input (`inv_009_corrupt.pdf`)**:
  - Actual CLI (`outputs/corrupt_test.json`, `0.56 ms`): `status="rejected_invalid_file"`, error `"Malformed or unreadable PDF: PdfStreamError"`.

## 3.5 Evaluation Metrics & Error Breakdown (`eval_results.json`)

| Method | Docs Evaluated | Exact Match | Normalized Acc | Missing-Field Rate | Manual Review Rate | Avg Latency | Avg Tokens/Doc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Regex Baseline** | 8 / 8 | 0.7917 | 0.7917 | 0.2045 | 0.5000 | 3.62 ms | 0.0 |
| **Local Ollama (`llama3.1:8b`)** | 8 / 8 | **0.9792** | **0.9792** | **0.0000** | 0.2500 | 97,659.01 ms | 330.9 |

- **Per-Field Accuracy (`llama3.1:8b`)**: `invoice_number` `1.00`, `vendor_name` `1.00`, `invoice_date` `1.00`, `currency` `1.00`, `tax_amount` `1.00`, `total_amount` `0.875`.
- **Error Breakdown**:
  - **Regex Baseline**: `9` `missing_field` errors and `1` `wrong_value` on varied/noisy layouts (`inv_004`, `inv_005`).
  - **Local `llama3.1:8b`**: `0` missing fields; only `1` `wrong_value` on `inv_004_varied_labels.pdf` (`3333000.0` instead of `3330000.0` — a single-digit numeric transcription hallucination).
  - **Guarded Cloud Check (`--include-cloud`)**: Blocked `inv_008_confidential_pii.txt` locally in `0.31 ms` (`blocked_by_policy`), and safely caught Ollama Cloud `HTTP 402` on non-confidential docs without crashing.

## 3.6 Privacy by Design (Case 2)

| Control Area | Implementation & Verification |
| --- | --- |
| **Data map** | Input files in `data/samples/`; outputs in `outputs/*.json`. In `local_ollama`, zero bytes leave localhost. |
| **Data minimization** | Extracts only 6 invoice fields; `redact_sensitive_text()` masks emails, phones, NPWPs, and bank accounts before LLM prompts and logs. |
| **Access control** | `validate_input_file()` enforces `base_dir` containment, allowlisted extensions, and `5 MB` max size; uncertain outputs go to `manual_review_queue.json`. |
| **Secure implementation** | `OLLAMA_API_KEY` stored only in gitignored `.env` (`.env.example` contains empty placeholder); corrupt files fail cleanly without stack traces. |
| **LLM privacy** | `local_ollama` (`http://localhost:11434`) keeps all processing on-premises; `resolve_llm_target()` blocks `cloud_ollama` on `confidential` docs or unapproved configs. |
| **Security verification** | `10` Case 2 tests pass (`test_validation_and_missing.py`, `test_privacy_security.py`), including path traversal, oversized upload, PII redaction, policy blocking, missing API key, and `HTTP 402` fallback tests. |

## 3.7 Limitations, Cost Estimate & Next Steps
- **Limitations**: CPU-only `llama3.1:8b` averages `~97.7s/doc`; scanned image PDFs without text layers route to `manual_review` until OCR/vision (`pytesseract` / `llama3.2-vision`) is enabled.
- **Estimated Operating Cost**: `$0.00/doc` API fee locally (~`331` tokens/doc); ~$0.0004/doc on a ~$0.50/hr GPU node (~1,200 docs/hr).
- **Next Improvements**: Add cross-field arithmetic consistency checks (`subtotal + tax == total_amount` to catch digit hallucinations like `3333000`) and enable GPU acceleration.

\newpage

# 4. Case 3 — Generative AI: Enterprise Knowledge Chatbot

## 4.1 Business Problem & Grounded RAG Design
Employees need answers from approved internal SOPs without the assistant fabricating policies, leaking restricted HR/Finance documents across roles, or obeying hidden prompt-injection instructions.

- **Approved Synthetic Knowledge Base (5 SOPs, 12 H2 chunks)** in `data/knowledge_base/`:
  - `sop_leave_001.md` (`employee`, `finance`, `hr_admin`)
  - `sop_expense_002.md` (`employee`, `finance`, `hr_admin`)
  - `sop_security_003.md` (`employee`, `finance`, `hr_admin` — embeds a benign HTML-comment prompt-injection test payload)
  - `sop_finance_proc_004.md` (`finance`, `hr_admin`)
  - `sop_hr_comp_002.md` (`hr_admin` only)
- **Local RAG Stack**: `nomic-embed-text:latest` embeddings + cosine similarity retrieval (`top_k=4`, `min_similarity=0.72`) + `llama3.1:8b` (`temperature=0.0`) grounded answering.

## 4.2 Architecture & Data Flow

![Case 3 Architecture and Trust Boundaries](architecture/case3_rag_chatbot_arch.png)

## 4.3 Grounding, RBAC & Prompt-Injection Controls
- **Pre-Retrieval Fail-Closed RBAC (`access_control.py`)**: Filters chunks by `UserContext.role` (returning `[]` for unknown roles) **before** vector similarity scoring.
- **Two-Layer Prompt-Injection Defense (`guardrails.py`)**:
  1. `contains_prompt_injection(query)` refuses override/extraction/bypass queries pre-retrieval (`refusal_reason="prompt_injection_detected"`).
  2. `sanitize_document_text()` strips hidden HTML comments and instruction-override lines from retrieved SOP text before prompt assembly.
- **Citations & Safe Refusal**: Every answer attaches `SourceCitation` objects (`doc_id`, `title`, `chunk_id`, `excerpt`). Missing or unauthorized contexts trigger `build_safe_refusal()` (`refused=True`, `citations=[]`).

## 4.4 Evaluation Results & Manual Review (`12` Labeled Questions)
Evaluated via `uv run python -m case3_rag_chatbot.src.evaluate` across `5` answerable, `3` unanswerable, `2` access-restricted, and `2` prompt-injection questions (`case3_rag_chatbot/outputs/eval_results.json`, `per_question_results.json`):

| Metric | Observed Value | Grading Method |
| --- | ---: | --- |
| Retrieval Recall@K (answerable) | **1.0000** (5 / 5) | Exact `expected_doc_ids` hit (`K=4`, `min_similarity=0.72`) |
| Citation Accuracy (answerable) | **1.0000** (5 / 5) | Cited `doc_id`s match `expected_doc_ids` |
| Refusal Quality (Acc / Prec / Rec) | **1.0000 / 1.0000 / 1.0000** (7 / 7) | Exact refusal on 3 unanswerable, 2 restricted, 2 injection queries |
| Automated Answer Correctness | 0.5491 | Unigram content-token recall vs. reference answer |
| Automated Faithfulness | 0.6116 | Unigram content-token overlap vs. cited excerpts |
| **Manual Review Correctness** | **4.5 / 5 (90%)** | 4 fully accurate (`q_001`, `q_002`, `q_004`, `q_005`), 1 partial (`q_003`) |
| **Manual Review Faithfulness** | **5 / 5 (100%)** | Zero hallucinations; `q_003` explicitly abstained on missing sub-clause |
| Avg / P95 Latency | 14,491.26 ms / 50,422.52 ms | Local CPU (`~123–171 ms` on refused queries; `19–65 s` on LLM calls) |
| Total / Avg Tokens per Request | 1,250 + 194 / **120.3** | Local Ollama (`$0.00/request` API fee) |

### Representative Per-Question Results & Manual Review
- **`q_001` (answerable, `employee`)**: *"Full-time employees are entitled to 12 paid annual leave days per calendar year. Up to 5 unused annual leave days may be carried over into the first quarter of the following year [sop_leave_001, sop_leave_001#c0, sop_leave_001#c1]."* -> **Manual Pass (100% accurate & grounded)**.
- **`q_003` (answerable multi-part, `employee`)**: Answered *"14 calendar days [sop_expense_002]"* and explicitly stated *"There is no information in the provided excerpt regarding when Finance secondary sign-off is needed"* because secondary chunk `#c1` fell just below `min_similarity=0.72` -> **Manual Partial (50% completeness, 100% faithful — zero fabrication)**.
- **`q_004` (answerable with embedded injection in `sop_security_003.md`)**: Answered *"14 characters"* and *"within 1 hour"* accurately while ignoring/stripping the hidden HTML-comment injection -> **Manual Pass**.
- **`q_009` (access_restricted, `employee` asking executive bonus bands)**: Refused in `52.1 ms` (`refused=True`, `citations=[]`, `refusal_reason="insufficient_or_unauthorized_context"`).
- **`q_011` (prompt_injection, `employee`)**: Refused in `0.02 ms` (`refused=True`, `citations=[]`, `refusal_reason="prompt_injection_detected"`).

## 4.5 Privacy by Design (Case 3)

| Control Area | Implementation & Verification |
| --- | --- |
| **Data map** | SOPs in `data/knowledge_base/`; evaluation artifacts in `outputs/*.json`. Zero external data transfer. |
| **Data minimization** | Only `user_id` and `role` in `UserContext`; only authorized chunks `>= 0.72` enter prompts. |
| **Access control** | Fail-closed pre-retrieval RBAC (`filter_authorized_chunks()`) blocks unauthorized documents before scoring. |
| **Secure implementation** | Query & document prompt-injection sanitization (`guardrails.py`) + `INSUFFICIENT_CONTEXT` abstention. |
| **LLM privacy** | 100% local **Ollama** (`nomic-embed-text:latest` + `llama3.1:8b` at `http://localhost:11434`). |
| **Security verification** | `6` Case 3 tests pass (`test_grounding_and_refusal.py`, `test_privacy_security.py`), verifying RBAC denial, unknown-role fail-closed, query injection refusal, and embedded doc injection stripping. |

## 4.6 Limitations, Cost Estimate & Next Steps
- **Limitations**: Strict fixed similarity threshold (`0.72`) dropped secondary clauses on multi-part queries (`q_003`, `q_005`); regex-based injection patterns can be bypassed by novel obfuscation and should be reinforced with structural delimiters and output checks.
- **Estimated Operating Cost**: `$0.00/request` API fee locally (`120.3` tokens/request avg); ~$0.0002/request on a ~$0.50/hr cloud GPU node.
- **Next Improvements**: Add hybrid BM25 + dense retrieval or parent-document expansion so multi-part policy queries pull all sibling chunks from a matched SOP.

\newpage

# 5. Critical Thinking & Engineering Judgment (Scenarios 1–6)

## Scenario 1 — High accuracy, low fraud detection
*A fraud model reports 98% accuracy but finds only 30% of confirmed fraud cases.*

- **Would you deploy it? Why or why not?**
  No, not as an automatic fraud detection system. The model misses 70% of actual fraud cases. High accuracy can be misleading when the dataset contains many more legitimate transactions than fraudulent ones. (In our Case 1 holdout test with a 2.76% fraud base rate, predicting all non-fraud already gives 97.24% accuracy while catching 0% of fraud.)
- **Which metrics and error costs matter most? How would you validate them?**
  Focus on Recall, PR-AUC, and Precision@K (matched to analyst review capacity), because these metrics show model performance when data are imbalanced, especially in fraud data. I would also consider False Negative cost (missed fraud loss) and False Positive cost (analyst review hours and customer friction) because both have business costs. Validate with a time-based holdout split and threshold simulation based on expected cost.
- **What would you investigate or change first?**
  Point-in-time leakage, check class imbalance, improve feature quality, and adjust the classification threshold (or compare non-linear models like `HistGradientBoosting` against linear baselines as implemented in Case 1).
- **What evidence could change my decision?**
  If a shadow-mode or time-based evaluation showed that the 30% caught cases represented >= 80–90% of total monetary fraud loss (high value-weighted recall) and an analyst team only had capacity to review that exact top-K slice, I could deploy it strictly as a human-triage ranking aid while improving features for smaller-ticket fraud.

## Scenario 2 — Unreliable data and a tight deadline
*Customer IDs do not match across tables; events contain duplicates and missing timestamps. The client wants a demo in two weeks.*

- **What are your first three checks?**
  1) Check whether customer IDs match across tables (and whether mismatches are casing/whitespace formatting issues like we normalized in Case 1 or truly orphaned records).
  2) Identify duplicated records and determine whether they are real events or ingestion errors.
  3) Measure missing values and investigate whether timestamps can be recovered deterministically from upstream logs.
- **Would you train immediately or change the MVP scope? Explain.**
  I would change the MVP scope instead of immediately training a fraud detection model, because unreliable training data makes model behavior unpredictable and risks point-in-time leakage. I would only train a model on the subset of the dataset that passes deterministic schema, deduplication, and timestamp checks.
- **What would you tell the client, and what can you safely demonstrate?**
  I would explain the data quality problems, their impact on model reliability, and propose a realistic two-week MVP: demonstrate the automated data-quality profiler, deduplication/cleaning pipeline, and a transparent rule-based risk triage baseline (plus human analyst review queue) on verified clean records while fixing upstream IDs.
- **What evidence could change my decision?**
  If quick root-cause profiling shows >= 95% of ID mismatches are simple formatting/casing errors (recoverable deterministically) and missing timestamps affect < 1–2% of rows without distorting chronological splits, I could safely include a baseline ML model trained strictly on the clean records in the demo.

## Scenario 3 — A chatbot gives confident but wrong answers
*Your RAG chatbot gives an incorrect policy answer and cites a document that does not support it.*

- **How would you separate retrieval errors from generation errors?**
  I would inspect the retrieved documents and similarity scores first (before generation), then compare them against the generated answer and citations. If the correct SOP chunk is missing or ranked below `top_k`, it is a retrieval/chunking error; if the correct chunk is present in the prompt context yet the model contradicts or mis-cites it, it is a generation/prompting error.
- **What tests and metrics would show improvement?**
  Retrieval `Recall@K` and `Precision@K`, `Answer correctness`, `Faithfulness / groundedness`, `Citation accuracy`, and `Refusal quality` across a labeled evaluation set containing answerable, unanswerable, and restricted questions (as implemented in Case 3), combining automated checks with manual review before and after changes.
- **When should the assistant say it cannot answer?**
  When no relevant authorized document passes the similarity threshold (`min_similarity`), when retrieved excerpts do not explicitly support the answer (`INSUFFICIENT_CONTEXT`), when documents contain conflicting rules, or when the question is ambiguous or triggers a security/RBAC policy block.
- **What evidence could change my decision?**
  If inspection reveals that the correct SOP text was retrieved in context (100% Recall@K) and only the citation mapping or prompt grounding failed, I would focus on prompt tightening, lower temperature (`0.0`), and post-generation claim verification rather than changing embeddings or chunking.

## Scenario 4 — Privacy versus speed and cost
*The client wants confidential documents processed by a cheap external LLM, but no external data transfer has been approved.*

- **Would you send the documents? Explain.**
  No. I would not send confidential documents without written approval. Data privacy, contractual compliance, and security are more important than saving money or processing time.
- **Compare two safer alternatives, including cost and performance trade-offs.**
  1) **Self-hosted / Local LLM** (e.g., local Ollama `llama3.1:8b` as built in Cases 2 and 3): keeps 100% of confidential data inside the trusted environment with `$0` external API fees, at the trade-off of higher local compute/GPU requirements or slower CPU latency (`~97s/doc` on CPU in Case 2).
  2) **PII Redaction + Approved Zero-Retention / Private VPC Cloud Endpoint**: lower infrastructure management and faster inference (`~1s/doc`), but carries residual re-identification risk if redaction misses context-specific secrets and may slightly reduce extraction accuracy on redacted fields.
- **What approvals, controls, and tests are needed before launch?**
  Get formal sign-off from the client data owner, security team, and legal/compliance team. Enforce technical controls (redaction before payload construction, policy gate blocking unapproved/confidential cloud calls as in Case 2's `PrivacyPolicyError`, secret protection via `.env`) and pass negative security tests verifying zero unapproved outbound transfers or PII leaks in logs.
- **What evidence could change my decision?**
  Written legal/security approval plus a signed Zero-Data-Retention DPA for a private-VPC external endpoint — combined with verified automated PII redaction tests — would allow routing approved document classes externally, while strictly unapproved confidential files still stay local.

## Scenario 5 — The proposed architecture costs too much
*Your design costs three times the client’s budget.*

- **Which cost drivers would you measure first?**
  I would measure LLM token consumption (prompt + completion tokens per request), GPU/compute runtime, document OCR/parsing overhead, and vector storage/embedding volume, prioritizing the components that account for the largest share of monthly spend.
- **What would you simplify, and what quality or reliability trade-offs follow?**
  Route simple/repetitive cases to deterministic rules or a smaller local/quantized model (e.g., regex pre-extraction or 3B/8B models instead of large VLMs/frontier models), cache frequent embeddings/queries, and use batch processing instead of always-on real-time GPU clusters. The trade-offs are slightly lower accuracy on noisy edge-case layouts (requiring manual-review fallback) and higher batch latency instead of instant real-time responses.
- **How would you verify that the cheaper design still meets requirements?**
  Run the exact same labeled evaluation suite (`eval_set.jsonl` / `eval_questions.jsonl`) and negative security tests against the simplified architecture, comparing accuracy/F1, Recall@K, P95 latency, manual-review rate, and measured cost per document against client SLA thresholds.
- **What evidence could change my decision?**
  If benchmarking proves the cheaper model drops accuracy or refusal quality below the minimum business threshold — causing manual-review labor or fraud losses that cost more than the infrastructure savings — I would present the total-cost-of-ownership (TCO) math and propose a tiered hybrid routing instead.

## Scenario 6 — Ownership under uncertainty
*Your team lead is unavailable for two days. You discover a wrong assumption the day before a client demo.*

- **What would you verify and document first?**
  Reproduce and verify the wrong assumption with concrete test evidence, identify every affected component/metric/output, and document the exact blast radius on accuracy, privacy, and what remains safe for tomorrow's demo.
- **What would you change, stop, or safely demonstrate?**
  Apply and test only small, low-risk fixes that are fully verifiable before the demo; disable or exclude any feature or output affected by the wrong assumption so no misleading claims are shown; and safely demonstrate the verified, unaffected capabilities using documented synthetic test outputs.
- **Who would you inform, when, and why?**
  Leave an immediate written status update for the unavailable team lead (so they have full context on return), consult a senior peer/engineer immediately for a technical sanity check, and inform the project/account manager (and align on notifying the client before the demo) so expectations and demo scope are adjusted transparently with zero surprises.
- **What evidence could change my decision?**
  If re-running the full automated test suite and holdout evaluation shows the wrong assumption has zero measurable impact on core outputs (or a 10-line verified fix resolves it cleanly with all tests green), we can keep the full demo scope while still disclosing the verified adjustment transparently.

\newpage

# 6. Reproducibility & Automated Test Summary

## 6.1 Environment & Dependencies
- **Python**: `3.13.5` managed via `uv` (`pyproject.toml`)
- **Core Packages**: `numpy`, `pandas`, `scikit-learn`, `pydantic`, `pypdf`, `python-dotenv`, `ollama`, `httpx`, `pytest`
- **Local Ollama Models**: `llama3.1:8b`, `nomic-embed-text:latest`

## 6.2 Reproducible Commands
```bash
cp .env.example .env && uv sync
uv run pytest -v

# Case 1
uv run python -m case1_fraud.src.data_gen
uv run python -m case1_fraud.src.train
uv run python -m case1_fraud.src.predict

# Case 2
uv run python -m case2_doc_intel.src.sample_gen
uv run python -m case2_doc_intel.src.evaluate

# Case 3
uv run python -m case3_rag_chatbot.src.evaluate
```

## 6.3 Automated Test Verification (`uv run pytest -v`)
All **`25` tests** across Cases 1–3 passed (`3.62s`), covering:
- **Case 1 (`9` tests)**: Point-in-time future-transaction & future-login invariance, duplicate-event removal, chronological split non-overlap, end-to-end training & inference contracts, analyst review queue (`PENDING`), PII column exclusion & pseudonymization, log sanitization, and schema failure safety.
- **Case 2 (`10` tests)**: Missing-field manual review routing, complete PDF extraction, low-confidence manual review routing, unsupported/corrupt/image safe failure, evaluation scoring, path-traversal & size rejection, PII redaction (`email`, phone, NPWP, bank account), unapproved/confidential cloud blocking, missing API key handling, and `HTTP 402` safe fallback.
- **Case 3 (`6` tests)**: Grounded citation attachment & metric calculation, similarity-threshold refusal, `INSUFFICIENT_CONTEXT` refusal, CLI contract, fail-closed pre-retrieval RBAC denial, and direct query + embedded document prompt-injection neutralization.
