# Case 2 — Generative AI: Document Intelligence

## Business Problem & Assumptions
- **Scenario**: Extract >= 5 structured business fields (`invoice_number`, `vendor_name`, `invoice_date`, `currency`, `total_amount`, `tax_amount`) from incoming PDF and TXT invoices that may have varied vendor layouts, missing fields, corrupt payloads, or confidential PII.
- **Hybrid Extraction Approach & Trade-offs**:
  - **Deterministic Regex Baseline** (`RegexBaselineExtractor`): sub-millisecond (`3.62 ms/doc`) and zero LLM cost, but brittle when field labels/date formats vary (`79.17%` accuracy, `9` missed fields).
  - **Default Local LLM** (`local_ollama` with `llama3.1:8b` over `pypdf`/UTF-8 text): high accuracy (`97.92%`) with zero external data transfer, at the cost of high CPU-only latency (`~97.7s/doc` without GPU).
  - **Optional Guarded Cloud LLM** (`cloud_ollama` with `gpt-oss:20b` via `https://ollama.com`): fast external inference (`~1.0s` network round-trip) permitted **only** when `CASE2_ALLOW_EXTERNAL_LLM=true`, `sensitivity="standard"`, and text has passed `redact_sensitive_text()`; blocked for `confidential` documents and safely falls back or routes to `manual_review` on HTTP errors (e.g., `HTTP 402` quota/credits).

## Architecture & Data Flow
See [case2_doc_intel_arch.mmd](../docs/architecture/case2_doc_intel_arch.mmd).

```mermaid
flowchart TD
    subgraph InputZone["Untrusted Input Boundary"]
        Upload["Uploaded Document\n(PDF / TXT / Image)"] --> SecCheck["File & Path Validator\n(Extension, Size, Traversal)"]
    end
    subgraph TrustedLocal["Trusted Local Environment"]
        SecCheck -->|Invalid| SafeFail["status: rejected_invalid_file"]
        SecCheck -->|Valid| Loader["Text Loader\n(pypdf / UTF-8)"]
        Loader --> Redact["PII Redactor\n(Email, Phone, NPWP, Bank Acct)"]
        Redact --> Policy{"Privacy Policy Gate\n(llm_mode + sensitivity + allow_external)"}
        Policy -->|"local_ollama"| LocalLLM["Local Ollama\n(llama3.1:8b)\nZero External Transfer"]
        Policy -->|"cloud_ollama AND confidential"| Blocked["PrivacyPolicyError\n(Blocked Before Transfer)"]
        LocalLLM --> Validate["Pydantic ExtractedInvoice\n+ Heuristic Confidence Check"]
        Validate -->|Valid & >= threshold| OutputJSON["status: ok\nStructured JSON"]
        Validate -->|Missing / Low Confidence| ManualReview["status: manual_review\nManual Review Queue"]
    end
    subgraph OptionalExternal["External Ollama Cloud (Redacted Non-Confidential Only)"]
        Policy -->|"cloud_ollama AND standard\nAND allow_external=True"| CloudLLM["Ollama Cloud\n(gpt-oss:20b-cloud)"]
        CloudLLM --> Validate
    end
```

## Extraction Schema & Manual-Review Path
- Implemented in [src/schemas.py](src/schemas.py) (`ExtractedInvoice`, `ExtractionResult`).
- Any missing required field (`invoice_number`, `vendor_name`, `invoice_date`, `currency`, `total_amount`) or `heuristic_confidence < 0.75` automatically sets `needs_manual_review=True` and routes the document to `manual_review` ([outputs/manual_review_queue.json](outputs/manual_review_queue.json)).
- `heuristic_confidence` is explicitly treated as an uncalibrated model heuristic, not a calibrated probability.

## Evaluation Results (8 Labeled Synthetic PDF/TXT Invoices + 1 Corrupt PDF)

Source outputs: [outputs/eval_results.json](outputs/eval_results.json), [outputs/extracted_samples.json](outputs/extracted_samples.json), [outputs/extracted_samples_regex.json](outputs/extracted_samples_regex.json), [outputs/manual_review_queue.json](outputs/manual_review_queue.json).

| Method | Docs Evaluated | Exact Match | Normalized Acc | Missing-Field Rate | Manual Review Rate | Avg Latency | Avg Tokens/Doc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Regex Baseline** | 8 / 8 | 0.7917 | 0.7917 | 0.2045 | 0.5000 | 3.62 ms | 0.0 |
| **Local Ollama (`llama3.1:8b`)** | 8 / 8 | **0.9792** | **0.9792** | **0.0000** | 0.2500 | 97,659.01 ms | 330.9 |

*Note on Optional Cloud Mode*: Guarded `cloud_ollama` (`gpt-oss:20b` via `--include-cloud`) was also verified end-to-end: `inv_008_confidential_pii.txt` was blocked prior to transfer (`status="blocked_by_policy"`, `0.31 ms`), and non-confidential calls authenticated cleanly to `https://ollama.com` (returning `HTTP 402` because Ollama Cloud no longer provides a free tier), degrading safely to `manual_review` / local fallback as tested in `tests/test_validation_and_missing.py`.

### Observed Error Breakdown & Failure Analysis
- **Regex Baseline**: `9` `missing_field` errors and `1` `wrong_value` on varied/noisy layouts (`inv_004_varied_labels.pdf` using `Bill Ref #` / `Issued On: 09 Nov 2026` and `inv_005_noisy_format.txt` using `DD/MM/YYYY`).
- **Local Ollama (`llama3.1:8b`)**: `0` missing-field errors across all 8 documents; `inv_006_missing_date.pdf` and `inv_007_incomplete.txt` were accurately extracted with `null` for absent fields and routed to `manual_review`. Only `1` `wrong_value` occurred on `inv_004_varied_labels.pdf` (`total_amount: 3333000.0` instead of `3330000.0` — a single-digit numeric transcription hallucination).
- **Malformed Input (`inv_009_corrupt.pdf`)**: Tested via CLI ([outputs/corrupt_test.json](outputs/corrupt_test.json)) and rejected safely in `0.56 ms` (`status="rejected_invalid_file"`, `error_message="Malformed or unreadable PDF: PdfStreamError"`).

## Privacy by Design

| Control Area | Implementation & Documentation |
| --- | --- |
| **Data map** | Input PDFs/TXTs in `data/samples/`; outputs stored locally in `outputs/*.json`; only redacted text from `standard` docs may leave localhost when `cloud_ollama` + `allow_external_llm=True` are explicitly enabled. |
| **Data minimization** | Extracts only 6 invoice fields; `redact_sensitive_text()` strips emails, phone numbers, Indonesian NPWP/tax IDs, and bank account numbers before model calls and logs. |
| **Access control** | Raw uploaded files validated against `base_dir`, allowlisted extensions, and `max_file_bytes` (`5 MB`); `manual_review_queue.json` separates uncertain cases for authorized human review. |
| **Secure implementation** | `OLLAMA_API_KEY` stored only in gitignored `.env` (never `.env.example`); path-traversal/corrupt-PDF handling returns structured errors without stack traces or PII in logs. |
| **LLM privacy** | `local_ollama` (`http://localhost:11434`) keeps 100% of data on-premises; `resolve_llm_target()` blocks `cloud_ollama` for `confidential` docs or when `allow_external_llm=False`, with optional local fallback. |
| **Security verification** | Verified by 4 security/privacy tests in `tests/test_privacy_security.py` and 6 validation/failure tests in `tests/test_validation_and_missing.py`. |

## Setup, Run & Test Commands

```bash
uv run python -m case2_doc_intel.src.sample_gen
uv run python -m case2_doc_intel.src.pipeline --input case2_doc_intel/data/samples/inv_001_clean.pdf
uv run python -m case2_doc_intel.src.evaluate
uv run pytest case2_doc_intel/tests -v
```

## Limitations, Cost Assumptions & Next Steps
- **Limitations**: CPU-only `llama3.1:8b` inference averages `~97.7s/doc` (`p95 ~153.6s`), and scanned image PDFs without a text layer require enabling OCR/vision (`pytesseract` or `llama3.2-vision`).
- **Estimated Operating Cost**: `$0.00/doc` API fee in `local_ollama` mode (~`331` tokens/doc on local CPU; on a GPU instance at ~$0.50/hr handling ~1,200 docs/hr, compute cost is ~$0.0004/doc). In `cloud_ollama` mode, ~331 tokens/doc would cost ~$0.00017/doc at $0.50/1M tokens.
- **Next Improvements**: Add cross-field arithmetic validation (`subtotal + tax == total_amount` to catch digit hallucinations like `3333000` vs `3330000`), pull `llama3.2-vision` for image scans, and enable GPU acceleration or funded cloud quota for sub-2s latency.
