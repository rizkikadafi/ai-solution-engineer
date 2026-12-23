# V-TEKI AI Solution Engineer — Technical Assessment

Complete, reproducible implementation of all three mandatory practical cases, Privacy-by-Design controls, architecture diagrams, Critical Thinking scenarios, and consolidated submission report.

## Candidate & Submission Artifacts

- **Candidate**: `rizkikadafi` (`rizkikadafi11@gmail.com`)
- **Final PDF Report**: [docs/V-TEKI_AI_Solution_Engineer_Assessment_Report.pdf](docs/V-TEKI_AI_Solution_Engineer_Assessment_Report.pdf) (compiled from [docs/submission_report.md](docs/submission_report.md))

## Project Structure

- `case1_fraud/` — **Case 1: Machine Learning — Fraud Risk Prediction** ([case1_fraud/README.md](case1_fraud/README.md))
- `case2_doc_intel/` — **Case 2: Generative AI — Document Intelligence** ([case2_doc_intel/README.md](case2_doc_intel/README.md))
- `case3_rag_chatbot/` — **Case 3: Generative AI — Enterprise Knowledge Chatbot** ([case3_rag_chatbot/README.md](case3_rag_chatbot/README.md))
- `docs/` — Architecture diagrams (`.mmd`, `.dot`, `.png`), Critical Thinking answers, Submission Checklist, and Final PDF Report

## Prerequisites & Setup

- Python `3.13+` and [`uv`](https://docs.astral.sh/uv/)
- [`Ollama`](https://ollama.com/) running locally (`http://localhost:11434`) for Cases 2 & 3

```bash
cp .env.example .env
uv sync
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

---

## Reproducible Setup, Run & Test Commands

### Case 1 — Fraud Risk Prediction
```bash
uv run python -m case1_fraud.src.data_gen
uv run python -m case1_fraud.src.train
uv run python -m case1_fraud.src.predict
uv run pytest case1_fraud/tests -v
```

### Case 2 — Document Intelligence
```bash
uv run python -m case2_doc_intel.src.sample_gen
uv run python -m case2_doc_intel.src.pipeline --input case2_doc_intel/data/samples/inv_001_clean.pdf
uv run python -m case2_doc_intel.src.evaluate
uv run pytest case2_doc_intel/tests -v
```

### Case 3 — Enterprise Knowledge Chatbot
```bash
uv run python -m case3_rag_chatbot.src.cli --role employee --query "How many annual leave days are full-time employees entitled to?"
uv run python -m case3_rag_chatbot.src.evaluate
uv run pytest case3_rag_chatbot/tests -v
```

### Run Entire Automated Test Suite (25 Tests)
```bash
uv run pytest -v
```

---

## Observed Results Summary Across All Cases

| Case | Prototype & Baseline Comparison | Key Verified Results | Privacy & Security Tests | Architecture Diagram |
| --- | --- | --- | --- | --- |
| **Case 1: Fraud ML** | Rule Baseline vs. Logistic Regression vs. **HistGradientBoosting** (4 synthetic tables, time-based split) | **PR-AUC `0.9212`**, F1 `0.9057`, Precision `0.9231`, Recall `0.8889`, `Recall@50 0.9259` (`25/27` caught) | PII drop, pseudonymization, log sanitization, schema & leakage tests (`9` tests) | [case1_fraud_arch.mmd](docs/architecture/case1_fraud_arch.mmd) |
| **Case 2: Doc Intelligence** | Regex Baseline vs. **Local Ollama (`llama3.1:8b`)** (+ optional guarded `cloud_ollama`) | **Exact/Normalized Acc `0.9792`** (vs `0.7917` regex), `0%` missing-field rate, `25%` manual review | Path/size/extension validation, PII redaction, cloud policy gate (`10` tests) | [case2_doc_intel_arch.mmd](docs/architecture/case2_doc_intel_arch.mmd) |
| **Case 3: Enterprise RAG** | Local **Ollama `nomic-embed-text` + `llama3.1:8b`** over 5 approved SOPs | **Recall@K `1.0`**, **Citation Acc `1.0`**, **Refusal Quality `1.0` (`7/7`)**, Manual Faithfulness `100%` | Pre-retrieval fail-closed RBAC, query & document prompt-injection defense (`6` tests) | [case3_rag_chatbot_arch.mmd](docs/architecture/case3_rag_chatbot_arch.mmd) |

---

## Cost Assumptions, Limitations & AI-Tool Disclosure

- **Estimated Operating Costs**:
  - **Case 1**: `< $0.01/day` batch compute (`< 10s` on a single CPU core for 4,000 rows).
  - **Case 2**: `$0.00/doc` API fee locally (`~331` tokens/doc on `llama3.1:8b`); ~$0.0004/doc on a ~$0.50/hr GPU node (~1,200 docs/hr). Optional `cloud_ollama` (`gpt-oss:20b`) was tested and returned `HTTP 402` due to no free tier on Ollama Cloud.
  - **Case 3**: `$0.00/request` API fee locally (`120.3` tokens/request avg); ~$0.0002/request on a ~$0.50/hr GPU node.
- **Known Limitations**:
  - Case 1 synthetic distribution is stationary over 60 days; production requires drift monitoring and delayed chargeback feedback loops.
  - Case 2 CPU-only `llama3.1:8b` inference averages `97.7s/doc` and focuses on text-layer PDF/TXT documents (image scans route to `manual_review` until `llama3.2-vision` or OCR is enabled); one digit hallucination (`3333000` vs `3330000`) motivates cross-field arithmetic checks.
  - Case 3 strict similarity cutoff (`0.72`) missed secondary sub-clauses on two multi-part queries (`q_003`, `q_005`), motivating hybrid BM25 + dense retrieval or parent-document expansion.
- **AI Coding Tools Disclosure**:
  - AI coding assistance (Google Antigravity / Gemini) was used to accelerate scaffolding, boilerplate generation, test authoring, and documentation formatting.
  - **Independent Verification**: All generated code, datasets, privacy controls, and evaluation scripts were reviewed by the candidate, executed end-to-end against real local Python/scikit-learn and local Ollama (`llama3.1:8b`, `nomic-embed-text`) runtimes, and verified with `25/25` passing `pytest` tests and manual output inspection. No fabricated metrics or unverified outputs were included.
