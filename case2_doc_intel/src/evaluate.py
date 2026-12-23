"""Evaluation CLI for Case 2 (field accuracy, missing-field rate, error breakdown, latency, cost)."""

import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np

from case2_doc_intel.src.config import EVAL_SET_PATH, OUTPUTS_DIR, SAMPLES_DIR, DocIntelConfig
from case2_doc_intel.src.extractor import BaseDocumentExtractor, OllamaDocumentExtractor, RegexBaselineExtractor
from case2_doc_intel.src.pipeline import process_document
from case2_doc_intel.src.schemas import ExtractionResult

EVAL_FIELDS = ("invoice_number", "vendor_name", "invoice_date", "currency", "total_amount", "tax_amount")


def _normalize_value(field: str, value: Any) -> Any:
    if value is None:
        return None
    if field in {"total_amount", "tax_amount"}:
        return round(float(value), 2)
    text = str(value).strip()
    if field == "invoice_date":
        return text
    if field in {"currency", "invoice_number"}:
        return text.upper()
    return " ".join(text.lower().split())


def score_extraction_records(
    records: list[tuple[dict[str, Any], ExtractionResult]],
    cost_per_1k_tokens_usd: float = 0.0,
) -> dict[str, Any]:
    """Compute field-level exact match, normalized accuracy, missing rate, error breakdown, and cost."""
    total_fields = 0
    exact_matches = 0
    normalized_matches = 0
    expected_present = 0
    missing_when_expected = 0
    manual_reviews = 0
    blocked_count = 0

    per_field = {f: {"matched": 0, "total": 0} for f in EVAL_FIELDS}
    error_breakdown = {
        "missing_field": 0,
        "format_or_normalization": 0,
        "wrong_value": 0,
        "blocked_by_policy": 0,
        "backend_error": 0,
    }
    latencies: list[float] = []
    tokens_total = 0

    for item, result in records:
        if result.latency_ms is not None:
            latencies.append(result.latency_ms)
        tokens_total += int(result.prompt_tokens or 0) + int(result.completion_tokens or 0)

        if result.status == "blocked_by_policy":
            blocked_count += 1
            error_breakdown["blocked_by_policy"] += 1
            continue
        if result.status == "manual_review":
            manual_reviews += 1
            if result.extracted is None:
                error_breakdown["backend_error"] += 1
                continue

        extracted_dict = result.extracted.model_dump(mode="json") if result.extracted else {}
        expected_dict = item["expected"]

        for field in EVAL_FIELDS:
            exp_raw = expected_dict.get(field)
            pred_raw = extracted_dict.get(field)
            total_fields += 1
            per_field[field]["total"] += 1

            if exp_raw is not None:
                expected_present += 1
                if pred_raw is None:
                    missing_when_expected += 1
                    error_breakdown["missing_field"] += 1
                    continue

            exact_ok = str(pred_raw) == str(exp_raw) if (pred_raw is not None and exp_raw is not None) else (pred_raw is None and exp_raw is None)
            norm_ok = _normalize_value(field, pred_raw) == _normalize_value(field, exp_raw)
            if exact_ok:
                exact_matches += 1
            if norm_ok:
                normalized_matches += 1
                per_field[field]["matched"] += 1
            elif exact_ok:
                per_field[field]["matched"] += 1
            elif pred_raw is not None and exp_raw is not None and _normalize_value(field, pred_raw) == _normalize_value(field, exp_raw):
                error_breakdown["format_or_normalization"] += 1
            else:
                if pred_raw is not None and exp_raw is not None and str(pred_raw).strip().lower() == str(exp_raw).strip().lower():
                    error_breakdown["format_or_normalization"] += 1
                else:
                    error_breakdown["wrong_value"] += 1

    evaluated_docs = len(records) - blocked_count
    avg_latency = float(np.mean(latencies)) if latencies else 0.0
    p95_latency = float(np.percentile(latencies, 95)) if latencies else 0.0
    avg_tokens = (tokens_total / evaluated_docs) if evaluated_docs > 0 else 0.0
    est_cost = (avg_tokens / 1000.0) * cost_per_1k_tokens_usd if cost_per_1k_tokens_usd > 0 else 0.0

    return {
        "documents_total": len(records),
        "documents_evaluated": evaluated_docs,
        "documents_blocked_by_policy": blocked_count,
        "field_exact_match": round(exact_matches / total_fields, 4) if total_fields else 0.0,
        "field_normalized_accuracy": round(normalized_matches / total_fields, 4) if total_fields else 0.0,
        "missing_field_rate": round(missing_when_expected / expected_present, 4) if expected_present else 0.0,
        "manual_review_rate": round(manual_reviews / evaluated_docs, 4) if evaluated_docs else 0.0,
        "per_field_accuracy": {
            f: round(stats["matched"] / stats["total"], 4) if stats["total"] else 0.0
            for f, stats in per_field.items()
        },
        "error_breakdown": error_breakdown,
        "avg_latency_ms": round(avg_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "avg_tokens_per_doc": round(avg_tokens, 1),
        "estimated_cost_per_doc_usd": round(est_cost, 6),
    }


def _run_suite(
    eval_items: list[dict[str, Any]],
    samples_dir: Path,
    cfg: DocIntelConfig,
    extractor: BaseDocumentExtractor,
    cost_per_1k_tokens_usd: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    paired: list[tuple[dict[str, Any], ExtractionResult]] = []
    serialized: list[dict[str, Any]] = []
    for item in eval_items:
        doc_path = samples_dir / item["file_name"]
        res = process_document(
            doc_path,
            config=cfg,
            sensitivity=item.get("sensitivity", "standard"),
            extractor=extractor,
            fallback_to_local=False,
        )
        paired.append((item, res))
        serialized.append({"doc_id": item["doc_id"], "expected": item["expected"], "result": res.model_dump(mode="json")})
    metrics = score_extraction_records(paired, cost_per_1k_tokens_usd=cost_per_1k_tokens_usd)
    return metrics, serialized


def evaluate_extractions(
    eval_set_path: Path,
    outputs_dir: Path,
    samples_dir: Path = SAMPLES_DIR,
    include_cloud: bool = False,
) -> dict[str, Any]:
    """Run Regex baseline, Local Ollama, and optional guarded Cloud Ollama evaluation."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    eval_items = [json.loads(line) for line in eval_set_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    local_cfg = DocIntelConfig(llm_mode="local_ollama", allow_external_llm=False)
    regex_metrics, regex_outputs = _run_suite(eval_items, samples_dir, local_cfg, RegexBaselineExtractor(), 0.0)
    local_metrics, local_outputs = _run_suite(eval_items, samples_dir, local_cfg, OllamaDocumentExtractor(local_cfg), 0.0)

    results: dict[str, Any] = {
        "regex_baseline": regex_metrics,
        "local_ollama": local_metrics,
    }
    if include_cloud:
        cloud_cfg = DocIntelConfig(llm_mode="cloud_ollama", allow_external_llm=True)
        cloud_metrics, cloud_outputs = _run_suite(
            eval_items,
            samples_dir,
            cloud_cfg,
            OllamaDocumentExtractor(cloud_cfg),
            cost_per_1k_tokens_usd=0.0005,
        )
        results["cloud_ollama_guarded"] = cloud_metrics
        (outputs_dir / "extracted_samples_cloud.json").write_text(json.dumps(cloud_outputs, indent=2), encoding="utf-8")

    review_queue = [entry for entry in local_outputs if entry["result"]["status"] == "manual_review"]
    (outputs_dir / "eval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (outputs_dir / "extracted_samples.json").write_text(json.dumps(local_outputs, indent=2), encoding="utf-8")
    (outputs_dir / "extracted_samples_regex.json").write_text(json.dumps(regex_outputs, indent=2), encoding="utf-8")
    (outputs_dir / "manual_review_queue.json").write_text(json.dumps(review_queue, indent=2), encoding="utf-8")
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Document Intelligence extraction.")
    parser.add_argument("--eval-set", type=Path, default=EVAL_SET_PATH)
    parser.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--include-cloud", action="store_true", help="Also benchmark guarded cloud_ollama on standard docs.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = evaluate_extractions(
        eval_set_path=args.eval_set,
        outputs_dir=args.outputs_dir,
        samples_dir=args.samples_dir,
        include_cloud=args.include_cloud,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
