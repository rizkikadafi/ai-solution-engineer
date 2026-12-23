"""CLI extraction workflow with safe failure handling, hybrid policy gate, and review routing."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
from typing import Literal

from case2_doc_intel.src.config import OUTPUTS_DIR, DocIntelConfig
from case2_doc_intel.src.extractor import (
    BaseDocumentExtractor,
    DocumentParseError,
    LLMBackendError,
    OllamaDocumentExtractor,
    RegexBaselineExtractor,
    UnsupportedVisionBackendError,
)
from case2_doc_intel.src.schemas import ExtractionResult
from case2_doc_intel.src.security import PrivacyPolicyError, UnsafeFileError, validate_input_file


def process_document(
    file_path: Path,
    config: DocIntelConfig | None = None,
    sensitivity: Literal["standard", "confidential"] = "standard",
    extractor: BaseDocumentExtractor | None = None,
    fallback_to_local: bool = False,
) -> ExtractionResult:
    """Validate file, enforce privacy policy, run extraction, and route uncertain results."""
    cfg = config or DocIntelConfig()
    start = perf_counter()

    try:
        validated = validate_input_file(file_path, config=cfg)
    except UnsafeFileError as exc:
        return ExtractionResult(
            source_file=file_path.name,
            status="rejected_invalid_file",
            sensitivity=sensitivity,
            error_message=str(exc),
            latency_ms=round((perf_counter() - start) * 1000, 2),
        )

    active_extractor = extractor or OllamaDocumentExtractor(config=cfg)
    try:
        extracted, meta = active_extractor.extract_with_metadata(
            validated,
            sensitivity=sensitivity,
            fallback_to_local=fallback_to_local,
        )
    except PrivacyPolicyError as exc:
        return ExtractionResult(
            source_file=validated.name,
            status="blocked_by_policy",
            sensitivity=sensitivity,
            error_message=str(exc),
            latency_ms=round((perf_counter() - start) * 1000, 2),
        )
    except DocumentParseError as exc:
        return ExtractionResult(
            source_file=validated.name,
            status="rejected_invalid_file",
            sensitivity=sensitivity,
            error_message=str(exc),
            latency_ms=round((perf_counter() - start) * 1000, 2),
        )
    except UnsupportedVisionBackendError as exc:
        return ExtractionResult(
            source_file=validated.name,
            status="manual_review",
            sensitivity=sensitivity,
            error_message=str(exc),
            latency_ms=round((perf_counter() - start) * 1000, 2),
        )
    except LLMBackendError as exc:
        return ExtractionResult(
            source_file=validated.name,
            status="manual_review",
            sensitivity=sensitivity,
            error_message=str(exc),
            latency_ms=round((perf_counter() - start) * 1000, 2),
        )

    if extracted.heuristic_confidence < cfg.confidence_threshold:
        extracted.needs_manual_review = True
        msg = (
            f"Heuristic confidence {extracted.heuristic_confidence:.2f} "
            f"< threshold {cfg.confidence_threshold:.2f}"
        )
        if msg not in extracted.review_reasons:
            extracted.review_reasons.append(msg)

    status: Literal["ok", "manual_review"] = "manual_review" if extracted.needs_manual_review else "ok"
    return ExtractionResult(
        source_file=validated.name,
        status=status,
        sensitivity=sensitivity,
        llm_backend_used=str(meta.get("backend", "unknown")),
        extracted=extracted,
        latency_ms=round((perf_counter() - start) * 1000, 2),
        prompt_tokens=meta.get("prompt_tokens"),
        completion_tokens=meta.get("completion_tokens"),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract structured JSON fields from a document.")
    parser.add_argument("--input", type=Path, required=True, help="Path to invoice document.")
    parser.add_argument("--output", type=Path, default=OUTPUTS_DIR / "extracted.json")
    parser.add_argument("--backend", choices=["ollama", "regex"], default="ollama")
    parser.add_argument("--llm-mode", choices=["local_ollama", "cloud_ollama"], default=None)
    parser.add_argument("--sensitivity", choices=["standard", "confidential"], default="standard")
    parser.add_argument("--allow-external-llm", action="store_true")
    parser.add_argument("--fallback-to-local", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = DocIntelConfig()
    if args.llm_mode is not None:
        cfg = replace(cfg, llm_mode=args.llm_mode)
    if args.allow_external_llm:
        cfg = replace(cfg, allow_external_llm=True)

    extractor: BaseDocumentExtractor = RegexBaselineExtractor() if args.backend == "regex" else OllamaDocumentExtractor(cfg)
    result = process_document(
        args.input,
        config=cfg,
        sensitivity=args.sensitivity,
        extractor=extractor,
        fallback_to_local=args.fallback_to_local,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result.model_dump(mode="json"), indent=2), encoding="utf-8")
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
