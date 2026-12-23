"""Validation, missing-field, malformed-file, and evaluation tests for Case 2."""

import json
from pathlib import Path
from unittest.mock import MagicMock
import ollama

from case2_doc_intel.src.config import DocIntelConfig
from case2_doc_intel.src.evaluate import score_extraction_records
from case2_doc_intel.src.extractor import OllamaDocumentExtractor, RegexBaselineExtractor
from case2_doc_intel.src.pipeline import process_document
from case2_doc_intel.src.sample_gen import write_simple_pdf
from case2_doc_intel.src.schemas import ExtractedInvoice


def _mock_ollama_client(payload: dict[str, object]) -> MagicMock:
    client = MagicMock()
    client.chat.return_value = {
        "message": {"content": json.dumps(payload)},
        "prompt_eval_count": 120,
        "eval_count": 45,
    }
    return client


def test_missing_fields_automatically_route_to_manual_review() -> None:
    """Schema contract: incomplete extractions must trigger manual review."""
    invoice = ExtractedInvoice(
        invoice_number="INV-001",
        vendor_name=None,
        invoice_date=None,
        currency="IDR",
        total_amount=50000.0,
    )
    assert invoice.needs_manual_review is True
    assert set(invoice.missing_fields) == {"vendor_name", "invoice_date"}


def test_complete_pdf_extraction_with_high_confidence_returns_ok(tmp_path: Path) -> None:
    """Valid PDF extracted cleanly above confidence threshold returns status='ok'."""
    pdf_path = tmp_path / "clean.pdf"
    write_simple_pdf(
        pdf_path,
        [
            "Invoice Number: INV-2026-100",
            "Vendor: PT Test Sukses",
            "Invoice Date: 2026-11-10",
            "Currency: IDR",
            "Tax Amount: 110000",
            "Total Amount: 1110000",
        ],
    )
    client = _mock_ollama_client(
        {
            "invoice_number": "INV-2026-100",
            "vendor_name": "PT Test Sukses",
            "invoice_date": "2026-11-10",
            "currency": "IDR",
            "total_amount": 1110000.0,
            "tax_amount": 110000.0,
            "heuristic_confidence": 0.92,
        }
    )
    cfg = DocIntelConfig(llm_mode="local_ollama", confidence_threshold=0.75)
    res = process_document(pdf_path, config=cfg, extractor=OllamaDocumentExtractor(cfg, client=client))
    assert res.status == "ok"
    assert res.llm_backend_used == f"local_ollama:{cfg.ollama_chat_model}"
    assert res.extracted is not None
    assert res.extracted.total_amount == 1110000.0


def test_low_confidence_routes_to_manual_review(tmp_path: Path) -> None:
    """Even if fields are populated, low heuristic confidence forces manual_review."""
    txt_path = tmp_path / "noisy.txt"
    txt_path.write_text("Invoice Number: INV-99\nVendor: CV Blur\nTotal: 50000", encoding="utf-8")
    client = _mock_ollama_client(
        {
            "invoice_number": "INV-99",
            "vendor_name": "CV Blur",
            "invoice_date": "2026-11-10",
            "currency": "IDR",
            "total_amount": 50000.0,
            "tax_amount": 5000.0,
            "heuristic_confidence": 0.45,
        }
    )
    cfg = DocIntelConfig(llm_mode="local_ollama", confidence_threshold=0.75)
    res = process_document(txt_path, config=cfg, extractor=OllamaDocumentExtractor(cfg, client=client))
    assert res.status == "manual_review"
    assert res.extracted is not None
    assert res.extracted.needs_manual_review is True


def test_unsupported_and_corrupt_files_fail_safely(tmp_path: Path) -> None:
    """Unsupported extensions and corrupt PDFs fail safely without crashing."""
    bad_exe = tmp_path / "payload.exe"
    bad_exe.write_bytes(b"MZ_NOT_ALLOWED")
    assert process_document(bad_exe).status == "rejected_invalid_file"

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\nBROKEN_CONTENT")
    corrupt_res = process_document(corrupt_pdf, extractor=RegexBaselineExtractor())
    assert corrupt_res.status == "rejected_invalid_file"

    image_file = tmp_path / "scan.png"
    image_file.write_bytes(b"\x89PNG\r\n\x1a\nFAKEIMAGE")
    img_res = process_document(image_file, extractor=RegexBaselineExtractor())
    assert img_res.status == "manual_review"


def test_evaluation_metrics_report_exact_normalized_and_missing_rates(tmp_path: Path) -> None:
    """Evaluation scoring computes accuracy, missing rate, and error breakdown."""
    sample = tmp_path / "inv.txt"
    sample.write_text(
        "Invoice Number: INV-1\nVendor: PT Satu\nDate: 2026-11-01\nCurrency: IDR\nTotal: 1000",
        encoding="utf-8",
    )
    res = process_document(sample, extractor=RegexBaselineExtractor())
    expected = {
        "invoice_number": "INV-1",
        "vendor_name": "PT Satu",
        "invoice_date": "2026-11-01",
        "currency": "IDR",
        "total_amount": 1000.0,
        "tax_amount": 100.0,
    }
    summary = score_extraction_records([({"expected": expected}, res)])
    assert summary["documents_evaluated"] == 1
    assert summary["missing_field_rate"] > 0.0
    assert summary["error_breakdown"]["missing_field"] == 1


def test_llm_backend_error_routes_safely_and_supports_local_fallback(tmp_path: Path) -> None:
    """HTTP 402/API failures must fail safely to manual_review or fall back to local Ollama."""
    doc = tmp_path / "doc.txt"
    doc.write_text("Invoice Number: INV-50\nVendor: PT Demo\nTotal: 1000", encoding="utf-8")

    failing_client = MagicMock()
    failing_client.chat.side_effect = ollama.ResponseError("Payment Required", status_code=402)
    cloud_cfg = DocIntelConfig(llm_mode="cloud_ollama", allow_external_llm=True)

    res = process_document(
        doc,
        config=cloud_cfg,
        extractor=OllamaDocumentExtractor(cloud_cfg, client=failing_client),
        fallback_to_local=False,
    )
    assert res.status == "manual_review"
    assert "status=402" in (res.error_message or "")

    fallback_client = MagicMock()
    fallback_client.chat.side_effect = [
        ollama.ResponseError("Payment Required", status_code=402),
        {
            "message": {
                "content": json.dumps(
                    {
                        "invoice_number": "INV-50",
                        "vendor_name": "PT Demo",
                        "invoice_date": "2026-11-10",
                        "currency": "IDR",
                        "total_amount": 1000.0,
                        "tax_amount": 100.0,
                        "heuristic_confidence": 0.9,
                    }
                )
            }
        },
    ]
    res_fb = process_document(
        doc,
        config=cloud_cfg,
        extractor=OllamaDocumentExtractor(cloud_cfg, client=fallback_client),
        fallback_to_local=True,
    )
    assert res_fb.status == "ok"
    assert res_fb.llm_backend_used == f"local_ollama_fallback:{cloud_cfg.ollama_chat_model}"
