"""Privacy-by-Design & negative security tests for Case 2 (>= 2 tests required)."""

import json
from pathlib import Path
from unittest.mock import MagicMock
import pytest

from case2_doc_intel.src.config import DocIntelConfig
from case2_doc_intel.src.extractor import OllamaDocumentExtractor
from case2_doc_intel.src.pipeline import process_document
from case2_doc_intel.src.security import (
    PrivacyPolicyError,
    UnsafeFileError,
    redact_sensitive_text,
    resolve_llm_target,
    validate_input_file,
)


def test_negative_path_traversal_and_oversized_upload_rejected(tmp_path: Path) -> None:
    """Negative security test: files outside base_dir or exceeding max_file_bytes are blocked."""
    allowed_dir = tmp_path / "uploads"
    allowed_dir.mkdir()
    outside_file = tmp_path / "secret.txt"
    outside_file.write_text("confidential", encoding="utf-8")

    with pytest.raises(UnsafeFileError):
        validate_input_file(outside_file, base_dir=allowed_dir)

    big_file = allowed_dir / "huge.txt"
    big_file.write_text("A" * 200, encoding="utf-8")
    tiny_cfg = DocIntelConfig(max_file_bytes=50)
    with pytest.raises(UnsafeFileError):
        validate_input_file(big_file, base_dir=allowed_dir, config=tiny_cfg)


def test_pii_is_redacted_while_dates_and_invoice_ids_remain_intact(tmp_path: Path) -> None:
    """Privacy control: emails, phones, NPWP, and bank accounts are masked before LLM calls."""
    raw = (
        "Invoice Number: INV-2026-008\n"
        "Invoice Date: 2026-11-18\n"
        "Billing Contact: billing.secret@vteki-demo.test\n"
        "Phone: +62 812-3456-7890\n"
        "NPWP: 01.234.567.8-901.000\n"
        "Account No: 1234567890\n"
    )
    masked = redact_sensitive_text(raw)
    assert "billing.secret@vteki-demo.test" not in masked
    assert "812-3456-7890" not in masked
    assert "01.234.567.8-901.000" not in masked
    assert "1234567890" not in masked
    assert "2026-11-18" in masked
    assert "INV-2026-008" in masked

    doc_path = tmp_path / "pii_invoice.txt"
    doc_path.write_text(raw + "Vendor: PT Aman\nCurrency: IDR\nTotal Amount: 100000\n", encoding="utf-8")
    mock_client = MagicMock()
    mock_client.chat.return_value = {
        "message": {
            "content": json.dumps(
                {
                    "invoice_number": "INV-2026-008",
                    "vendor_name": "PT Aman",
                    "invoice_date": "2026-11-18",
                    "currency": "IDR",
                    "total_amount": 100000.0,
                    "tax_amount": None,
                    "heuristic_confidence": 0.9,
                }
            )
        }
    }
    cfg = DocIntelConfig(llm_mode="local_ollama")
    process_document(doc_path, config=cfg, sensitivity="confidential", extractor=OllamaDocumentExtractor(cfg, client=mock_client))
    sent_messages = mock_client.chat.call_args.kwargs["messages"]
    sent_user_prompt = sent_messages[1]["content"]
    assert "billing.secret@vteki-demo.test" not in sent_user_prompt
    assert "1234567890" not in sent_user_prompt


def test_negative_cloud_llm_blocked_without_approval_and_on_confidential_docs(tmp_path: Path) -> None:
    """Negative security tests: cloud_ollama is blocked unless approved AND non-confidential."""
    unapproved_cloud = DocIntelConfig(llm_mode="cloud_ollama", allow_external_llm=False)
    with pytest.raises(PrivacyPolicyError):
        resolve_llm_target(unapproved_cloud, sensitivity="standard")

    approved_cloud = DocIntelConfig(llm_mode="cloud_ollama", allow_external_llm=True)
    with pytest.raises(PrivacyPolicyError):
        resolve_llm_target(approved_cloud, sensitivity="confidential")

    # End-to-end pipeline verification: mock client must never be called when blocked
    secret_doc = tmp_path / "confidential.txt"
    secret_doc.write_text("Invoice Number: INV-SEC-1\nTotal Amount: 5000", encoding="utf-8")
    mock_client = MagicMock()
    res = process_document(
        secret_doc,
        config=approved_cloud,
        sensitivity="confidential",
        extractor=OllamaDocumentExtractor(approved_cloud, client=mock_client),
        fallback_to_local=False,
    )
    assert res.status == "blocked_by_policy"
    mock_client.chat.assert_not_called()

    # Fallback mode routes confidential docs safely to local Ollama instead of cloud
    backend, model = resolve_llm_target(approved_cloud, sensitivity="confidential", fallback_to_local=True)
    assert backend == "local_ollama_fallback"
    assert model == approved_cloud.ollama_chat_model


def test_negative_cloud_requires_api_key_and_local_stays_on_localhost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative & control test: cloud_ollama fails cleanly without API key; local uses localhost."""
    doc = tmp_path / "doc.txt"
    doc.write_text("Invoice Number: INV-77\nVendor: PT Lokal\nTotal: 50000", encoding="utf-8")

    cloud_no_key = DocIntelConfig(llm_mode="cloud_ollama", allow_external_llm=True, ollama_api_key=None)
    res = process_document(doc, config=cloud_no_key, sensitivity="standard")
    assert res.status == "blocked_by_policy"
    assert "OLLAMA_API_KEY" in (res.error_message or "")

    captured_hosts: list[str] = []

    class _DummyClient:
        def __init__(self, host: str | None = None, **_kwargs: object) -> None:
            captured_hosts.append(str(host))

        def chat(self, **_kwargs: object) -> dict[str, object]:
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "invoice_number": "INV-77",
                            "vendor_name": "PT Lokal",
                            "invoice_date": "2026-11-10",
                            "currency": "IDR",
                            "total_amount": 50000.0,
                            "tax_amount": 5000.0,
                            "heuristic_confidence": 0.9,
                        }
                    )
                }
            }

    monkeypatch.setattr("case2_doc_intel.src.extractor.ollama.Client", _DummyClient)
    local_cfg = DocIntelConfig(llm_mode="local_ollama", ollama_api_key=None)
    local_res = process_document(doc, config=local_cfg)
    assert local_res.status == "ok"
    assert captured_hosts == [local_cfg.ollama_base_url]
