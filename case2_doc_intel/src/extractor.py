"""Document loaders and extractors for Case 2 (Regex baseline + Hybrid Ollama)."""

from abc import ABC, abstractmethod
from datetime import datetime
import json
import logging
from pathlib import Path
import re
from typing import Any, Literal
import ollama
from pydantic import ValidationError
from pypdf import PdfReader

from case2_doc_intel.src.config import DocIntelConfig
from case2_doc_intel.src.schemas import ExtractedInvoice
from case2_doc_intel.src.security import PrivacyPolicyError, redact_sensitive_text, resolve_llm_target

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You extract structured invoice fields from redacted document text.
Return ONLY valid JSON with these exact keys:
{
  "invoice_number": string or null,
  "vendor_name": string or null,
  "invoice_date": "YYYY-MM-DD" or null,
  "currency": 3-letter uppercase ISO currency code (e.g. "IDR", "USD") or null,
  "total_amount": number or null,
  "tax_amount": number or null,
  "heuristic_confidence": number between 0.0 and 1.0
}
Rules:
- Never invent missing or unreadable fields; return null when uncertain or absent.
- Convert dates like "09 Nov 2026" or "12/11/2026 (DD/MM/YYYY)" to "YYYY-MM-DD".
- Return plain numbers for total_amount and tax_amount without currency symbols or commas."""


class DocumentParseError(ValueError):
    """Raised when a file cannot be decoded or parsed safely."""


class UnsupportedVisionBackendError(RuntimeError):
    """Raised when an image document is submitted without an enabled vision backend."""


class LLMBackendError(RuntimeError):
    """Raised when the Ollama backend returns an API or connection error."""


def load_document_text(file_path: Path) -> str:
    """Read text from UTF-8 TXT or PDF documents; fail safely on corrupt or image inputs."""
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        try:
            text = file_path.read_text(encoding="utf-8").strip()
        except UnicodeDecodeError as exc:
            raise DocumentParseError("Text file is not valid UTF-8.") from exc
        if not text:
            raise DocumentParseError("Text document contains no readable content.")
        return text

    if suffix == ".pdf":
        try:
            reader = PdfReader(str(file_path))
            pages_text = [(page.extract_text() or "").strip() for page in reader.pages]
        except Exception as exc:
            raise DocumentParseError(f"Malformed or unreadable PDF: {type(exc).__name__}") from exc
        combined = "\n".join(part for part in pages_text if part).strip()
        if not combined:
            raise DocumentParseError("PDF contains no extractable text layer.")
        return combined

    if suffix in {".png", ".jpg", ".jpeg"}:
        raise UnsupportedVisionBackendError(
            "Image OCR/vision backend is not enabled in local PDF/TXT mode; route to manual review."
        )

    raise DocumentParseError(f"Unsupported file format: {suffix}")


def _parse_number(raw: str | None) -> float | None:
    if not raw:
        return None
    cleaned = re.sub(r"[^\d.,]", "", raw).strip()
    if not cleaned:
        return None
    # Handle Indonesian thousands dot-grouping like "3.330.000" vs decimal dot "2450.00"
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", cleaned):
        cleaned = cleaned.replace(".", "")
    else:
        cleaned = cleaned.replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_iso_date(raw: str | None) -> str | None:
    if not raw:
        return None
    candidate = raw.strip()
    for fmt in ("%Y-%m-%d", "%d %b %Y", "%d %B %Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(candidate, fmt).date().isoformat()
        except ValueError:
            continue
    return None


class BaseDocumentExtractor(ABC):
    """Abstract extractor interface returning ExtractedInvoice plus usage metadata."""

    @abstractmethod
    def extract_with_metadata(
        self,
        file_path: Path,
        sensitivity: Literal["standard", "confidential"] = "standard",
        fallback_to_local: bool = False,
    ) -> tuple[ExtractedInvoice, dict[str, Any]]:
        """Extract structured invoice fields and execution metadata."""


class RegexBaselineExtractor(BaseDocumentExtractor):
    """Simple deterministic regex baseline to benchmark against LLM extraction."""

    def extract_with_metadata(
        self,
        file_path: Path,
        sensitivity: Literal["standard", "confidential"] = "standard",
        fallback_to_local: bool = False,
    ) -> tuple[ExtractedInvoice, dict[str, Any]]:
        text = redact_sensitive_text(load_document_text(file_path))

        inv_match = re.search(r"(?im)^(?:invoice\s*(?:number|no\.?))\s*[:\-]\s*([A-Z0-9\-/]+)", text)
        vendor_match = re.search(r"(?im)^(?:vendor(?:\s*name)?)\s*[:\-]\s*(.+)$", text)
        date_match = re.search(r"(?im)^(?:invoice\s*date|date)\s*[:\-]\s*(\d{4}-\d{2}-\d{2})", text)
        curr_match = re.search(r"(?im)^currency\s*[:\-]\s*([A-Z]{3})\b", text)
        total_match = re.search(r"(?im)^(?:total(?:\s*amount)?)\s*[:\-]\s*([^\n]+)$", text)
        tax_match = re.search(r"(?im)^(?:tax(?:\s*(?:amount|\([^)]+\)))?)\s*[:\-]\s*([^\n]+)$", text)

        fields = {
            "invoice_number": inv_match.group(1).strip() if inv_match else None,
            "vendor_name": vendor_match.group(1).strip() if vendor_match else None,
            "invoice_date": _parse_iso_date(date_match.group(1)) if date_match else None,
            "currency": curr_match.group(1).strip().upper() if curr_match else None,
            "total_amount": _parse_number(total_match.group(1)) if total_match else None,
            "tax_amount": _parse_number(tax_match.group(1)) if tax_match else None,
        }
        populated = sum(1 for v in fields.values() if v is not None)
        invoice = ExtractedInvoice(**fields, heuristic_confidence=round(populated / 6.0, 4))
        return invoice, {"backend": "regex_baseline", "prompt_tokens": 0, "completion_tokens": 0}


class OllamaDocumentExtractor(BaseDocumentExtractor):
    """Hybrid Ollama extractor (local llama3.1:8b default + policy-guarded cloud option)."""

    def __init__(self, config: DocIntelConfig | None = None, client: Any | None = None) -> None:
        self.config = config or DocIntelConfig()
        self._client = client

    def _get_client(self, backend_label: str) -> Any:
        if self._client is not None:
            return self._client
        if backend_label == "cloud_ollama":
            if not self.config.ollama_api_key:
                raise PrivacyPolicyError("OLLAMA_API_KEY is required when using cloud_ollama.")
            return ollama.Client(
                host=self.config.ollama_cloud_base_url,
                headers={"Authorization": f"Bearer {self.config.ollama_api_key}"},
            )
        return ollama.Client(host=self.config.ollama_base_url)

    @staticmethod
    def _strip_json_fences(raw_content: str) -> str:
        stripped = raw_content.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.IGNORECASE | re.DOTALL).strip()
        return stripped

    def extract_with_metadata(
        self,
        file_path: Path,
        sensitivity: Literal["standard", "confidential"] = "standard",
        fallback_to_local: bool = False,
    ) -> tuple[ExtractedInvoice, dict[str, Any]]:
        raw_text = load_document_text(file_path)
        redacted_text = redact_sensitive_text(raw_text)
        backend_label, model_name = resolve_llm_target(
            self.config,
            sensitivity=sensitivity,
            fallback_to_local=fallback_to_local,
        )

        logger.info("Extracting %s via %s (%s)", file_path.name, backend_label, model_name)
        try:
            response = self._get_client(backend_label).chat(
                model=model_name,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": f"Document text:\n{redacted_text}"},
                ],
                format="json",
                options={"temperature": 0.0},
            )
        except PrivacyPolicyError:
            raise
        except Exception as exc:
            if backend_label == "cloud_ollama" and fallback_to_local:
                logger.warning("Cloud Ollama failed (%s); falling back to local %s.", type(exc).__name__, self.config.ollama_chat_model)
                backend_label = "local_ollama_fallback"
                model_name = self.config.ollama_chat_model
                try:
                    response = self._get_client(backend_label).chat(
                        model=model_name,
                        messages=[
                            {"role": "system", "content": _SYSTEM_PROMPT},
                            {"role": "user", "content": f"Document text:\n{redacted_text}"},
                        ],
                        format="json",
                        options={"temperature": 0.0},
                    )
                except Exception as fallback_exc:
                    raise LLMBackendError(
                        f"Local fallback LLM failed ({type(fallback_exc).__name__})."
                    ) from fallback_exc
            else:
                status_code = getattr(exc, "status_code", None)
                detail = f"status={status_code}" if status_code is not None else type(exc).__name__
                raise LLMBackendError(f"Ollama backend error ({detail}).") from exc

        content = response["message"]["content"] if isinstance(response, dict) else response.message.content
        prompt_tokens = response.get("prompt_eval_count", 0) if isinstance(response, dict) else getattr(response, "prompt_eval_count", 0)
        completion_tokens = response.get("eval_count", 0) if isinstance(response, dict) else getattr(response, "eval_count", 0)

        try:
            payload = json.loads(self._strip_json_fences(content))
            if not isinstance(payload, dict):
                raise ValueError("Model response JSON is not an object.")
            invoice = ExtractedInvoice.model_validate(payload)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            invoice = ExtractedInvoice(
                heuristic_confidence=0.0,
                needs_manual_review=True,
                review_reasons=[f"JSON/schema validation failed: {type(exc).__name__}"],
            )

        meta = {
            "backend": f"{backend_label}:{model_name}",
            "prompt_tokens": int(prompt_tokens or 0),
            "completion_tokens": int(completion_tokens or 0),
        }
        return invoice, meta
