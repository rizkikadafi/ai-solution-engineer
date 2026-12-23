"""Security & Privacy-by-Design controls for Case 2 (file validation, PII redaction, LLM policy)."""

from pathlib import Path
import re
from typing import Literal
from case2_doc_intel.src.config import DocIntelConfig

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(
    r"(?:\+\d{1,3}[\s\-]?\d{2,4}[\s\-]?\d{3,4}[\s\-]?\d{3,4}"
    r"|\b0\d{2,3}[\s\-]\d{3,4}[\s\-]\d{3,5}\b"
    r"|(?i:(?:phone|tel|mobile|hp)\s*[:#]?\s*)\+?\d[\d\-\s()]{6,}\d)"
)
_NPWP_RE = re.compile(r"\b\d{2}\.\d{3}\.\d{3}\.\d-\d{3}\.\d{3}\b")
_BANK_ACCT_RE = re.compile(r"(?i)(account\s*(?:no\.?|number|#)?\s*[:#]?\s*)(\d[\d\-\s]{6,}\d)")


class UnsafeFileError(ValueError):
    """Raised when an uploaded/input file fails security or format validation."""


class PrivacyPolicyError(PermissionError):
    """Raised when external LLM transfer violates privacy policy or confidentiality rules."""


def validate_input_file(file_path: Path, base_dir: Path | None = None, config: DocIntelConfig | None = None) -> Path:
    """Validate file path, extension allowlist, existence, and size before processing."""
    cfg = config or DocIntelConfig()
    resolved = file_path.resolve()

    if base_dir is not None and not resolved.is_relative_to(base_dir.resolve()):
        raise UnsafeFileError("Rejected path outside allowed directory.")

    if resolved.suffix.lower() not in cfg.allowed_extensions:
        raise UnsafeFileError(f"Unsupported file extension: {resolved.suffix}")

    if not resolved.exists() or not resolved.is_file():
        raise UnsafeFileError("File does not exist or is not a regular file.")

    if resolved.stat().st_size == 0 or resolved.stat().st_size > cfg.max_file_bytes:
        raise UnsafeFileError("File is empty or exceeds maximum allowed size.")

    return resolved


def redact_sensitive_text(text: str) -> str:
    """Mask email, phone, NPWP/tax ID, and bank account patterns before logs or LLM payloads."""
    masked = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    masked = _NPWP_RE.sub("[REDACTED_TAX_ID]", masked)
    masked = _BANK_ACCT_RE.sub(r"\1[REDACTED_BANK_ACCT]", masked)
    return _PHONE_RE.sub("[REDACTED_PHONE]", masked)


def resolve_llm_target(
    config: DocIntelConfig,
    sensitivity: Literal["standard", "confidential"] = "standard",
    fallback_to_local: bool = False,
) -> tuple[str, str]:
    """Resolve whether inference runs locally or on Ollama Cloud under Privacy Policy Gate.

    Returns (backend_label, model_name). Raises PrivacyPolicyError if external transfer
    is requested for confidential data or without explicit approval (unless fallback_to_local=True).
    """
    mode = config.llm_mode.strip().lower()
    if mode == "local_ollama":
        return ("local_ollama", config.ollama_chat_model)

    if mode == "cloud_ollama":
        if sensitivity == "confidential":
            if fallback_to_local:
                return ("local_ollama_fallback", config.ollama_chat_model)
            raise PrivacyPolicyError(
                "External cloud_ollama transfer is blocked for confidential documents."
            )
        if not config.allow_external_llm:
            if fallback_to_local:
                return ("local_ollama_fallback", config.ollama_chat_model)
            raise PrivacyPolicyError(
                "External cloud_ollama transfer requires allow_external_llm=True."
            )
        return ("cloud_ollama", config.ollama_cloud_model)

    raise ValueError(f"Unsupported llm_mode: {config.llm_mode}")
