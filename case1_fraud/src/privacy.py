"""Privacy-by-Design helpers for Case 1 (pseudonymization, validation, log redaction)."""

import hashlib
import re
from collections.abc import Iterable

PII_FIELDS = frozenset({"email", "phone", "full_name", "ip_address", "address"})
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def pseudonymize_identifier(raw_id: str, salt: str = "case1-dev-salt") -> str:
    """Return a deterministic, non-reversible token for a sensitive identifier."""
    digest = hashlib.sha256(f"{salt}:{raw_id}".encode("utf-8")).hexdigest()[:16]
    return f"cust_{digest}"


def hash_ip_address(ip_address: str, salt: str = "case1-ip-salt") -> str:
    """Hash an IP address before feature storage so raw IPs are never retained."""
    digest = hashlib.sha256(f"{salt}:{ip_address}".encode("utf-8")).hexdigest()[:16]
    return f"ip_{digest}"


def sanitize_log_message(message: str) -> str:
    """Mask email and IPv4 PII patterns before emitting operational log entries."""
    masked = _EMAIL_RE.sub("[REDACTED_EMAIL]", message)
    return _IPV4_RE.sub("[REDACTED_IP]", masked)


def drop_pii_columns(columns: list[str]) -> list[str]:
    """Return feature/export columns with direct PII fields removed."""
    return [col for col in columns if col.lower() not in PII_FIELDS]


def validate_required_columns(df_columns: Iterable[str], required: Iterable[str], table_name: str) -> None:
    """Ensure required schema columns exist without exposing sample row values in errors."""
    missing = sorted(set(required) - set(df_columns))
    if missing:
        raise ValueError(f"Table '{table_name}' is missing required columns: {', '.join(missing)}")
