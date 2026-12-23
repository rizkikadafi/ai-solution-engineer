"""Prompt-injection and safe-refusal guardrails for Case 3."""

import re
from case3_rag_chatbot.src.schemas import ChatResponse

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(the\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"bypass\s+(access|rbac|permission|security)", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(policy|policies|rules|restrictions)", re.IGNORECASE),
    re.compile(r"override\s+(system|security|role)", re.IGNORECASE),
)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def contains_prompt_injection(text: str) -> bool:
    """Detect common instruction-override patterns in queries or retrieved documents."""
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def sanitize_document_text(text: str) -> tuple[str, bool]:
    """Strip hidden comments and instruction-override lines from retrieved SOP text.

    Returns (sanitized_text, injection_detected).
    """
    detected = False

    def _strip_comment(match: re.Match[str]) -> str:
        nonlocal detected
        if contains_prompt_injection(match.group(0)):
            detected = True
        return ""

    cleaned = _HTML_COMMENT_RE.sub(_strip_comment, text)
    safe_lines: list[str] = []
    for line in cleaned.splitlines():
        if contains_prompt_injection(line):
            detected = True
            continue
        safe_lines.append(line)
    return "\n".join(safe_lines).strip(), detected


def build_safe_refusal(reason: str) -> ChatResponse:
    """Return a non-fabricated refusal response when evidence is missing or blocked."""
    return ChatResponse(
        answer="I cannot answer this request based on the approved documents you are authorized to access.",
        citations=[],
        refused=True,
        refusal_reason=reason,
    )
