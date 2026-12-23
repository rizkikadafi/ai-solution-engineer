"""Configuration for Case 2: Document Intelligence."""

from dataclasses import dataclass, field
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

CASE_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = CASE_DIR / "data" / "samples"
EVAL_SET_PATH = CASE_DIR / "data" / "eval_set.jsonl"
OUTPUTS_DIR = CASE_DIR / "outputs"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class DocIntelConfig:
    """Settings for hybrid Ollama extraction, privacy policy, and input validation."""

    llm_mode: str = field(default_factory=lambda: os.getenv("LLM_MODE", "local_ollama"))
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_cloud_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_CLOUD_BASE_URL", "https://ollama.com"))
    ollama_chat_model: str = field(default_factory=lambda: os.getenv("OLLAMA_CHAT_MODEL", "llama3.1:8b"))
    ollama_cloud_model: str = field(default_factory=lambda: os.getenv("OLLAMA_CLOUD_MODEL", "gpt-oss:20b"))
    ollama_vision_model: str = field(default_factory=lambda: os.getenv("OLLAMA_VISION_MODEL", "llama3.2-vision"))
    ollama_api_key: str | None = field(default_factory=lambda: os.getenv("OLLAMA_API_KEY") or None)
    allow_external_llm: bool = field(default_factory=lambda: _env_bool("CASE2_ALLOW_EXTERNAL_LLM", False))
    allowed_extensions: frozenset[str] = frozenset({".pdf", ".txt", ".png", ".jpg", ".jpeg"})
    max_file_bytes: int = 5 * 1024 * 1024  # 5 MB
    confidence_threshold: float = field(default_factory=lambda: float(os.getenv("CASE2_CONFIDENCE_THRESHOLD", "0.75")))
