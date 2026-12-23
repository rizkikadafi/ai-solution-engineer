"""Configuration for Case 3: Enterprise Knowledge Chatbot."""

from dataclasses import dataclass, field
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

CASE_DIR = Path(__file__).resolve().parent.parent
KB_DIR = CASE_DIR / "data" / "knowledge_base"
EVAL_QUESTIONS_PATH = CASE_DIR / "data" / "eval_questions.jsonl"
OUTPUTS_DIR = CASE_DIR / "outputs"


@dataclass(frozen=True)
class RagConfig:
    """Settings for hybrid Ollama RAG retrieval, RBAC, and guardrails."""

    llm_mode: str = field(default_factory=lambda: os.getenv("LLM_MODE", "local_ollama"))
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_cloud_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_CLOUD_BASE_URL", "https://ollama.com"))
    ollama_chat_model: str = field(default_factory=lambda: os.getenv("OLLAMA_CHAT_MODEL", "llama3.1:8b"))
    ollama_cloud_model: str = field(default_factory=lambda: os.getenv("OLLAMA_CLOUD_MODEL", "gpt-oss:20b"))
    ollama_embed_model: str = field(default_factory=lambda: os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"))
    ollama_api_key: str | None = field(default_factory=lambda: os.getenv("OLLAMA_API_KEY") or None)
    top_k: int = field(default_factory=lambda: int(os.getenv("CASE3_TOP_K", "4")))
    min_similarity: float = 0.72
    valid_roles: frozenset[str] = frozenset({"employee", "finance", "hr_admin"})
