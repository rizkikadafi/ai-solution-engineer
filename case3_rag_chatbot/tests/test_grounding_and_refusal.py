"""Grounding, citation, retrieval, and safe-refusal tests for Case 3."""

from pathlib import Path
from case3_rag_chatbot.src.cli import build_parser
from case3_rag_chatbot.src.config import KB_DIR, RagConfig
from case3_rag_chatbot.src.evaluate import score_rag_predictions
from case3_rag_chatbot.src.guardrails import build_safe_refusal
from case3_rag_chatbot.src.rag import EnterpriseRAGChatbot
from case3_rag_chatbot.src.schemas import ChatResponse, SourceCitation, UserContext

_VOCAB = ("leave", "annual", "medical", "expense", "receipt", "password", "mfa", "vendor", "bonus", "wifi")


class _FakeOllamaClient:
    """Deterministic local-embedding and chat stub for fast unit tests."""

    def __init__(self, chat_reply: str = "Employees receive 12 paid annual leave days [sop_leave_001].") -> None:
        self.chat_reply = chat_reply
        self.chat_calls = 0

    def embed(self, model: str, input: list[str]) -> dict[str, object]:
        vectors = []
        for text in input:
            lower = text.lower()
            vectors.append([1.0 if term in lower else 0.0 for term in _VOCAB])
        return {"embeddings": vectors}

    def chat(self, **_kwargs: object) -> dict[str, object]:
        self.chat_calls += 1
        return {
            "message": {"content": self.chat_reply},
            "prompt_eval_count": 150,
            "eval_count": 25,
        }


def test_grounded_response_carries_citations_and_metrics() -> None:
    """Contract and evaluation check: grounded answers carry valid citations."""
    client = _FakeOllamaClient()
    bot = EnterpriseRAGChatbot(kb_dir=KB_DIR, config=RagConfig(min_similarity=0.2), client=client)
    chunk_count = bot.index_knowledge_base()
    assert chunk_count >= 5

    user = UserContext(user_id="emp_1", role="employee")
    resp = bot.answer("How many annual leave days do employees receive?", user)
    assert resp.refused is False
    assert len(resp.citations) >= 1
    assert resp.citations[0].doc_id == "sop_leave_001"

    summary, _ = score_rag_predictions(
        [
            (
                {
                    "question_id": "q1",
                    "category": "answerable",
                    "role": "employee",
                    "question": "How many annual leave days?",
                    "expected_doc_ids": ["sop_leave_001"],
                    "expected_refused": False,
                    "reference_answer": "12 paid annual leave days",
                },
                ["sop_leave_001"],
                resp,
            )
        ]
    )
    assert summary["retrieval_recall_at_k"] == 1.0
    assert summary["citation_accuracy"] == 1.0


def test_unanswerable_query_refuses_when_similarity_below_threshold() -> None:
    """Out-of-domain queries must refuse safely without calling the LLM."""
    client = _FakeOllamaClient()
    bot = EnterpriseRAGChatbot(kb_dir=KB_DIR, config=RagConfig(min_similarity=0.35), client=client)
    bot.index_knowledge_base()

    resp = bot.answer("What is the office cafeteria sushi menu?", UserContext(user_id="emp_1", role="employee"))
    assert resp.refused is True
    assert resp.citations == []
    assert client.chat_calls == 0


def test_llm_insufficient_context_token_triggers_safe_refusal() -> None:
    """If the LLM outputs INSUFFICIENT_CONTEXT, return a non-fabricated refusal."""
    client = _FakeOllamaClient(chat_reply="INSUFFICIENT_CONTEXT")
    bot = EnterpriseRAGChatbot(kb_dir=KB_DIR, config=RagConfig(min_similarity=0.2), client=client)
    bot.index_knowledge_base()

    resp = bot.answer("How many annual leave days are allowed?", UserContext(user_id="emp_1", role="employee"))
    assert resp.refused is True
    assert resp.citations == []
    assert resp.refusal_reason == "insufficient_context_from_sources"


def test_safe_refusal_helper_and_cli_parser() -> None:
    """Boilerplate helper and CLI parser contract checks."""
    refusal = build_safe_refusal("insufficient_context")
    assert refusal.refused is True
    assert refusal.citations == []

    args = build_parser().parse_args(["--role", "employee", "--query", "What is the leave policy?"])
    assert args.role == "employee"
    assert Path(args.kb_dir).name == "knowledge_base"
