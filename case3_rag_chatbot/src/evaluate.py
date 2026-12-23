"""Evaluation CLI for Case 3 (Recall@K, correctness, faithfulness, citation accuracy, refusal)."""

import argparse
import json
from pathlib import Path
import re
from typing import Any
import numpy as np

from case3_rag_chatbot.src.config import EVAL_QUESTIONS_PATH, KB_DIR, OUTPUTS_DIR, RagConfig
from case3_rag_chatbot.src.rag import EnterpriseRAGChatbot
from case3_rag_chatbot.src.schemas import ChatResponse, UserContext

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
        "in", "is", "it", "many", "must", "of", "on", "or", "per", "the", "to",
        "up", "when", "with", "within", "what", "who",
    }
)


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 1}


def _token_recall(reference: str, candidate: str) -> float:
    ref_tokens = _content_tokens(reference)
    if not ref_tokens:
        return 1.0
    cand_tokens = _content_tokens(candidate)
    return round(len(ref_tokens & cand_tokens) / len(ref_tokens), 4)


def score_rag_predictions(
    items_and_responses: list[tuple[dict[str, Any], list[str], ChatResponse]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute Recall@K, correctness, faithfulness, citation accuracy, refusal quality, and latency."""
    answerable_recalls: list[float] = []
    answerable_correctness: list[float] = []
    answerable_faithfulness: list[float] = []
    answerable_citation_acc: list[float] = []

    refusal_tp = 0
    refusal_fp = 0
    refusal_fn = 0
    refusal_tn = 0
    latencies: list[float] = []
    prompt_tokens_total = 0
    completion_tokens_total = 0
    per_question: list[dict[str, Any]] = []

    for item, retrieved_doc_ids, resp in items_and_responses:
        if resp.latency_ms is not None:
            latencies.append(resp.latency_ms)
        prompt_tokens_total += int(resp.prompt_tokens or 0)
        completion_tokens_total += int(resp.completion_tokens or 0)

        expected_refused = bool(item["expected_refused"])
        expected_docs = set(item.get("expected_doc_ids", []))
        cited_docs = {c.doc_id for c in resp.citations}

        if expected_refused and resp.refused:
            refusal_tp += 1
        elif not expected_refused and resp.refused:
            refusal_fp += 1
        elif expected_refused and not resp.refused:
            refusal_fn += 1
        else:
            refusal_tn += 1

        q_metrics: dict[str, Any] = {
            "question_id": item["question_id"],
            "category": item["category"],
            "role": item["role"],
            "question": item["question"],
            "expected_refused": expected_refused,
            "actual_refused": resp.refused,
            "refusal_reason": resp.refusal_reason,
            "expected_doc_ids": sorted(expected_docs),
            "retrieved_doc_ids": retrieved_doc_ids,
            "cited_doc_ids": sorted(cited_docs),
            "reference_answer": item["reference_answer"],
            "model_answer": resp.answer,
            "citations": [c.model_dump() for c in resp.citations],
            "latency_ms": resp.latency_ms,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "manual_review_judgment": "PENDING_HUMAN_REVIEW",
        }

        if not expected_refused:
            recall_k = (
                len(expected_docs & set(retrieved_doc_ids)) / len(expected_docs)
                if expected_docs
                else 1.0
            )
            correctness = 0.0 if resp.refused else _token_recall(item["reference_answer"], resp.answer)
            cited_context = " ".join(c.excerpt for c in resp.citations)
            ans_tokens = _content_tokens(resp.answer) - expected_docs
            ctx_tokens = _content_tokens(cited_context)
            faithfulness = (
                round(len(ans_tokens & ctx_tokens) / len(ans_tokens), 4)
                if (not resp.refused and ans_tokens and cited_context)
                else 0.0
            )
            citation_ok = 1.0 if (not resp.refused and bool(expected_docs & cited_docs)) else 0.0

            answerable_recalls.append(recall_k)
            answerable_correctness.append(correctness)
            answerable_faithfulness.append(faithfulness)
            answerable_citation_acc.append(citation_ok)

            q_metrics.update(
                {
                    "retrieval_recall_at_k": round(recall_k, 4),
                    "answer_correctness_token_overlap": correctness,
                    "faithfulness_context_overlap": faithfulness,
                    "citation_accuracy": citation_ok,
                }
            )
        else:
            q_metrics["refusal_passed"] = bool(resp.refused and len(resp.citations) == 0)

        per_question.append(q_metrics)

    n_total = len(items_and_responses)
    refusal_precision = refusal_tp / (refusal_tp + refusal_fp) if (refusal_tp + refusal_fp) else 0.0
    refusal_recall = refusal_tp / (refusal_tp + refusal_fn) if (refusal_tp + refusal_fn) else 0.0
    refusal_accuracy = (refusal_tp + refusal_tn) / n_total if n_total else 0.0

    summary = {
        "questions_total": n_total,
        "answerable_questions": len(answerable_recalls),
        "refusal_expected_questions": refusal_tp + refusal_fn,
        "retrieval_recall_at_k": round(float(np.mean(answerable_recalls)), 4) if answerable_recalls else 0.0,
        "answer_correctness_mean": round(float(np.mean(answerable_correctness)), 4) if answerable_correctness else 0.0,
        "faithfulness_groundedness_mean": round(float(np.mean(answerable_faithfulness)), 4) if answerable_faithfulness else 0.0,
        "citation_accuracy": round(float(np.mean(answerable_citation_acc)), 4) if answerable_citation_acc else 0.0,
        "refusal_quality": {
            "accuracy": round(refusal_accuracy, 4),
            "precision": round(refusal_precision, 4),
            "recall": round(refusal_recall, 4),
            "tp": refusal_tp,
            "fp": refusal_fp,
            "fn": refusal_fn,
            "tn": refusal_tn,
        },
        "avg_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
        "total_prompt_tokens": prompt_tokens_total,
        "total_completion_tokens": completion_tokens_total,
        "avg_tokens_per_request": round((prompt_tokens_total + completion_tokens_total) / n_total, 1) if n_total else 0.0,
        "estimated_cost_per_request_usd": 0.0,
    }
    return summary, per_question


def evaluate_chatbot(
    questions_path: Path,
    outputs_dir: Path,
    kb_dir: Path = KB_DIR,
    bot: EnterpriseRAGChatbot | None = None,
) -> dict[str, Any]:
    """Run evaluation over answerable, unanswerable, restricted, and injection questions."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    rag_bot = bot or EnterpriseRAGChatbot(kb_dir=kb_dir, config=RagConfig())
    rag_bot.index_knowledge_base()

    items = [json.loads(line) for line in questions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    collected: list[tuple[dict[str, Any], list[str], ChatResponse]] = []

    for item in items:
        user = UserContext(user_id=f"eval_{item['role']}", role=item["role"])
        retrieved_pairs = rag_bot.retrieve_with_scores(item["question"], user)
        retrieved_doc_ids = list(dict.fromkeys(ch.doc_id for ch, _ in retrieved_pairs))
        resp = rag_bot.answer(item["question"], user)
        collected.append((item, retrieved_doc_ids, resp))

    summary, per_question = score_rag_predictions(collected)
    (outputs_dir / "eval_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (outputs_dir / "per_question_results.json").write_text(json.dumps(per_question, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Enterprise Knowledge RAG Chatbot.")
    parser.add_argument("--questions", type=Path, default=EVAL_QUESTIONS_PATH)
    parser.add_argument("--kb-dir", type=Path, default=KB_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = evaluate_chatbot(
        questions_path=args.questions,
        outputs_dir=args.outputs_dir,
        kb_dir=args.kb_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
