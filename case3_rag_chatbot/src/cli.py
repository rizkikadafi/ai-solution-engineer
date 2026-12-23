"""CLI interface for Case 3: Enterprise Knowledge Chatbot."""

import argparse
from pathlib import Path
from case3_rag_chatbot.src.config import KB_DIR
from case3_rag_chatbot.src.rag import EnterpriseRAGChatbot
from case3_rag_chatbot.src.schemas import UserContext


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query the Enterprise Knowledge RAG Chatbot.")
    parser.add_argument("--role", type=str, default="employee", help="User role (employee|finance|hr_admin)")
    parser.add_argument("--user-id", type=str, default="emp_001")
    parser.add_argument("--query", type=str, required=True, help="Question to ask the knowledge base.")
    parser.add_argument("--kb-dir", type=Path, default=KB_DIR)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    bot = EnterpriseRAGChatbot(kb_dir=args.kb_dir)
    bot.index_knowledge_base()
    response = bot.answer(query=args.query, user=UserContext(user_id=args.user_id, role=args.role))
    rendered = response.model_dump_json(indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
