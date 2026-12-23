"""Role-based document access control enforced prior to retrieval/generation."""

from case3_rag_chatbot.src.config import RagConfig
from case3_rag_chatbot.src.schemas import DocumentChunk, UserContext


def is_chunk_authorized(
    chunk: DocumentChunk,
    user: UserContext,
    valid_roles: frozenset[str] | None = None,
) -> bool:
    """Return True only if caller role is valid and explicitly permitted on the chunk."""
    allowed = valid_roles if valid_roles is not None else RagConfig().valid_roles
    if user.role not in allowed:
        return False
    return user.role in chunk.allowed_roles


def filter_authorized_chunks(
    chunks: list[DocumentChunk],
    user: UserContext,
    valid_roles: frozenset[str] | None = None,
) -> list[DocumentChunk]:
    """Fail-closed RBAC filter enforced before similarity ranking or LLM prompting."""
    allowed = valid_roles if valid_roles is not None else RagConfig().valid_roles
    if user.role not in allowed:
        return []
    return [chunk for chunk in chunks if is_chunk_authorized(chunk, user, valid_roles=allowed)]
