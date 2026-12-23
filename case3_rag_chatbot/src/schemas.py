"""Typed schemas for Case 3 RBAC, citations, and chatbot responses."""

from pydantic import BaseModel, Field


class UserContext(BaseModel):
    """Caller identity and authorization role."""

    user_id: str
    role: str


class DocumentChunk(BaseModel):
    """Indexed knowledge-base chunk with access-control metadata."""

    doc_id: str
    title: str
    chunk_id: str
    text: str
    allowed_roles: list[str] = Field(default_factory=list)


class SourceCitation(BaseModel):
    """Supporting source reference attached to a chatbot answer."""

    doc_id: str
    title: str
    chunk_id: str
    excerpt: str


class ChatResponse(BaseModel):
    """Grounded chatbot response contract."""

    answer: str
    citations: list[SourceCitation] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: str | None = None
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
