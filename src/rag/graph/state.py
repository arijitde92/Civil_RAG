"""LangGraph state for the RAG pipeline."""

from __future__ import annotations

from langgraph.graph import MessagesState


class RAGState(MessagesState):
    summary: str                 # rolling conversation summary (memory)
    query: str                   # current user query
    language: str                # en | hi | hi_latn | mixed
    intent: str                  # related | not_related | prompt_injection
    intent_conf: float
    rewritten_query: str | None
    retrieval_attempts: int
    chunks: list[dict]
    retrieval_confidence: float
    draft: str                   # unverified answer (or INSUFFICIENT_EVIDENCE)
    regen_attempts: int
    grounded: bool
    citations_valid: bool
    relevant: bool
    verify_feedback: str         # problems fed back into a corrective regeneration
    final_answer: str
    confidence_badge: str        # High | Medium | Low
    sources: list[dict]
