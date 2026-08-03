"""Retrieval-confidence score per plans/guardrails.txt:
reranker score + embedding similarity + metadata consistency."""

from __future__ import annotations

from collections import Counter

from src.rag import config


def retrieval_confidence(chunks: list[dict]) -> float:
    if not chunks:
        return 0.0
    top3 = [c["rerank_score"] for c in chunks[:3]]
    rerank_part = sum(top3) / len(top3)
    embed_part = max(c["cosine_sim"] for c in chunks)
    doc_counts = Counter(c["doc_name"] for c in chunks)
    meta_part = doc_counts.most_common(1)[0][1] / len(chunks)
    return (
        config.CONF_W_RERANK * rerank_part
        + config.CONF_W_EMBED * embed_part
        + config.CONF_W_META * meta_part
    )
