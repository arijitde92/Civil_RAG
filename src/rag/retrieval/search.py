"""Hybrid retrieval: LanceDB (vector + ICU FTS, RRF fusion) -> cross-encoder rerank.

LanceDB fuses the two candidate lists; the final ordering and the scores used by
the confidence gate come from our own bge-reranker-v2-m3 instance so raw scores
stay accessible.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache

import numpy as np

from src.rag import config
from src.rag.ingestion.indexing import get_embedder, open_table


@lru_cache(maxsize=1)
def _embedder():
    return get_embedder()


@lru_cache(maxsize=1)
def _reranker():
    import torch
    from sentence_transformers import CrossEncoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
    return CrossEncoder(
        config.RERANKER_MODEL, max_length=512, device=device, model_kwargs=kwargs,
    )


@lru_cache(maxsize=1)
def _table():
    return open_table()


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def retrieve(query: str, language: str) -> list[dict]:
    """Return TOP_K_FINAL chunks, each with rerank_score (sigmoid) and cosine_sim."""
    query_vec = _embedder().encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]

    use_hybrid = not (config.HINDI_VECTOR_ONLY and language in ("hi", "mixed"))
    if use_hybrid:
        builder = (_table().search(query_type="hybrid")
                   .vector(query_vec.tolist()).text(query))
    else:
        builder = _table().search(query_vec.tolist())
    candidates = builder.limit(config.TOP_K_RETRIEVE).to_list()
    if not candidates:
        return []

    pairs = [(query, c["text"]) for c in candidates]
    raw_scores = _reranker().predict(pairs)
    for cand, raw in zip(candidates, raw_scores):
        cand["rerank_score"] = _sigmoid(float(raw))
        vec = np.asarray(cand["vector"], dtype=np.float32)
        cand["cosine_sim"] = float(np.dot(query_vec, vec))

    candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
    top = candidates[: config.TOP_K_FINAL]
    return [{
        "chunk_id": c["chunk_id"],
        "doc_name": c["doc_name"],
        "doc_title": c["doc_title"],
        "page_no": c["page_no"],
        "pages": json.loads(c["pages"]) if isinstance(c.get("pages"), str) else c.get("pages", []),
        "section": c["section"],
        "content_type": c["content_type"],
        "language": c["language"],
        "text": c["text"],
        "rerank_score": c["rerank_score"],
        "cosine_sim": c["cosine_sim"],
    } for c in top]
