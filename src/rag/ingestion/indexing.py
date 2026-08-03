"""Embed chunk records with bhasha-embed-v0 and build the LanceDB table + FTS index."""

from __future__ import annotations

import json
import logging

import lancedb

from src.rag import config
from src.rag.ingestion.records import ChunkRecord

TABLE_NAME = "chunks"


def get_embedder():
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(config.EMBEDDING_MODEL, token=config.HF_TOKEN or None, device=device)


def build_table(records: list[ChunkRecord]) -> None:
    embedder = get_embedder()
    texts = [rec.embed_text or rec.text for rec in records]
    logging.info("Embedding %d chunks on %s", len(texts), embedder.device)
    vectors = embedder.encode(
        texts, batch_size=64, show_progress_bar=True,
        normalize_embeddings=True, convert_to_numpy=True,
    )

    rows = []
    for rec, vec in zip(records, vectors):
        rows.append({
            "vector": vec.tolist(),
            "chunk_id": rec.chunk_id,
            "doc_name": rec.doc_name,
            "doc_title": rec.doc_title,
            "page_no": rec.page_no,
            "pages": json.dumps(rec.pages),
            "section": rec.section,
            "content_type": rec.content_type,
            "language": rec.language,
            "text": rec.text,
        })

    db = lancedb.connect(str(config.LANCEDB_DIR))
    table = db.create_table(TABLE_NAME, rows, mode="overwrite")
    # Native FTS with ICU segmentation: handles Devanagari + Latin in one index.
    # No stemming (none exists for Hindi); ascii_folding for stray diacritics.
    table.create_fts_index(
        "text", base_tokenizer="icu", stem=False, ascii_folding=True, replace=True,
    )
    logging.info("LanceDB table '%s' built with %d rows at %s", TABLE_NAME, len(rows), config.LANCEDB_DIR)


def open_table():
    db = lancedb.connect(str(config.LANCEDB_DIR))
    return db.open_table(TABLE_NAME)
