"""Merge all chunk sources, build the LanceDB index, and smoke-test retrieval.

    uv run python scripts/03_build_index.py [--skip-captions]

Inputs: data/chunks/docling_chunks.jsonl (from 01), data/ocr_out/** (from 02).
Output: data/chunks/chunks.jsonl + data/lancedb/ (committed artifacts).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag import config
from src.rag.ingestion.chunking import chunk_all_ocr_docs
from src.rag.ingestion.indexing import build_table, get_embedder, open_table
from src.rag.ingestion.records import read_records, write_records

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

SMOKE_QUERIES = [
    ("en", "What is the time limit for the contractor to submit a final bill?"),
    ("hi", "प्रधानमंत्री ग्राम सड़क योजना के अंतर्गत सड़क निर्माण"),
    ("hi_latn", "column shear force kaise nikalte hain"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-captions", action="store_true",
                        help="index without figure captions (no GEMINI_API_KEY needed)")
    args = parser.parse_args()

    records = []
    docling_path = config.DATA_DIR / "chunks" / "docling_chunks.jsonl"
    if docling_path.exists():
        docling_records = read_records(docling_path)
        logging.info("Loaded %d Docling chunks", len(docling_records))
        records.extend(docling_records)
    else:
        logging.warning("%s missing — run 01_parse_digital.py first", docling_path)

    records.extend(chunk_all_ocr_docs())

    if args.skip_captions:
        logging.warning("Skipping figure captions (--skip-captions)")
    else:
        from src.rag.ingestion.captioning import caption_all
        try:
            captions = caption_all()
            logging.info("Added %d figure-caption chunks", len(captions))
            records.extend(captions)
        except RuntimeError as exc:
            # Do NOT silently continue: an index built without figure captions
            # looks identical to a good one (smoke tests still pass) but has no
            # figure content at all. Make the operator choose explicitly.
            raise SystemExit(
                f"Captioning failed: {exc}\n"
                "Fix the cause and rerun (captions cache, so it resumes), or pass "
                "--skip-captions to build a deliberately caption-less index."
            ) from exc

    seen, unique = set(), []
    for rec in records:
        if rec.chunk_id not in seen:
            seen.add(rec.chunk_id)
            unique.append(rec)
    if not unique:
        raise SystemExit("No chunks produced — nothing to index.")
    write_records(unique, config.CHUNKS_PATH)
    logging.info("Wrote %d unique chunks to %s", len(unique), config.CHUNKS_PATH)

    build_table(unique)

    # --- Smoke test: hybrid search must return hits for all three language modes.
    table = open_table()
    embedder = get_embedder()
    failures = 0
    for lang, query in SMOKE_QUERIES:
        vec = embedder.encode([query], normalize_embeddings=True)[0].tolist()
        hits = (table.search(query_type="hybrid").vector(vec).text(query)
                .limit(5).to_list())
        if hits:
            top = hits[0]
            logging.info("SMOKE [%s] OK — top hit %s p.%s", lang, top["doc_name"], top["page_no"])
        else:
            logging.error("SMOKE [%s] FAILED — no hits for: %s", lang, query)
            failures += 1
    if failures:
        raise SystemExit(f"{failures} smoke queries returned no hits")
    logging.info("Index build complete.")


if __name__ == "__main__":
    main()
