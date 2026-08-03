"""Generate the golden QA dataset for Ragas evaluation.

    uv run python scripts/06_gen_golden_dataset.py [--target 64]

Procedure (documented in README):
  1. Stratified-sample chunks from data/chunks/chunks.jsonl — proportional per
     document (min 6 each), always including table and figure-caption chunks.
  2. Qwen3-32B writes one QA pair strictly answerable from each chunk; question
     language round-robins over en / hi / hi_latn / mixed.
  3. Human pass: skim data/datasets/golden_qa.jsonl, fix or delete weak items
     (keep >= 50).

Output: data/datasets/golden_qa.jsonl
        {id, question, language, reference, source_doc, source_pages, source_chunk_ids}
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langchain_core.messages import HumanMessage, SystemMessage

from src.rag import config
from src.rag.ingestion.records import read_records
from src.rag.llm import get_dataset_gen_llm, strip_thinking

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
random.seed(42)

LANG_CYCLE = ["en", "hi", "hi_latn", "mixed"]
LANG_INSTRUCTIONS = {
    "en": "Write the question in English.",
    "hi": "Write the question in Hindi (Devanagari script).",
    "hi_latn": "Write the question in Romanized Hindi (Hindi in Latin letters, e.g. 'iska rate kya hai').",
    "mixed": "Write the question mixing Hindi (Devanagari) and English in one sentence.",
}

QA_SYSTEM = """You create evaluation data for a RAG system over Indian construction documents.

Given one document excerpt, write ONE question that:
- is realistic for a construction engineer or contractor,
- is answerable STRICTLY and COMPLETELY from the excerpt alone,
- targets a specific fact (a rate, clause rule, dimension, requirement, or figure content).

And write the reference answer:
- fully correct per the excerpt, concise,
- in English regardless of question language,
- ending with the citation [{doc_name}, p. {page_no}].

{language_instruction}

Respond ONLY with JSON: {{"question": "...", "reference": "..."}}"""


def sample_chunks(target: int) -> list:
    records = read_records(config.CHUNKS_PATH)
    usable = [r for r in records if len(r.text) > 120]
    by_doc = defaultdict(list)
    for rec in usable:
        by_doc[rec.doc_name].append(rec)

    total = sum(len(v) for v in by_doc.values())
    picked = []
    for doc_name, doc_records in by_doc.items():
        share = max(6, round(target * len(doc_records) / total))
        # guarantee representation of tables and figure captions where they exist
        tables = [r for r in doc_records if r.content_type == "table"]
        figures = [r for r in doc_records if r.content_type == "figure_caption"]
        texts = [r for r in doc_records if r.content_type == "text"]
        selection = []
        if tables:
            selection += random.sample(tables, min(2, len(tables)))
        if figures:
            selection += random.sample(figures, min(1, len(figures)))
        remaining = max(0, share - len(selection))
        selection += random.sample(texts, min(remaining, len(texts)))
        picked += selection
    random.shuffle(picked)
    return picked[: target + 15]  # headroom for generation failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=64)
    args = parser.parse_args()

    chunks = sample_chunks(args.target)
    llm = get_dataset_gen_llm(temperature=0.4, max_tokens=600)
    items = []
    for i, rec in enumerate(chunks):
        if len(items) >= args.target:
            break
        language = LANG_CYCLE[len(items) % len(LANG_CYCLE)]
        system = QA_SYSTEM.format(
            doc_name=rec.doc_name, page_no=rec.page_no,
            language_instruction=LANG_INSTRUCTIONS[language],
        )
        try:
            response = llm.invoke([
                SystemMessage(content=system),
                HumanMessage(content=f"Excerpt from {rec.doc_title}, page {rec.page_no}:\n\n{rec.text[:4000]}"),
            ])
            text = strip_thinking(response.content)
            data = json.loads(text[text.find("{"): text.rfind("}") + 1])
            question, reference = data["question"].strip(), data["reference"].strip()
            if not question or not reference:
                raise ValueError("empty question/reference")
        except Exception as exc:
            logging.warning("chunk %s failed: %s", rec.chunk_id, exc)
            continue
        items.append({
            "id": f"golden-{len(items):03d}",
            "question": question,
            "language": language,
            "reference": reference,
            "source_doc": rec.doc_name,
            "source_pages": rec.pages,
            "source_chunk_ids": [rec.chunk_id],
            "source_content_type": rec.content_type,
        })
        logging.info("[%d/%d] %s (%s): %s", len(items), args.target, rec.doc_name, language, question[:80])

    config.DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.DATASETS_DIR / "golden_qa.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    logging.info("Wrote %d QA items to %s — now do the human pass (fix/drop weak items, keep >=50)",
                 len(items), out)


if __name__ == "__main__":
    main()
