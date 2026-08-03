"""Chunk the PP-StructureV3 per-page markdown into unified records.

The Docling path chunks during parsing (01_parse_digital.py); this module covers
the OCR path: heading-aware packing to a token budget, tables kept whole and
split by row groups (header repeated) only when they exceed the embedder's
512-token window.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from src.rag import config
from src.rag.ingestion.records import ChunkRecord, make_chunk_id

_TABLE_RE = re.compile(r"<table.*?</table>", re.DOTALL | re.IGNORECASE)
_IMG_TAG_RE = re.compile(r"<img[^>]*>|<div[^>]*>|</div>", re.IGNORECASE)
_HEADING_RE = re.compile(r"^#{1,6}\s+(.*)")
_ROW_RE = re.compile(r"<tr.*?</tr>", re.DOTALL | re.IGNORECASE)

_tokenizer = None


def _count_tokens(text: str) -> int:
    global _tokenizer
    if _tokenizer is None:
        from transformers import AutoTokenizer
        _tokenizer = AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL, token=config.HF_TOKEN or None)
    return len(_tokenizer.encode(text, add_special_tokens=False))


def _split_table(table_html: str, budget: int) -> list[str]:
    """Split an oversized HTML table into row groups, repeating the header row."""
    rows = _ROW_RE.findall(table_html)
    if len(rows) < 3:
        return [table_html]
    header, body = rows[0], rows[1:]
    header_tokens = _count_tokens(header)
    parts, current, current_tokens = [], [], header_tokens
    for row in body:
        row_tokens = _count_tokens(row)
        if current and current_tokens + row_tokens > budget:
            parts.append("<table>" + header + "".join(current) + "</table>")
            current, current_tokens = [], header_tokens
        current.append(row)
        current_tokens += row_tokens
    if current:
        parts.append("<table>" + header + "".join(current) + "</table>")
    return parts


def _page_blocks(md_text: str) -> list[tuple[str, str]]:
    """Return ordered (kind, text) blocks: kind in {'heading','text','table'}."""
    blocks: list[tuple[str, str]] = []
    cursor = 0
    for match in _TABLE_RE.finditer(md_text):
        before = md_text[cursor:match.start()]
        blocks.extend(_text_blocks(before))
        blocks.append(("table", match.group(0)))
        cursor = match.end()
    blocks.extend(_text_blocks(md_text[cursor:]))
    return blocks


def _text_blocks(segment: str) -> list[tuple[str, str]]:
    segment = _IMG_TAG_RE.sub("", segment)
    blocks: list[tuple[str, str]] = []
    for para in re.split(r"\n\s*\n", segment):
        para = para.strip()
        if not para:
            continue
        m = _HEADING_RE.match(para)
        if m:
            blocks.append(("heading", m.group(1).strip()))
        else:
            blocks.append(("text", " ".join(para.split())))
    return blocks


def chunk_ocr_doc(doc_stem: str, doc_name: str, meta: dict) -> list[ChunkRecord]:
    out_dir = config.OCR_OUT_DIR / doc_stem
    pages = sorted(out_dir.glob("p[0-9][0-9][0-9][0-9].md"))
    records: list[ChunkRecord] = []
    section = ""
    packed: list[str] = []
    packed_tokens = 0
    packed_page = 1
    packed_section = ""

    def flush():
        nonlocal packed, packed_tokens
        text = "\n".join(packed).strip()
        if len(text) >= 25:
            embed_text = f"{packed_section}\n{text}" if packed_section else text
            records.append(ChunkRecord(
                chunk_id=make_chunk_id(doc_name, packed_page, text),
                doc_name=doc_name,
                doc_title=meta["title"],
                page_no=packed_page,
                pages=[packed_page],
                section=packed_section,
                content_type="text",
                language=meta["language"],
                text=text,
                embed_text=embed_text,
                source_path=str(out_dir),
            ))
        packed, packed_tokens = [], 0

    for page_md in pages:
        page_no = int(page_md.stem[1:])
        for kind, block in _page_blocks(page_md.read_text(encoding="utf-8")):
            if kind == "heading":
                flush()
                section = block
                packed_page, packed_section = page_no, section
            elif kind == "table":
                flush()
                for part in _split_table(block, config.CHUNK_MAX_TOKENS - 40):
                    prefix = f"Table from {meta['title']}, page {page_no}"
                    if section:
                        prefix += f", section: {section}"
                    text = f"{prefix}\n{part}"
                    records.append(ChunkRecord(
                        chunk_id=make_chunk_id(doc_name, page_no, text),
                        doc_name=doc_name,
                        doc_title=meta["title"],
                        page_no=page_no,
                        pages=[page_no],
                        section=section,
                        content_type="table",
                        language=meta["language"],
                        text=text,
                        source_path=str(out_dir),
                    ))
            else:
                block_tokens = _count_tokens(block)
                if not packed:
                    packed_page, packed_section = page_no, section
                if packed_tokens + block_tokens > config.OCR_CHUNK_TOKENS and packed:
                    overlap = packed[-1] if _count_tokens(packed[-1]) <= config.OCR_CHUNK_OVERLAP else ""
                    flush()
                    if overlap:
                        packed, packed_tokens = [overlap], _count_tokens(overlap)
                    packed_page, packed_section = page_no, section
                packed.append(block)
                packed_tokens += block_tokens
    flush()
    return records


def chunk_all_ocr_docs() -> list[ChunkRecord]:
    records: list[ChunkRecord] = []
    sources = {**{d: m for d, m in config.DOC_ROUTING.items() if m["path"] == "ppstructure"},
               **{n: m for n, m in config.STANDALONE_IMAGES.items() if not m.get("caption_only")}}
    for doc_name, meta in sources.items():
        stem = Path(doc_name).stem
        if not (config.OCR_OUT_DIR / stem).exists():
            logging.warning("No OCR output for %s — skipping (run 02_ocr_scanned.py)", doc_name)
            continue
        recs = chunk_ocr_doc(stem, doc_name, meta)
        logging.info("%s -> %d chunks", doc_name, len(recs))
        records.extend(recs)
    return records
