"""Unified chunk record shared by every ingestion path."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_name: str          # corpus filename (citation display name)
    doc_title: str
    page_no: int           # first page of the chunk (citation page)
    pages: list[int]       # all pages the chunk spans
    section: str           # heading breadcrumb ("" when unknown)
    content_type: str      # text | table | figure_caption
    language: str          # en | hi
    text: str              # display/FTS text
    embed_text: str = ""   # heading-contextualized text for embedding ("" -> use text)
    source_path: str = ""
    extra: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def make_chunk_id(doc_name: str, page_no: int, text: str) -> str:
    digest = hashlib.sha1(f"{doc_name}|{page_no}|{text}".encode()).hexdigest()[:12]
    return f"{Path(doc_name).stem}:p{page_no:04d}:{digest}"


def write_records(records: list[ChunkRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.to_json() + "\n")


def read_records(path: Path) -> list[ChunkRecord]:
    records = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(ChunkRecord(**json.loads(line)))
    return records
