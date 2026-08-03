"""Caption figure crops with Gemini Flash (OpenAI-compatible endpoint).

Reads every data/ocr_out/*/figures/manifest.jsonl produced by the two parse
paths, plus the standalone corpus/page-images files. Captions are cached next
to each crop as <crop>.caption.txt, so re-runs only hit the API for new crops.
"""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path

from src.rag import config
from src.rag.ingestion.records import ChunkRecord, make_chunk_id
from src.rag.llm import get_vision_client

CAPTION_PROMPT = (
    "You are captioning a figure from an Indian construction / civil-engineering "
    "document for a search index. Describe what the figure shows and its purpose; "
    "transcribe important labels, axis names, member names, dimensions and values. "
    "Transcribe any English or Hindi text faithfully. If it is actually a table or "
    "form, summarize its columns and notable entries. Be concise (under 150 words)."
)


def _caption_image(client, image_path: Path) -> str:
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    suffix = image_path.suffix.lstrip(".").lower().replace("jpg", "jpeg")
    response = client.chat.completions.create(
        model=config.VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": CAPTION_PROMPT},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/{suffix};base64,{encoded}"}},
            ],
        }],
        timeout=90,
    )
    return " ".join((response.choices[0].message.content or "").split())


def _iter_manifest_entries():
    for manifest in sorted(config.OCR_OUT_DIR.glob("*/figures/manifest.jsonl")):
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)
    # Standalone images are captioned whether OCR'd or caption-only.
    for img_name, meta in config.STANDALONE_IMAGES.items():
        yield {
            "doc_name": img_name,
            "page_no": 1,
            "crop_path": str((config.PAGE_IMAGES_DIR / img_name).relative_to(config.ROOT)),
            "standalone": True,
        }


def caption_all() -> list[ChunkRecord]:
    client = get_vision_client()
    records: list[ChunkRecord] = []
    seen: set[str] = set()
    for entry in _iter_manifest_entries():
        crop_path = config.ROOT / entry["crop_path"]
        if str(crop_path) in seen or not crop_path.exists():
            continue
        seen.add(str(crop_path))
        if entry.get("standalone"):
            cache_dir = config.OCR_OUT_DIR / "standalone_captions"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache = cache_dir / (crop_path.name + ".caption.txt")
        else:
            cache = crop_path.with_suffix(crop_path.suffix + ".caption.txt")
        if cache.exists():
            caption = cache.read_text(encoding="utf-8").strip()
        else:
            try:
                caption = _caption_image(client, crop_path)
            except Exception as exc:
                logging.warning("Caption failed for %s: %s", crop_path.name, exc)
                continue
            cache.write_text(caption, encoding="utf-8")
            logging.info("Captioned %s", crop_path.name)
        if not caption:
            continue

        doc_name = entry["doc_name"]
        if entry.get("standalone"):
            meta = config.STANDALONE_IMAGES[doc_name]
            doc_title, language = meta["title"], meta["language"]
        else:
            meta = config.DOC_ROUTING[doc_name]
            doc_title, language = meta["title"], meta["language"]
        page_no = int(entry["page_no"])
        text = f"Figure from {doc_title}, page {page_no}: {caption}"
        records.append(ChunkRecord(
            chunk_id=make_chunk_id(doc_name, page_no, text),
            doc_name=doc_name,
            doc_title=doc_title,
            page_no=page_no,
            pages=[page_no],
            section="",
            content_type="figure_caption",
            language=language,
            text=text,
            source_path=str(crop_path),
        ))
    return records
