"""Caption figure crops with Gemini Flash (OpenAI-compatible endpoint).

Reads every data/ocr_out/*/figures/manifest.jsonl produced by the two parse
paths, plus the standalone corpus/page-images files. Captions are cached next
to each crop as <crop>.caption.txt, so re-runs only hit the API for new crops.
"""

from __future__ import annotations

import base64
import json
import logging
import time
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


def _is_rate_limit(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 429 or "429" in str(exc)


def _caption_image(client, image_path: Path) -> str:
    """One captioning call, retrying through the free tier's per-minute cap.

    Without this the first 429 propagated to caption_all(), which logged a
    warning and moved on — so a rate-limited run produced *zero* captions while
    still exiting successfully. Rate limits are expected here, not exceptional.
    """
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    suffix = image_path.suffix.lstrip(".").lower().replace("jpg", "jpeg")
    delay = 60.0 / max(config.VISION_RPM, 1)
    last: Exception | None = None
    for attempt in range(config.VISION_MAX_RETRIES):
        try:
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
        except Exception as exc:
            last = exc
            if not _is_rate_limit(exc):
                raise
            wait = delay * (2 ** attempt)
            logging.info("Rate limited on %s — retrying in %.0fs (attempt %d/%d)",
                         image_path.name, wait, attempt + 1, config.VISION_MAX_RETRIES)
            time.sleep(wait)
    raise RuntimeError(f"rate limited after {config.VISION_MAX_RETRIES} attempts") from last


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
    captioned = failures = 0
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
                failures += 1
                continue
            cache.write_text(caption, encoding="utf-8")
            captioned += 1
            logging.info("Captioned %s (%d new)", crop_path.name, captioned)
            time.sleep(60.0 / max(config.VISION_RPM, 1))  # stay under the RPM cap
        if not caption:
            continue

        doc_name = entry["doc_name"]
        # Don't key off entry["standalone"]: _crop_figures writes manifest lines
        # for regions detected *inside* a standalone page-image too, and those
        # carry the image filename as doc_name with no standalone flag — which
        # used to raise KeyError against DOC_ROUTING and abort the whole run.
        meta = config.DOC_ROUTING.get(doc_name) or config.STANDALONE_IMAGES.get(doc_name)
        if meta is None:
            logging.warning("Unknown doc_name %r in figure manifest — skipping", doc_name)
            continue
        doc_title, language = meta["title"], meta["language"]
        page_no = int(entry["page_no"])
        # Deliberately NOT prefixed with doc_title/page. That boilerplate repeated
        # across every caption made all 185 of them match any query naming the
        # document (both ICU-FTS and the reranker), crowding real text chunks out
        # of the top-k — e.g. "minimum grade of concrete per IS 13920" retrieved
        # five captions and missed the clause that answers it. doc_title and
        # page_no are already indexed as their own columns and are what the
        # citation/context header renders from.
        text = f"Figure: {caption}"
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
    logging.info("Captioning: %d records (%d newly captioned, %d failed)",
                 len(records), captioned, failures)
    if failures and not records:
        # Every crop failed (typically an exhausted quota). Returning [] here
        # would let 03_build_index.py build a caption-less index and still exit
        # 0 — the failure mode that produced an index with no figure content.
        raise RuntimeError(
            f"all {failures} figure captions failed — check GEMINI_API_KEY quota "
            "(free tier is per-model, per-day); rerun to resume from the cache"
        )
    return records
