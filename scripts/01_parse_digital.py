"""Parse the selectable-text PDFs with Docling (no OCR): layout, tables, figures.

    uv run python scripts/01_parse_digital.py

Output:
    data/chunks/docling_chunks.jsonl                  text + table chunk records
    data/ocr_out/<doc-stem>/figures/pNNNN_<i>.png     picture crops
    data/ocr_out/<doc-stem>/figures/manifest.jsonl    one line per crop (for captioning)

Figure captioning is deliberately NOT done here — captioning.py handles crops
from both parse paths in one resume-safe pass (needs GEMINI_API_KEY).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag import config
from src.rag.ingestion.records import ChunkRecord, make_chunk_id, write_records

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
MIN_FIGURE_PIXELS = 120 * 120
OUT_PATH = config.DATA_DIR / "chunks" / "docling_chunks.jsonl"


def build_converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.do_ocr = False  # selectable text only
    options.do_table_structure = True
    options.table_structure_options.do_cell_matching = True
    options.generate_picture_images = True
    options.images_scale = 2.0
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def _pages(item) -> list[int]:
    return sorted({int(p.page_no) for p in getattr(item, "prov", []) if getattr(p, "page_no", None)})


def text_chunks(document, doc_name: str, meta: dict, tokenizer) -> list[ChunkRecord]:
    from docling.chunking import HybridChunker

    chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)
    records = []
    for chunk in chunker.chunk(document):
        text = " ".join((chunk.text or "").split())
        if len(text) < 15:
            continue
        pages = sorted({p for it in getattr(chunk.meta, "doc_items", []) for p in _pages(it)})
        page_no = pages[0] if pages else 1
        headings = list(getattr(chunk.meta, "headings", []) or [])
        records.append(ChunkRecord(
            chunk_id=make_chunk_id(doc_name, page_no, text),
            doc_name=doc_name,
            doc_title=meta["title"],
            page_no=page_no,
            pages=pages or [1],
            section=" > ".join(headings),
            content_type="text",
            language=meta["language"],
            text=text,
            embed_text=chunker.contextualize(chunk),
            source_path=str(config.CORPUS_DIR / doc_name),
        ))
    return records


def table_chunks(document, doc_name: str, meta: dict) -> list[ChunkRecord]:
    records = []
    for table in getattr(document, "tables", []):
        md = (table.export_to_markdown(doc=document) or "").strip()
        if not md:
            continue
        pages = _pages(table)
        page_no = pages[0] if pages else 1
        records.append(ChunkRecord(
            chunk_id=make_chunk_id(doc_name, page_no, md),
            doc_name=doc_name,
            doc_title=meta["title"],
            page_no=page_no,
            pages=pages or [1],
            section="",
            content_type="table",
            language=meta["language"],
            text=md,
            source_path=str(config.CORPUS_DIR / doc_name),
        ))
    return records


def export_figures(document, doc_name: str) -> int:
    fig_dir = config.OCR_OUT_DIR / Path(doc_name).stem / "figures"
    manifest = fig_dir / "manifest.jsonl"
    count = 0
    for i, picture in enumerate(getattr(document, "pictures", [])):
        image = picture.get_image(document)
        if image is None or image.width * image.height < MIN_FIGURE_PIXELS:
            continue
        pages = _pages(picture)
        page_no = pages[0] if pages else 1
        fig_dir.mkdir(parents=True, exist_ok=True)
        crop_path = fig_dir / f"p{page_no:04d}_{i}.png"
        image.save(crop_path)
        with manifest.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "doc_name": doc_name,
                "page_no": page_no,
                "crop_path": str(crop_path.relative_to(config.ROOT)),
                "bbox": None,
                "label": "picture",
            }, ensure_ascii=False) + "\n")
        count += 1
    return count


def main() -> None:
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

    tokenizer = HuggingFaceTokenizer.from_pretrained(
        model_name=config.EMBEDDING_MODEL, max_tokens=config.CHUNK_MAX_TOKENS
    )
    converter = build_converter()
    digital = {d: m for d, m in config.DOC_ROUTING.items() if m["path"] == "docling"}
    all_records: list[ChunkRecord] = []

    for doc_name, meta in digital.items():
        # Fresh figure manifest per run (records file is rewritten wholesale anyway).
        manifest = config.OCR_OUT_DIR / Path(doc_name).stem / "figures" / "manifest.jsonl"
        manifest.unlink(missing_ok=True)
        logging.info("Docling: converting %s", doc_name)
        document = converter.convert(source=config.CORPUS_DIR / doc_name).document
        recs = text_chunks(document, doc_name, meta, tokenizer)
        tabs = table_chunks(document, doc_name, meta)
        figs = export_figures(document, doc_name)
        logging.info("%s -> %d text, %d table chunks, %d figures", doc_name, len(recs), len(tabs), figs)
        all_records.extend(recs + tabs)

    write_records(all_records, OUT_PATH)
    logging.info("Wrote %d records to %s", len(all_records), OUT_PATH)


if __name__ == "__main__":
    main()
