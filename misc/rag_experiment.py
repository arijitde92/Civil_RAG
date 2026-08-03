"""Small Docling + FAISS RAG experiment for the repository's ``corpus`` directory.

The index contains Docling hybrid text chunks, a separate Markdown representation
of every detected table, and (optionally) OpenAI vision descriptions for pictures.
The embedding model and vector index are entirely local once downloaded.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import shutil
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

import faiss
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "AkshitaS/bhasha-embed-v0"
DEFAULT_OPENAI_MODEL = "gpt-5.6-luna"
SUPPORTED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "corpus"
DEFAULT_INDEX_DIR = Path(__file__).resolve().parent / "rag_index"


@dataclass
class Chunk:
    """A serialisable payload stored beside the FAISS row with the same position."""

    text: str
    source: str
    kind: str
    page_numbers: list[int]
    headings: list[str]
    reference: str | None = None


def _pages(item: Any) -> list[int]:
    """Read page provenance without relying on a particular Docling item subclass."""
    return sorted({int(p.page_no) for p in getattr(item, "prov", []) if getattr(p, "page_no", None)})


def _safe_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def build_converter(describe_images: bool):
    """Create a PDF converter configured for English + Hindi OCR and table recovery."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.do_ocr = True
    options.do_table_structure = True
    options.table_structure_options.do_cell_matching = True
    # Do not use Docling's automatic OCR choice here: the current RapidOCR
    # fallback only supports English/Chinese. EasyOCR supports both Devanagari
    # Hindi and English in one pass, which is required by this corpus.
    options.ocr_options = EasyOcrOptions(lang=["hi", "en"])
    options.generate_picture_images = describe_images
    options.images_scale = 1.5
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def _chunk_document(document: Any, source: Path, tokenizer: Any) -> list[Chunk]:
    from docling.chunking import HybridChunker

    chunks: list[Chunk] = []
    chunker = HybridChunker(tokenizer=tokenizer)
    for item in chunker.chunk(document):
        text = _safe_text(item.text)
        if not text:
            continue
        doc_items = list(getattr(item.meta, "doc_items", []))
        pages = sorted({page for doc_item in doc_items for page in _pages(doc_item)})
        chunks.append(
            Chunk(
                text=text,
                source=str(source),
                kind="text",
                page_numbers=pages,
                headings=list(getattr(item.meta, "headings", []) or []),
            )
        )
    return chunks


def _table_chunks(document: Any, source: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for table in getattr(document, "tables", []):
        markdown = _safe_text(table.export_to_markdown(doc=document))
        if markdown:
            chunks.append(
                Chunk(
                    text=f"Table from {source.name}:\n{markdown}",
                    source=str(source),
                    kind="table",
                    page_numbers=_pages(table),
                    headings=[],
                    reference=str(table.get_ref().cref),
                )
            )
    return chunks


def _describe_image(image: Any, model: str) -> str:
    """Return a compact retrieval-friendly vision description using the Responses API."""
    from openai import OpenAI

    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    response = OpenAI().responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "Describe this document figure for retrieval. Transcribe any "
                            "English or Hindi text, state its purpose, and include important "
                            "labels, values, relationships, or table-like structure. Be concise."
                        ),
                    },
                    {"type": "input_image", "image_url": f"data:image/png;base64,{encoded}"},
                ],
            }
        ],
    )
    return _safe_text(response.output_text)


def _picture_chunks(document: Any, source: Path, model: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for picture in getattr(document, "pictures", []):
        image = picture.get_image(document)
        if image is None:
            continue
        try:
            description = _describe_image(image, model)
        except Exception as exc:  # keep a long corpus run useful if a call fails
            logging.warning("Could not describe %s picture %s: %s", source.name, picture.get_ref().cref, exc)
            continue
        if description:
            chunks.append(
                Chunk(
                    text=f"Figure from {source.name}: {description}",
                    source=str(source),
                    kind="image_description",
                    page_numbers=_pages(picture),
                    headings=[],
                    reference=str(picture.get_ref().cref),
                )
            )
    return chunks


def iter_files(corpus_dir: Path) -> Iterable[Path]:
    if corpus_dir.is_file():
        if corpus_dir.suffix.lower() in SUPPORTED_SUFFIXES:
            yield corpus_dir.resolve()
        return
    for path in sorted(corpus_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path.resolve()


def build_index(args: argparse.Namespace) -> None:
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from transformers import AutoTokenizer

    if not args.corpus.exists():
        raise FileNotFoundError(f"Corpus directory does not exist: {args.corpus}")
    files = list(iter_files(args.corpus))
    if not files:
        raise FileNotFoundError(f"No supported PDF/image files found under: {args.corpus}")

    hf_token = os.getenv("HF_TOKEN")
    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(args.embedding_model, token=hf_token)
    )
    converter = build_converter(args.describe_images)
    all_chunks: list[Chunk] = []

    for source in files:
        logging.info("Converting %s", source.relative_to(ROOT))
        try:
            document = converter.convert(source=source).document
            all_chunks.extend(_chunk_document(document, source, tokenizer))
            all_chunks.extend(_table_chunks(document, source))
            if args.describe_images:
                all_chunks.extend(_picture_chunks(document, source, args.openai_model))
        except Exception:
            logging.exception("Skipping unreadable document: %s", source)

    if not all_chunks:
        raise RuntimeError("Docling did not produce any indexable chunks.")

    logging.info("Loading local embedding model: %s", args.embedding_model)
    model = SentenceTransformer(args.embedding_model, token=hf_token, trust_remote_code=args.trust_remote_code)
    vectors = model.encode(
        [chunk.text for chunk in all_chunks],
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])  # cosine similarity after normalisation
    index.add(vectors)

    if args.index_dir.exists():
        shutil.rmtree(args.index_dir)
    args.index_dir.mkdir(parents=True)
    faiss.write_index(index, str(args.index_dir / "index.faiss"))
    (args.index_dir / "chunks.json").write_text(
        json.dumps([asdict(chunk) for chunk in all_chunks], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.index_dir / "manifest.json").write_text(
        json.dumps(
            {
                "embedding_model": args.embedding_model,
                "chunk_count": len(all_chunks),
                "vector_dimension": int(vectors.shape[1]),
                "described_images": args.describe_images,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    kinds = {kind: sum(c.kind == kind for c in all_chunks) for kind in sorted({c.kind for c in all_chunks})}
    print(f"Indexed {len(all_chunks)} chunks from {len(files)} files at {args.index_dir}")
    print("Chunk types:", ", ".join(f"{kind}={count}" for kind, count in kinds.items()))


def load_index(index_dir: Path) -> tuple[Any, list[Chunk], str]:
    manifest_path = index_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Index not found at {index_dir}. Run the 'index' command first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    chunks = [Chunk(**row) for row in json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))]
    return faiss.read_index(str(index_dir / "index.faiss")), chunks, manifest["embedding_model"]


def retrieve(args: argparse.Namespace) -> list[tuple[float, Chunk]]:
    index, chunks, model_name = load_index(args.index_dir)
    # Index creation necessarily downloaded this exact model, so retrieval can
    # remain local even when the machine subsequently has no network access.
    model = SentenceTransformer(
        model_name,
        token=os.getenv("HF_TOKEN"),
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
    )
    vector = model.encode([args.question], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    scores, ids = index.search(vector, min(args.top_k, len(chunks)))
    return [(float(score), chunks[idx]) for score, idx in zip(scores[0], ids[0]) if idx >= 0]


def answer_with_openai(question: str, results: list[tuple[float, Chunk]], model: str) -> str:
    from openai import OpenAI

    context = "\n\n".join(
        f"[Source: {Path(chunk.source).name}; pages: {chunk.page_numbers or ['unknown']}; type: {chunk.kind}]\n{chunk.text}"
        for _, chunk in results
    )
    response = OpenAI().responses.create(
        model=model,
        input=(
            "Answer only from the supplied document excerpts. If they do not support an answer, say so. "
            "Answer in the language of the question when practical and cite source filenames and pages.\n\n"
            f"Question: {question}\n\nExcerpts:\n{context}"
        ),
    )
    return response.output_text


def query_index(args: argparse.Namespace) -> None:
    results = retrieve(args)
    print(f"\nTop {len(results)} retrieval results for: {args.question}\n")
    for rank, (score, chunk) in enumerate(results, start=1):
        print(f"[{rank}] score={score:.4f} | {Path(chunk.source).name} | pages={chunk.page_numbers or 'unknown'} | {chunk.kind}")
        print(f"    {chunk.text[:args.preview_chars]}{'...' if len(chunk.text) > args.preview_chars else ''}\n")
    if args.answer:
        print("Answer:\n" + answer_with_openai(args.question, results, args.openai_model))


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR, help="Directory holding FAISS + metadata.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Only set for models that explicitly require it.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Process corpus with Docling and build the local FAISS index.")
    index_parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    index_parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    index_parser.add_argument("--batch-size", type=int, default=16)
    index_parser.add_argument("--describe-images", action="store_true", help="Use OpenAI vision for detected PDF figures (costs API usage).")
    index_parser.add_argument("--openai-model", default=DEFAULT_OPENAI_MODEL)
    add_common_arguments(index_parser)

    query_parser = subparsers.add_parser("query", help="Print local FAISS retrieval results.")
    query_parser.add_argument("question")
    query_parser.add_argument("--top-k", type=int, default=5)
    query_parser.add_argument("--preview-chars", type=int, default=700)
    query_parser.add_argument("--answer", action="store_true", help="Generate an optional grounded answer using OpenAI.")
    query_parser.add_argument("--openai-model", default=DEFAULT_OPENAI_MODEL)
    add_common_arguments(query_parser)
    return parser.parse_args()


def main() -> None:
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    if args.command == "index":
        build_index(args)
    else:
        query_index(args)


if __name__ == "__main__":
    main()
