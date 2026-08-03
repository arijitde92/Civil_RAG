"""OCR the scanned corpus PDFs with PaddleOCR PP-StructureV3.

Runs inside the isolated OCR env:
    uv run --project envs/ocr python scripts/02_ocr_scanned.py --all [--device gpu]

Per document, pages are rendered with pypdfium2 and processed one at a time so
an 824-page PDF never sits in RAM. Output per page (resume-safe — pages with an
existing .md are skipped):
    data/ocr_out/<doc-stem>/pNNNN.md      layout-ordered markdown (incl. tables)
    data/ocr_out/<doc-stem>/pNNNN.json    full PP-StructureV3 result
    data/ocr_out/<doc-stem>/figures/pNNNN_<i>.png   crops of image-labeled regions
    data/ocr_out/<doc-stem>/figures/manifest.jsonl  one line per crop

With --all, each document runs in its own subprocess to bound memory.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.config import (  # noqa: E402  (stdlib+dotenv only; safe in OCR env)
    CORPUS_DIR,
    DOC_ROUTING,
    OCR_OUT_DIR,
    PAGE_IMAGES_DIR,
    STANDALONE_IMAGES,
)

RENDER_DPI = 200  # dense BSR/SP16 tables need the resolution
FIGURE_LABELS = {"image", "chart"}
MIN_FIGURE_PIXELS = 120 * 120  # skip specks/logos


def build_pipeline(rec_model: str, device: str):
    from paddleocr import PPStructureV3

    return PPStructureV3(
        device=device,
        layout_detection_model_name="PP-DocLayout-L",
        text_recognition_model_name=rec_model,
        use_table_recognition=True,
        use_formula_recognition=False,
        use_seal_recognition=False,
        use_chart_recognition=False,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


def _canonical_save(res, out_dir: Path, stem: str) -> None:
    """save_to_* derive filenames from the input file; normalize to pNNNN.md/json."""
    with tempfile.TemporaryDirectory() as td:
        res.save_to_markdown(save_path=td)
        res.save_to_json(save_path=td)
        for produced in Path(td).iterdir():
            if produced.suffix == ".md":
                shutil.move(str(produced), out_dir / f"{stem}.md")
            elif produced.suffix == ".json":
                shutil.move(str(produced), out_dir / f"{stem}.json")


def _crop_figures(page_png: Path, page_json: Path, fig_dir: Path, doc_name: str, page_no: int) -> None:
    from PIL import Image

    try:
        data = json.loads(page_json.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, FileNotFoundError):
        return
    blocks = data.get("parsing_res_list") or []
    if not blocks:
        return
    fig_dir.mkdir(parents=True, exist_ok=True)
    manifest = fig_dir / "manifest.jsonl"
    with Image.open(page_png) as img:
        for i, block in enumerate(blocks):
            label = str(block.get("block_label", "")).lower()
            bbox = block.get("block_bbox")
            if label not in FIGURE_LABELS or not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = (int(v) for v in bbox)
            if (x2 - x1) * (y2 - y1) < MIN_FIGURE_PIXELS:
                continue
            crop_path = fig_dir / f"p{page_no:04d}_{i}.png"
            img.crop((x1, y1, x2, y2)).save(crop_path)
            with manifest.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "doc_name": doc_name,
                    "page_no": page_no,
                    "crop_path": str(crop_path.relative_to(ROOT)),
                    "bbox": [x1, y1, x2, y2],
                    "label": label,
                }, ensure_ascii=False) + "\n")


def ocr_pdf(doc_name: str, device: str) -> None:
    import pypdfium2 as pdfium

    meta = DOC_ROUTING[doc_name]
    pdf_path = CORPUS_DIR / doc_name
    out_dir = OCR_OUT_DIR / pdf_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"

    pdf = pdfium.PdfDocument(pdf_path)
    n_pages = len(pdf)
    todo = [i for i in range(n_pages) if not (out_dir / f"p{i + 1:04d}.md").exists()]
    print(f"[{doc_name}] {n_pages} pages, {len(todo)} to OCR (device={device})", flush=True)
    if not todo:
        pdf.close()
        return

    pipeline = build_pipeline(meta["rec_model"], device)
    scale = RENDER_DPI / 72
    for done, i in enumerate(todo, 1):
        stem = f"p{i + 1:04d}"
        page_png = out_dir / f"{stem}.png"
        page = pdf[i]
        bitmap = page.render(scale=scale)
        bitmap.to_pil().save(page_png)
        bitmap.close()
        page.close()
        try:
            for res in pipeline.predict(str(page_png)):
                _canonical_save(res, out_dir, stem)
            _crop_figures(page_png, out_dir / f"{stem}.json", fig_dir, doc_name, i + 1)
        except Exception as exc:  # keep a long run alive; failed pages retried on rerun
            print(f"[{doc_name}] page {i + 1} FAILED: {exc}", flush=True)
        finally:
            page_png.unlink(missing_ok=True)
        if done % 20 == 0 or done == len(todo):
            print(f"[{doc_name}] {done}/{len(todo)} pages done", flush=True)
        gc.collect()
    pdf.close()


def ocr_standalone_images(device: str) -> None:
    for img_name, meta in STANDALONE_IMAGES.items():
        if meta.get("caption_only"):
            continue  # captioning stage handles it
        img_path = PAGE_IMAGES_DIR / img_name
        out_dir = OCR_OUT_DIR / img_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        if (out_dir / "p0001.md").exists():
            print(f"[{img_name}] already done", flush=True)
            continue
        pipeline = build_pipeline(meta["rec_model"], device)
        for res in pipeline.predict(str(img_path)):
            _canonical_save(res, out_dir, "p0001")
        _crop_figures(img_path, out_dir / "p0001.json", out_dir / "figures", img_name, 1)
        print(f"[{img_name}] done", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doc", help="single corpus PDF filename to OCR in-process")
    parser.add_argument("--images", action="store_true", help="OCR the standalone page-images")
    parser.add_argument("--all", action="store_true", help="all scanned docs, one subprocess each")
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    args = parser.parse_args()

    scanned = [d for d, m in DOC_ROUTING.items() if m["path"] == "ppstructure"]
    if args.doc:
        ocr_pdf(args.doc, args.device)
    elif args.images:
        ocr_standalone_images(args.device)
    elif args.all:
        # Smallest docs first: early signal on OCR quality for both languages.
        order = sorted(scanned, key=lambda d: (CORPUS_DIR / d).stat().st_size)
        for doc in order:
            cmd = [sys.executable, __file__, "--doc", doc, "--device", args.device]
            if subprocess.run(cmd).returncode != 0:
                print(f"[{doc}] subprocess failed — continuing with next doc", flush=True)
        subprocess.run([sys.executable, __file__, "--images", "--device", args.device])
    else:
        parser.error("pass --doc NAME, --images, or --all")


if __name__ == "__main__":
    main()
