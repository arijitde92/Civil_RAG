# Docling + FAISS retrieval experiment

This experiment processes every PDF and supported image under `../corpus`, creates
Docling hybrid chunks, indexes Docling's Markdown table exports separately, and
stores vectors in a local FAISS index. `AkshitaS/bhasha-embed-v0` is the default
multilingual embedding model, so English, Hindi, and cross-lingual retrieval can
be exercised without a hosted embedding API.

## Install

From the repository root, use `uv` (the project's package manager):

```bash
UV_CACHE_DIR=/tmp/rag-interview-uv-cache uv add docling easyocr faiss-cpu openai python-dotenv transformers
UV_CACHE_DIR=/tmp/rag-interview-uv-cache uv sync
```

`requirements.txt` is included for environments that need a conventional package
list; `uv` should remain the preferred installer.

## Build the local index

```bash
UV_CACHE_DIR=/tmp/rag-interview-uv-cache uv run python misc/rag_experiment.py index
```

For focused experiments, `--corpus` also accepts one PDF/image file, for example
`--corpus corpus/PMGSY-III-summary_HINDI_selectable-text.pdf`.

The first execution downloads the Docling OCR/layout models and the Hugging Face
embedding model. It uses `HF_TOKEN` from the repository `.env` automatically.
The resulting `misc/rag_index/` directory is disposable and is recreated each
time `index` runs.

The normal command uses Docling's EasyOCR backend (`en`, `hi`), table structure recovery and
hybrid chunking. It does not make OpenAI requests. To add descriptions of figures
extracted from PDFs, opt in explicitly (this consumes API credits):

```bash
UV_CACHE_DIR=/tmp/rag-interview-uv-cache uv run python misc/rag_experiment.py index --describe-images
```

You may override the vision/answer model, for example:

```bash
UV_CACHE_DIR=/tmp/rag-interview-uv-cache uv run python misc/rag_experiment.py index --describe-images --openai-model gpt-5.6-luna
```

## Test retrieval

```bash
UV_CACHE_DIR=/tmp/rag-interview-uv-cache uv run python misc/rag_experiment.py query "What is the wind load coefficient?"
UV_CACHE_DIR=/tmp/rag-interview-uv-cache uv run python misc/rag_experiment.py query "प्रधानमंत्री ग्राम सड़क योजना के उद्देश्य क्या हैं?" --top-k 8
```

Retrieval is local. To have the optional LLM turn the retrieved excerpts into a
grounded answer, add `--answer`; this uses `OPENAI_API_KEY` from `.env`:

```bash
UV_CACHE_DIR=/tmp/rag-interview-uv-cache uv run python misc/rag_experiment.py query "Summarise the tender requirements" --answer
```

## Notes

- OCR quality for Hindi image-only scans depends on the local OCR model. Compare
  the returned chunks before assessing embedding quality.
- Table markdown is indexed alongside text chunks so numeric/table questions can
  retrieve the original structure.
- `--trust-remote-code` is disabled by default. Use it only after reviewing a
  model that requires it.
