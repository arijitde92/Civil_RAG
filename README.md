# Construction-Docs RAG — Multilingual RAG over Indian Construction Documents

A prototype RAG pipeline over six real Indian construction documents (English + Hindi,
born-digital + image-only scans, dense rate tables) that answers questions **with
citations**, in the **language of the question** (English / हिंदी / Hinglish / mixed),
behind a guardrailed LangGraph pipeline — plus a **fine-tuned MuRIL query-intent
classifier** as the fine-tuning component.

## Architecture

```
INGESTION (offline, one-time — artifacts are shipped in the repo)
  selectable-text PDFs ──► Docling (layout + TableFormer tables, no OCR)
  scanned PDFs + images ─► PaddleOCR PP-StructureV3 (PP-DocLayout-L layout,
                           per-doc EN/Devanagari recognition, table recognition)
  figure crops (both paths) ──► Gemini Flash captions
  all paths ──► chunks.jsonl ──► bhasha-embed-v0 ──► LanceDB (vector + ICU FTS)

SERVING (FastAPI + Chainlit, LangGraph orchestration)
  intent gate (fine-tuned MuRIL) ─► language detect ─► [summarize >4k tokens]
  ─► hybrid retrieve + bge-reranker-v2-m3 ─► confidence gate ─► [rewrite ─► retry]
  ─► grounded generation (Qwen3-32B via HF Inference Providers)
  ─► verify (2nd LLM: groundedness + relevancy; deterministic citation check)
  ─► answer + confidence badge (High/Medium/Low) + sources
```

Key design choices and the reasoning behind them are in [`plans/`](plans/) and
summarized in [Design choices](#design-choices) below.

## Status — what is done vs. what to run

All code is complete. Steps that download models / do heavy processing were
deliberately left to be run on a machine with a fast connection:

| Step | Status |
|---|---|
| All pipeline code (`src/`, `scripts/`), config, server, UI | ✅ done |
| Intent dataset (`data/datasets/intent_*.jsonl`) | ✅ generated |
| Docling parse of digital PDFs (script 01) | ⬜ run on target machine |
| PaddleOCR of scanned PDFs (script 02 / `run_ocr.sh`) | ⬜ run on target machine |
| Figure captions + LanceDB index (script 03) | ⬜ run on target machine |
| MuRIL intent-classifier training (script 05) | ⬜ run on target machine |
| Golden QA dataset (script 06, needs the index) | ⬜ run on target machine |
| Ragas evaluation (script 07) | ⬜ run on target machine |

Follow [Full rebuild](#full-rebuild-ingestion--index--classifier--eval) in order
(01 → 02 → 03 → 05 → 06 → 07; 04 is already done — rerunning it is harmless, it
resumes from `intent_raw.jsonl`), then start the server ([Fast path](#fast-path--run-the-chatbot-on-shipped-artifacts)).

**Continuing this work with an AI agent?** [`HANDOFF.md`](HANDOFF.md) is the
step-by-step execution checklist: exact commands, acceptance criteria,
verification steps, untested surfaces, and known gotchas.

## Documents indexed

| Document | Type | Path |
|---|---|---|
| CPWD GCC 2020 (contract) | EN, selectable text | Docling |
| IS 13920:1993 (ductile detailing) | EN, image-only scan | PP-StructureV3 (en) |
| PMGSY-III summary | HI, selectable text | Docling |
| PMGSY-III guidelines | HI, image-only scan | PP-StructureV3 (devanagari) |
| RHB BSR 2024 (schedule of rates) | EN, scanned dense tables | PP-StructureV3 (en) |
| SP 16:1980 (design aids) | EN, scanned dense tables, poor quality | PP-StructureV3 (en) |
| + 2 standalone page images (IS13920 Fig. 8 diagram, Hindi PWD tender scan) | | caption / OCR |

## Setup (fresh PC)

Prereqs: [uv](https://docs.astral.sh/uv/) (installs Python automatically),
~10 GB disk. NVIDIA GPU optional (everything falls back to CPU).

```bash
git clone <this repo> && cd Rag_Interview
uv sync                          # main env (Python 3.13)
cp .env.example .env             # then fill in the keys (see below)
```

| Key | Needed for |
|---|---|
| `HF_TOKEN` | model downloads + primary inference LLM (Qwen3-32B, HF Inference Providers) |
| `OPENAI_API_KEY` | inference backup (GPT-5), dataset generation (gpt-4.1-mini), Ragas judge |
| `GEMINI_API_KEY` | figure captioning during ingestion only |

### Fast path — run the chatbot on shipped artifacts

The built index (`data/lancedb/`, `data/chunks/chunks.jsonl`) and the trained
intent classifier are included, so you can go straight to:

```bash
uv run uvicorn src.rag.server.app:app --port 8000
```

- Chat UI: <http://localhost:8000/chainlit> — ask in English, Hindi, or Hinglish.
- API: `curl -X POST localhost:8000/api/query -H 'content-type: application/json' -d '{"query": "What is the rate for M25 concrete in BSR 2024?"}'`

First startup downloads the embedding + reranker models (~2 GB).

### Example questions

- `What is the earnest money deposit requirement in CPWD GCC 2020?`
- `IS 13920 ke hisaab se column mein special confining reinforcement kahan lagti hai?`
- `पीएमजीएसवाई-III में सड़कों के रखरखाव की क्या व्यवस्था है?`
- `SP16 की flexure tables में M20 और Fe415 के लिए pt कैसे निकालें?`
- Out of scope test: `What is the capital of France?` → refusal message.

## Full rebuild (ingestion → index → classifier → eval)

```bash
# 1. Parse the two selectable-text PDFs with Docling
uv run python scripts/01_parse_digital.py

# 2. OCR the four scanned PDFs + standalone images (isolated PaddleOCR env)
uv sync --project envs/ocr
./scripts/run_ocr.sh --all --device cpu     # or --device gpu, see below
./scripts/run_ocr.sh --images --device cpu

# 3. Caption figures (Gemini) + build LanceDB index (+ smoke test)
uv run python scripts/03_build_index.py     # add --skip-captions to skip Gemini

# 4. Generate the intent dataset and train the classifier (fine-tuning component)
uv run python scripts/04_gen_intent_dataset.py
uv run python scripts/05_train_intent.py    # <5 min on a GPU; CPU works too

# 5. Golden QA dataset (then do a quick human pass over the file) + Ragas eval
uv run python scripts/06_gen_golden_dataset.py
uv run python scripts/07_run_eval.py
```

Everything is resume-safe: re-running any step skips work already done.

### OCR notes

- `run_ocr.sh` preloads a bundled `libgomp.so.1` if your system lacks it
  (minimal WSL images); the proper fix is `sudo apt-get install libgomp1`.
- GPU OCR (much faster for the 800-page BSR):
  `uv pip install --python envs/ocr/.venv paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu126/`
  then `--device gpu`.
- If PaddleOCR won't install on your machine, the scanned docs can be OCR'd with
  Docling's RapidOCR fallback instead (same PP-OCR model family) — see
  `misc/rag_experiment.py` for the pattern.

## Fine-tuning component: query-intent classifier

`google/muril-base-cased` fine-tuned to route every query into
`related` / `not_related` / `prompt_injection` (the first guardrail in the graph).
MuRIL was chosen because it is the only small encoder pre-trained on
**transliterated (Romanized) Hindi** alongside Hindi and English — exactly the
query mix this system serves. Out-of-scope and injection queries get the fixed
refusal: *"Sorry, this request cannot be fulfilled as it is out of scope"*.

- Dataset: ~900 synthetic queries (Qwen3-32B-generated from per-class×language
  templates seeded with real corpus topics), 3 labels × {en, hi, hi_latn, mixed},
  deduped, stratified 80/20 split — `data/datasets/intent_{train,test}.jsonl`.
- Training: 4 epochs, lr 2e-5, batch 16, fp16 — `scripts/05_train_intent.py`.
- Report (accuracy, per-class F1, per-language F1): `data/eval/intent_report.md`.

## Evaluation (Ragas)

`scripts/07_run_eval.py` runs the full graph over the golden dataset
(`data/datasets/golden_qa.jsonl`, ≥50 QA items across all 6 documents and 4
language modes; LLM-drafted from sampled chunks, then human-reviewed) and scores:

| Requested metric | Ragas metric |
|---|---|
| context recall@k | `LLMContextRecall` over the final top-k contexts |
| context precision@k | `LLMContextPrecisionWithReference` |
| answer relevancy | `ResponseRelevancy` |
| faithfulness | `Faithfulness` |

plus a deterministic retrieval hit-rate against the golden source chunk ids.
Judge: OpenAI `gpt-4.1-mini` (independent from the Qwen generator).
Report: `data/eval/ragas_report.md`.

## Design choices

| Concern | Choice | Why |
|---|---|---|
| Vector DB | LanceDB | local, on-disk, native hybrid (vector + FTS) search; ICU tokenizer handles Devanagari |
| Embeddings | `AkshitaS/bhasha-embed-v0` | one model for Hindi, Romanized Hindi, and English queries/passages |
| Parsing | Docling (digital) + PP-StructureV3 (scans) | Docling's TableFormer for digital tables; PaddleOCR's Devanagari recognition + layout for scans |
| Figure understanding | PP-DocLayout-L routing → Gemini Flash | only regions detected as figures are captioned (cost control) |
| Reranker | `BAAI/bge-reranker-v2-m3` | multilingual cross-encoder, Apache-2.0, fits a 12 GB GPU |
| Orchestration | LangGraph | the retrieval-confidence retry loop and verify→regenerate loop are first-class graph edges |
| Inference LLM | Qwen3-32B (HF Inference Providers), GPT-5 backup | no local hosting; OpenAI-compatible router; auto-fallback on error; invert via `RAG_LLM_PROVIDER` |
| Data-gen LLM | gpt-4.1-mini, Qwen3-32B backup | reliable for synthetic prompt-injection/QA data the HF router sometimes refuses |
| UI | Chainlit mounted in FastAPI | chat-optimized, pure Python, one process for API + UI |
| Memory | per-thread, summarized past 4k tokens | current-conversation context only, per the design brief |

## Guardrails

1. **Input**: intent gate (empty/overlong/injection/off-topic → refusal).
2. **Retrieval confidence**: reranker + embedding + doc-consistency score; low
   confidence triggers one LLM query expansion (abbreviations, synonyms,
   Hinglish→standard) and a second retrieval.
3. **Grounded generation**: answer only from numbered excerpts; `INSUFFICIENT_EVIDENCE`
   sentinel instead of guessing.
4. **Citation enforcement**: every claim tagged `[doc, p. N]`; a deterministic
   checker rejects citations that don't match a retrieved chunk.
5. **Groundedness + relevancy verification**: second LLM call; one corrective
   regeneration on failure, else the "not found" fallback.
6. **Confidence badge**: High/Medium/Low on every answer.

## Known limitations (prototype scope)

- SP 16 scan quality is poor; some table OCR is noisy.
- Conversation memory is in-process only (restart clears threads).
- Thresholds (confidence gates, Hinglish wordlist) are untuned defaults.
- One recognition language per scanned document (PP-StructureV3 limitation).

## Repo map

```
src/rag/            config, llm factory, ingestion, retrieval, guards, graph, server, ui
scripts/            numbered pipeline stages 01–07 + run_ocr.sh
envs/ocr/           isolated uv project for PaddleOCR
data/               chunks.jsonl, lancedb index, datasets, eval reports (committed)
plans/              original design notes this build follows
misc/               earlier Docling+FAISS experiment (reference)
```
