# Civil_RAG — Multilingual RAG over Indian Construction Documents

Ask questions about real Indian construction standards, contracts and schedules
of rates — **in English, Hindi, Hinglish, or a mix of all three** — and get an
answer in the language you asked, grounded in the source documents, with a
page-level citation on every claim.

The corpus consists of six real documents spanning born-digital
PDFs, image-only scans, a Hindi scan, and 800+ pages of dense rate tables. The
system parses all of it offline, indexes 4,973 chunks into a local hybrid vector
store, and serves answers through a guardrailed LangGraph pipeline with a
**fine-tuned MuRIL query-intent classifier** as the first line of defence.

> **New here?** [`setup.md`](setup.md) gets you running in two commands using the
> pre-built index shipped in this repo.

---

## Demo

https://github.com/user-attachments/assets/17b14f15-9078-4085-8ad7-dcd828d1b3d6

---

## Features

### 🌏 Truly multilingual — not translated

One embedding model (`AkshitaS/bhasha-embed-v0`) covers all three input modes, so
a Hinglish question can retrieve a Devanagari passage from an English-language
scan. The answer comes back in the language of the question:

| You ask | You get |
|---|---|
| `What is the minimum grade of concrete as per IS 13920?` | English answer |
| `पीएमजीएसवाई-III में सड़कों के रखरखाव की क्या व्यवस्था है?` | Devanagari answer |
| `IS 13920 ke hisaab se column mein confining reinforcement kahan lagti hai?` | Romanized Hindi answer |
| `PMGSY-III योजना का approval किसने दिया है?` | Mixed-script answer |

Output language is **bounded** to English / Hindi / Romanized Hindi and their
combinations — a fastText `lid.176` detection pass plus a script-ratio heuristic
prevents the model from drifting into any other language.

### 🛡️ Out-of-scope and prompt-injection detection

A fine-tuned `google/muril-base-cased` classifier routes every incoming query
into `related` / `not_related` / `prompt_injection` **before** any retrieval or
LLM call happens. Refusals cost ~0.01 s instead of a full pipeline run.

MuRIL was chosen because it is the only small encoder pre-trained on
**transliterated (Romanized) Hindi** alongside Hindi and English — exactly the
query mix this system serves. Full training and evaluation write-up:
[`intent_classification.md`](intent_classification.md).

Injection detection is **two-layered**: a high-precision rule layer runs first
(covering English, Romanized Hindi and Devanagari attack mechanics), then the
classifier. The rule layer exists because no threshold separates a genuine
Hinglish question from a Hinglish injection — see
[`challenges_faced.md`](challenges_faced.md).

> ⚠️ **Shipped behaviour at `INTENT_CONF_THRESHOLD = 0.90`:** injection queries
> get the fixed refusal reliably. Out-of-scope queries currently **fail open** to
> `related` and are caught downstream by the retrieval-confidence gate, which
> returns the *insufficient evidence* message rather than the refusal string.
> This is a measured calibration trade-off, not an oversight — all three
> candidate thresholds and their costs are tabulated in
> [`challenges_faced.md`](challenges_faced.md#intent_conf_threshold--all-three-values-measured).

### 📎 Citations on every claim

Answers cite as `[IS13920-1993_ductile-detailing_EN_image-only-scan.pdf, p. 7]`.
A **deterministic** checker validates each citation against the actually-retrieved
chunks and rejects any the model invented — this is code, not a second LLM.

### 🎚️ Confidence badge

Every answer carries 🟢 High / 🟡 Medium / 🔴 Low, derived from a weighted blend
of reranker score, embedding similarity and document consistency.

### 💬 Chat UI + JSON API in one process

Chainlit UI at `/chainlit` (streams tokens, renders sources) and a
`POST /api/query` endpoint that additionally returns intent, retrieval
confidence and the full retrieved chunks — useful for debugging and evaluation.

---

## Architecture

### 1. System architecture

```mermaid
flowchart TB
    subgraph client["Client"]
        UI["Chainlit chat UI<br/>/chainlit"]
        API["JSON API<br/>POST /api/query"]
    end

    subgraph server["FastAPI process (single uvicorn app)"]
        GRAPH["LangGraph orchestrator<br/>compiled graph + InMemorySaver"]
    end

    subgraph guards["Guardrail layer"]
        INTENT["Intent gate<br/>fine-tuned MuRIL + regex rules"]
        LANG["Language detector<br/>fastText lid.176 + script ratio"]
        VERIFY["Verifier LLM<br/>groundedness + relevancy"]
        CITE["Citation checker<br/>deterministic"]
    end

    subgraph retrieval["Retrieval layer"]
        HYBRID["Hybrid search<br/>vector + ICU FTS, top-24"]
        RERANK["Cross-encoder rerank<br/>bge-reranker-v2-m3, top-6"]
        CONF["Confidence scorer<br/>0.6 rerank / 0.3 embed / 0.1 meta"]
    end

    subgraph stores["Local stores"]
        LANCE[("LanceDB<br/>4,973 chunks<br/>vector + FTS index")]
        MURIL[("models/intent-muril")]
        EMB[("bhasha-embed-v0<br/>768-dim")]
    end

    subgraph llm["Remote LLMs"]
        QWEN["Qwen3-32B<br/>HF Inference Providers"]
        GPT["GPT-5<br/>automatic fallback"]
    end

    UI --> GRAPH
    API --> GRAPH
    GRAPH --> INTENT
    GRAPH --> LANG
    GRAPH --> HYBRID
    HYBRID --> RERANK --> CONF
    GRAPH --> VERIFY
    GRAPH --> CITE
    INTENT -.reads.-> MURIL
    HYBRID -.reads.-> LANCE
    HYBRID -.embeds via.-> EMB
    GRAPH -.generation / rewrite / verify / summarize.-> QWEN
    QWEN -.on error.-> GPT
```

### 2. One run — request to answer

```mermaid
flowchart TD
    START(["User query"]) --> IG["intent_gate"]
    IG -->|not_related / prompt_injection| REFUSE["refuse<br/>fixed refusal string"]
    REFUSE --> ENDR(["END — approx 0.01 s"])

    IG -->|related| DL["detect_language"]
    DL -->|history > 4000 tokens| SUM["summarize<br/>compress older turns"]
    DL -->|else| RET["retrieve"]
    SUM --> RET

    RET --> CG{"retrieval confidence<br/>vs CONF_LOW = 0.45"}
    CG -->|"low AND attempt 1 of 2"| RW["rewrite<br/>LLM query expansion"]
    RW --> RET
    CG -->|"OK, or retries exhausted"| GEN["generate<br/>grounded, streams tokens"]

    GEN --> VER["verify<br/>groundedness + relevancy + citations"]
    VER -->|"failed AND regen left (max 1)"| GEN
    VER -->|passed, or retries exhausted| FIN["finalize<br/>badge + sources"]
    FIN --> ENDOK(["Answer + citations + confidence"])
```

### 3. Data ingestion pipeline (offline, one-time)

```mermaid
flowchart TB
    CORPUS["corpus/<br/>6 PDFs + 2 standalone images"] --> ROUTE{"DOC_ROUTING<br/>per-document path"}

    ROUTE -->|selectable text| DOCLING["Docling<br/>layout + TableFormer<br/>no OCR"]
    ROUTE -->|image-only scan| PADDLE["PaddleOCR PP-StructureV3<br/>PP-DocLayout-L layout<br/>per-doc EN / Devanagari rec"]

    DOCLING --> DCHUNK["docling_chunks.jsonl<br/>348 records"]
    PADDLE --> PAGES["per-page .md + .json<br/>1,150 pages"]
    PAGES --> OCHUNK["OCR markdown splitter<br/>450 tokens, 50 overlap"]

    DOCLING -.picture regions.-> CROPS["figure crops<br/>183 + 2 standalone"]
    PADDLE -.image / chart blocks only.-> CROPS
    CROPS --> CAPTION["Vision captioning<br/>gpt-4.1-mini<br/>cached as .caption.txt"]

    DCHUNK --> MERGE["chunks.jsonl<br/>4,973 chunks"]
    OCHUNK --> MERGE
    CAPTION --> MERGE

    MERGE --> EMBED["bhasha-embed-v0<br/>768-dim, 512 tokens"]
    EMBED --> INDEX[("LanceDB<br/>vector + ICU-tokenized FTS")]
    INDEX --> SMOKE{"smoke test<br/>EN + Devanagari + Hinglish"}
    SMOKE -->|any query returns 0 hits| FAIL(["exit non-zero"])
    SMOKE -->|all return hits| OK(["index ready"])
```

Only regions PP-DocLayout-L labels `image`/`chart` are sent to the vision model —
cost control by design, not an afterthought.

---

## Technical features

### Hybrid retrieval + cross-encoder reranking

LanceDB runs **vector search and full-text search together**. The FTS index uses
an **ICU tokenizer**, which segments Devanagari correctly — a plain whitespace
tokenizer does not. 24 hybrid candidates are reranked by
`BAAI/bge-reranker-v2-m3` (multilingual cross-encoder) down to the 6 chunks that
reach the LLM.

### Query expansion with retrieval retry

When retrieval confidence lands below `CONF_LOW = 0.45`, the graph does **not**
answer from weak evidence. It routes to a `rewrite` node where an LLM expands the
query — spelling out abbreviations, adding synonyms, normalising Hinglish to
standard terms — then retrieves again. Capped at
`MAX_RETRIEVAL_ATTEMPTS = 2` (initial + one rewritten retry).

### Corrective regeneration retry

After generation, a **second LLM** independently checks groundedness and
relevancy. On failure the graph loops back to `generate` once
(`MAX_REGEN_ATTEMPTS = 1`) with the verifier's feedback attached. If it fails
again, the system returns the *insufficient evidence* message rather than an
unverified answer.

### Six-layer guardrails

| # | Layer | Mechanism | Fails to |
|---|---|---|---|
| 1 | Input validation | empty / > `MAX_QUERY_CHARS` (2000) → `not_related` | refusal |
| 2 | Injection rules | high-precision regex, EN + Hinglish + Devanagari | refusal |
| 3 | Intent classification | fine-tuned MuRIL, `INTENT_CONF_THRESHOLD = 0.90` | fail **open** to `related` |
| 4 | Retrieval confidence | weighted score vs `CONF_LOW = 0.45` | query rewrite + retry |
| 5 | Grounded generation | answer only from numbered excerpts; `INSUFFICIENT_EVIDENCE` sentinel | not-found message |
| 6 | Verification | 2nd LLM groundedness + relevancy, **deterministic** citation check | one regeneration, then not-found |

Layer 3 deliberately fails **open** — refusing a real user is treated as costlier
than answering an out-of-scope one, with layers 4–6 as the backstop.

### Conversation memory with summarization

Per-thread, in-process memory. Once history exceeds **4,000 tokens**, older turns
are summarized so context survives without unbounded prompt growth. Threads are
cleared on restart by design (prototype scope).

### Provider fallback chains

All LLM roles go through `src/rag/llm.py`. Inference is Qwen3-32B (primary) →
GPT-5 (automatic fallback on any error); offline dataset generation is
gpt-4.1-mini (primary) → Qwen3-32B. Never call a provider inline — change models
via `.env`.

---

## Corpus and index

| Document | Type | Parse path | Chunks |
|---|---|---|---|
| RHB BSR 2024 (schedule of rates) | EN, scanned dense tables | PP-StructureV3 | 3,478 |
| SP 16:1980 (design aids) | EN, scanned dense tables, poor quality | PP-StructureV3 | 984 |
| CPWD GCC 2020 (contract) | EN, selectable text | Docling | 358 |
| IS 13920:1993 (ductile detailing) | EN, image-only scan | PP-StructureV3 | 72 |
| PMGSY-III guidelines | HI, image-only scan | PP-StructureV3 (Devanagari) | 69 |
| PMGSY-III summary | HI, selectable text | Docling | 7 |
| Rajasthan PWD tender (standalone scan) | HI, image | PP-StructureV3 + caption | 4 |
| IS 13920 Fig. 8 diagram (standalone) | EN, image | caption only | 1 |
| **Total** | | | **4,973** |

By content type: **1,461 text**, **3,327 table**, **185 figure captions**.
OCR covered **1,150 pages** and produced **183 figure crops**.

---

## Evaluation

Ragas over the human-verified golden set, judged by `gpt-4.1-mini` (independent
of the Qwen generator), k = 6:

| Metric | Score | Items scored |
|---|---|---|
| Retrieval hit rate (deterministic) | **0.9167** | 12/12 |
| Context precision (with reference) | **0.9416** | 12/12 |
| Answer relevancy | **0.8488** | 12/12 |
| Context recall | 0.7639 | 12/12 |
| Faithfulness | 0.6631 | 12/12 |

The golden dataset was **AI-generated and human-verified** (64 → 52 items), then
hand-curated down to **12** spanning the full query-language × document-type
matrix — 7 of the 8 corpus documents, all four query-language modes, and text /
table / figure-caption chunks.

All five metrics now score **12/12 items**. Retrieval is the strong half
(hit rate 0.9167, precision 0.9416); **faithfulness 0.6631 is the weak link** —
answers drift from the chunks they were given more often than they should.

Two caveats worth carrying: n = 12 is a coverage matrix, not a statistical sample,
and 7 of the 12 items are English, so the overall means lean toward the system's
best language mode.

Full methodology, dataset provenance and per-document breakdown:
[`ragas_evaluation.md`](ragas_evaluation.md).

## Intent classifier

`google/muril-base-cased` fine-tuned on 1,620 synthetic queries across
3 labels × 4 language modes:

| Metric | Value |
|---|---|
| Test accuracy | 0.9908 |
| Macro-F1 | **0.9912** |
| `prompt_injection` F1 | 1.0000 |
| Mean top-class probability | 0.606 ⚠️ |

That last row is the important one, and why macro-F1 alone is not an acceptance
criterion here. Full write-up: [`intent_classification.md`](intent_classification.md).

---

## Documentation

| Document | What's in it |
|---|---|
| [`setup.md`](setup.md) | Environment variables (incl. LangSmith tracing) + both setup paths: full rebuild, or run on shipped artifacts |
| [`design_choices.md`](design_choices.md) | Every component decision and the alternatives rejected |
| [`intent_classification.md`](intent_classification.md) | Dataset design → training → evaluation → calibration analysis |
| [`ragas_evaluation.md`](ragas_evaluation.md) | Golden dataset provenance, metrics, per-document results, caveats |
| [`challenges_faced.md`](challenges_faced.md) | Bugs hit during the build, how each was fixed, and open decisions |

---

## Known limitations

- **BSR rate tables are column-ambiguous.** Rows often carry several rate columns
  (p. 333 reads `M-30 Grade. 6730.00 7237.00`) and the headers are lost by the
  time a split row reaches the LLM. Answers stay grounded — the number is in the
  excerpt — but the *which-column* judgement is not reliable.
- **Out-of-scope refusal does not fire at the shipped threshold** (see the
  guardrails note above). Injection refusal does.
- **SP 16 scan quality is poor.** 121 of the 185 figure captions come from SP 16,
  because PP-DocLayout-L frequently classifies its dense tables as `image`/`chart`
  — much of that document reaches the index as a caption rather than table
  markdown. It is also the one document scoring 0.000 context recall in eval.
- **Hindi OCR drops some matras**, so Hindi keyword search is weaker than Hindi
  vector search.
- The intent gate refuses conversational meta-questions ("what did I ask first?")
  because they are not construction-document queries. In-scope follow-ups that
  depend on conversation context work normally.
- Conversation memory is in-process only (restart clears threads).
- One recognition language per scanned document (PP-StructureV3 limitation).

---

## Repo map

```
src/rag/            config, llm factory, ingestion, retrieval, guards, graph, server, ui
scripts/            numbered pipeline stages 01–07 + run_ocr.sh
envs/ocr/           isolated uv project for PaddleOCR
corpus/             the 6 source PDFs + 2 standalone page images
data/               chunks.jsonl, lancedb index, datasets, eval reports (committed)
models/             fine-tuned intent classifier (gitignored)
plans/              original design notes this build follows
misc/               earlier Docling+FAISS experiment (reference)
```

`src/rag/config.py` is the single source of truth for model IDs, thresholds and
document routing. Change behaviour there, not inline.
