# Design Choices

Every component decision in this project, the reasoning behind it, and what was
rejected. Sourced from the original design brief in
[`plans/creation_prompt.txt`](plans/creation_prompt.txt), with notes added where
building the thing changed the picture.

The guiding constraint throughout: **a simple prototype, yet robust** — not
production-grade infrastructure, but not a toy either. Where those pull against
each other, the notes say which won.

---

## Corpus selection

The six documents were not chosen for convenience — they were chosen to force
every hard case in document RAG to appear at least once.

| # | Document | Deliberately covers |
|---|---|---|
| 1 | CPWD GCC 2020 | English, **selectable text** |
| 2 | IS 13920:1993 | English, **image-only scan** |
| 3 | PMGSY-III summary | Hindi, **selectable text** |
| 4 | PMGSY-III guidelines | Hindi, **image-only scan** |
| 5 | RHB BSR 2024 | Dense tables, image-only scan, **good quality** |
| 6 | SP 16:1980 | Dense tables, image-only scan, **poor quality** |

Plus two standalone page images: a technical diagram
(`diagram_IS13920-fig8-column-shear-force.png`) and a Hindi tender scan
(`hindi-scan_RajasthanPWD-tender-page1.jpg`).

This is a 2×2 of *language × extractability*, with a third axis for table density
and scan quality. It means no single extraction path can carry the system, and
any weakness shows up in evaluation rather than hiding behind an easy corpus.
SP 16 in particular was included **because** its scan is bad.

---

## Vector database — LanceDB

| Option | Verdict |
|---|---|
| **LanceDB** | ✅ **Chosen** — local, on-disk, native hybrid search (vector + FTS) |
| FAISS | Local, but **no hybrid search** |
| ChromaDB | Stores index in RAM — memory-overflow risk on 4,973 chunks |
| Weaviate, Qdrant | Require Docker — too much setup for a prototype |
| Pinecone | Paid, and cloud-only |

Hybrid search was the deciding factor, and it is not optional for this corpus:
exact identifiers like `M-30`, `Fe 415`, `IS 456` and rate-table codes are things
keyword search finds reliably and vector search fuzzes.

The second, less obvious win: LanceDB exposes an **ICU tokenizer** for its
full-text index. A whitespace tokenizer cannot segment Devanagari properly, which
would have made Hindi keyword search useless. This mattered more than expected —
see the Hindi OCR spacing issue in
[`challenges_faced.md`](challenges_faced.md).

---

## Embeddings — `AkshitaS/bhasha-embed-v0`

One model that understands **Hindi, Romanized Hindi and English in a shared
vector space**. That is the entire requirement, and very few models satisfy it.

The alternative — separate models per language plus a routing layer — would have
broken the core use case, because queries genuinely mix scripts mid-sentence
(`PMGSY-III योजना का approval किसने दिया है?`). A Hinglish query must be able to
retrieve a Devanagari passage from an English document. A shared space gets that
for free; routing does not.

768 dimensions, 512-token max sequence (which is why `CHUNK_MAX_TOKENS = 512`),
and no query/passage prefix convention to get wrong.

---

## Document parsing — Docling

For born-digital PDFs, where text is already selectable and the job is
**structure**, not recognition.

- Better than `unstructured` on this corpus in side-by-side testing.
- **TableFormer** recovers table structure rather than flattening cells into a
  text blob — essential for a contract full of tabular clauses.
- Emits section breadcrumbs (`Clause 24`, `Time and Extension for Delay`), which
  become chunk metadata and improve both retrieval and citation quality.
- Exports picture regions, feeding the same captioning stage as the OCR path.

Running OCR over a document that already has a text layer would only introduce
recognition errors, so routing (below) keeps these two paths strictly separate.

---

## OCR — PaddleOCR PP-StructureV3

| Option | Verdict |
|---|---|
| **PP-StructureV3** | ✅ **Chosen** — local, Devanagari support, layout + table recognition |
| Google Cloud Vision | Paid, cloud-only |
| Azure AI Vision | Paid, cloud-only |
| Tesseract | Weak on Hindi |
| LlamaOCR | Local but VLM-based — too resource-heavy for a 1,150-page corpus |

PP-StructureV3 is a **pipeline**, not just a recognizer: `PP-DocLayout-L` for
layout detection, per-region recognition, and table-structure recognition that
emits `<table>` HTML. The layout stage is also what makes selective captioning
possible (below).

Recognition models are assigned **per document** in `config.DOC_ROUTING`
(`en_PP-OCRv4_mobile_rec` / `devanagari_PP-OCRv5_mobile_rec`), because
PP-StructureV3 accepts only one recognition language per pass. Choosing v5 over
v3 for Devanagari was an empirical call, not a default — v3 recognized characters
correctly but emitted almost no word spaces, which collapsed each line into a
single FTS token.

---

## Figure understanding — layout-gated vision captioning

The naive approach — send every page image to a vision model — is expensive and
mostly wasteful, since most regions are body text already recovered by OCR.

Instead, **PP-DocLayout-L decides**. Only regions it labels `image` or `chart`
(plus Docling's exported pictures and the two standalone images) are sent to the
vision model. That reduced the corpus to **183 crops** rather than 1,150 pages.
Captions cache as `*.caption.txt` next to each crop, so reruns cost nothing.

**The provider changed during the build.** Gemini Flash was the original choice,
but its free tier caps vision at **20 requests per day per model** — a full run
would have taken about nine days. Captioning moved to OpenAI vision
(`gpt-4.1-mini`, ~14 min for all 183). Gemini is still reachable via its
OpenAI-compatible endpoint, so `VISION_PROVIDER=gemini` switches back without a
code change.

---

## Orchestration — LangGraph

The pipeline is **not** a straight line. Two loops make it a graph:

1. Low retrieval confidence → rewrite the query → retrieve again
2. Failed groundedness verification → regenerate with feedback

In LangGraph these are first-class conditional edges with explicit attempt
counters in typed state (`retrieval_attempts`, `regen_attempts`). Expressed as
plain function calls they become nested conditionals with ad-hoc loop guards —
the exact code that grows a runaway-retry bug later.

Graph state also gives every node a shared, typed place to write `intent`,
`language`, `confidence` and `sources`, which is what makes `POST /api/query` able
to expose the whole decision trace for debugging.

---

## Inference LLM — Qwen3-32B with GPT-5 fallback

Served through the **HF Inference Providers router**, so there is no local model
hosting and no GPU requirement for serving. The router is OpenAI-compatible,
which keeps the client code provider-agnostic.

Every chat role (generation, query rewriting, verification, summarization) goes
through `src/rag/llm.py` as a LangChain fallback chain: **Qwen3-32B primary →
GPT-5 backup**, switching automatically on any error. This turned out to matter —
the router returned HTTP 402 mid-build when inference credits ran out, and
serving continued.

Offline data generation inverts the pair (**gpt-4.1-mini primary → Qwen backup**),
because the HF router intermittently refuses synthetic prompt-injection
generation, which is exactly what the intent dataset needs.

Set `RAG_LLM_PROVIDER=openai` to invert the serving chain.

---

## Query intent classifier — fine-tuned `google/muril-base-cased`

The fine-tuning component of the project. Three labels: `related`,
`not_related`, `prompt_injection`.

MuRIL is the deciding choice because it is pre-trained on **transliterated
(Romanized) Hindi** alongside Hindi and English. Alternatives fail exactly where
this system lives:

| Option | Why not |
|---|---|
| **MuRIL** | ✅ 17 Indian languages **plus transliterated text** — the only one covering Hinglish natively |
| mBERT / XLM-R | Multilingual, but no transliterated-Hindi pre-training |
| IndicBERT | Indian languages, weaker on code-mixed Romanized input |
| A prompted LLM | Adds latency and cost to *every* query, including the ones being rejected |

The last row is the real argument for fine-tuning a small encoder: a refusal
should cost ~0.01 s and no API call. A prompted guardrail pays full LLM latency
to say "no".

Training data is synthetic and generated per (label × language) cell across
`{en, hi, hi_latn, mixed}` so no cell is left thin. Full write-up:
[`intent_classification.md`](intent_classification.md).

**What building it taught:** classification accuracy was never the hard part —
**calibration** was. Details in
[`challenges_faced.md`](challenges_faced.md#the-intent-gate-never-fired--it-failed-open-on-every-query).

---

## Language detection — fastText `lid.176` + script heuristics

The response must come back in the language of the **most recent** user query,
bounded to English / Hindi / Romanized Hindi and their combinations. It must
never drift into a fourth language.

fastText `lid.176` handles the base detection (fast, local, one 131 MB model).
It cannot, however, distinguish Romanized Hindi from English reliably — both are
Latin script — so a **script-ratio pass plus a Hinglish word list** runs on top.
The output space is deliberately closed rather than trusting the detector's full
176-language range.

---

## Retrieval — hybrid search + cross-encoder reranking

Two-stage by design:

1. **Hybrid recall** — vector + ICU-tokenized FTS, `TOP_K_RETRIEVE = 24`.
   Vector search finds paraphrase and cross-script matches; FTS nails exact
   identifiers. Neither alone is sufficient on this corpus.
2. **Precision rerank** — `BAAI/bge-reranker-v2-m3` scores all 24 against the
   query, keeping `TOP_K_FINAL = 6`.

The reranker is a **multilingual cross-encoder**, Apache-2.0, and fits a 12 GB
GPU. A cross-encoder sees query and passage together, so it is far more accurate
than the bi-encoder used for recall — but far too slow to run over the whole
index, which is exactly why it sits in stage 2.

Its score is also the heaviest term (0.6) in the retrieval-confidence blend that
decides whether to answer, rewrite and retry, or give up — detailed next.

---

## Confidence scoring — reranker + embedding + metadata blend

A single trust signal, computed once per retrieval and used twice: first to
**gate** ("is this worth answering from, or should the query be rewritten and
retried?"), then to **badge** the final answer 🟢 High / 🟡 Medium / 🔴 Low. One
number, two consumers — the gate fires mid-graph, the badge is read at
`finalize` once generation and verification have already happened.

No single signal was trusted alone:

- **Reranker score** (weight 0.6) is the dominant term because the cross-encoder
  sees query and passage together and is the most accurate relevance judge in
  the pipeline (see the retrieval section above). Averaged over the **top 3**
  chunks, not just the top 1, so one lucky high-scoring outlier can't carry a
  weak retrieval.
- **Embedding similarity** (weight 0.3) is the **max** cosine similarity across
  all returned chunks — a cheap secondary check that at least one chunk is
  genuinely close in embedding space, independent of what the reranker thinks.
- **Metadata consistency** (weight 0.1) is the fraction of chunks coming from
  the single most common source document. Chunks scattered across many unrelated
  documents is itself a weak-retrieval signal, even when individual scores look
  fine — it's the smallest weight because it's the noisiest signal, but it
  catches cases the other two miss.

```mermaid
flowchart TD
    CHUNKS["Reranked chunks<br/>top-6 from search.py"] --> A["top-3 rerank_score, averaged<br/>weight 0.6"]
    CHUNKS --> B["max cosine_sim across all chunks<br/>weight 0.3"]
    CHUNKS --> C["most-common doc_name count / len(chunks)<br/>weight 0.1"]

    A --> SUM["retrieval_confidence =<br/>0.6·A + 0.3·B + 0.1·C"]
    B --> SUM
    C --> SUM

    SUM --> GATE{"route_confidence<br/>(after retrieve_node)"}
    GATE -->|"< CONF_LOW 0.45<br/>AND attempt 1 of 2"| REWRITE["rewrite node<br/>LLM query expansion, retry retrieve"]
    GATE -->|"else"| GEN["generate node"]

    SUM --> BADGE{"finalize:<br/>badge from same score"}
    BADGE -->|">= CONF_HIGH 0.70"| HIGH["🟢 High"]
    BADGE -->|"< CONF_LOW 0.45"| LOW["🔴 Low"]
    BADGE -->|otherwise| MED["🟡 Medium"]
```

Two thresholds carve the score into three zones — `CONF_LOW = 0.45` and
`CONF_HIGH = 0.70` — with a gap between them so "Medium" is a real middle
ground, not just the complement of a single cutoff. The gate only looks at
`CONF_LOW`: dropping below it triggers the query-rewrite retry in
[`nodes.py`](src/rag/graph/nodes.py) (capped at `MAX_RETRIEVAL_ATTEMPTS = 2`, so
a second consecutive low score is accepted rather than looping). The badge
shown to the user is computed from the **same underlying score** at
`finalize`, so a Low badge always means the gate either retried once and still
came back weak, or ran out of retries — the user sees the same signal the graph
already acted on, not a separately-tuned display metric.

The implementation is deliberately small — [`confidence.py`](src/rag/retrieval/confidence.py)
is 13 lines — because the weights and thresholds are the actual design
decision, not the arithmetic.

---

## Guardrails — layered, cheapest first

Six layers, ordered so the cheapest checks reject first. Full table in the
[README](README.md#six-layer-guardrails).

Two decisions worth calling out:

- **Groundedness and relevancy verification use a second LLM call**, not the
  generating call's own self-assessment. A model grading its own output is not
  an independent check.
- **Citation validation is deterministic code**, not an LLM. Whether
  `[doc, p. 7]` corresponds to a chunk that was actually retrieved is a lookup,
  and using a model for it would add cost, latency and a failure mode for no gain.

The intent gate deliberately **fails open**: below `INTENT_CONF_THRESHOLD` a
query is treated as `related` and passed downstream. Refusing a real user is
treated as the costlier error, with retrieval confidence as the backstop. That
choice has a measured cost, tabulated in
[`challenges_faced.md`](challenges_faced.md#intent_conf_threshold--all-three-values-measured).

---

## Evaluation — Ragas

Requested metrics map onto Ragas as:

| Requested | Ragas metric |
|---|---|
| context recall@k | `LLMContextRecall` |
| context precision@k | `LLMContextPrecisionWithReference` |
| answer relevancy | `ResponseRelevancy` |
| faithfulness | `Faithfulness` |

Plus a **deterministic retrieval hit-rate** against the golden source chunk ids —
included because the four Ragas metrics are all LLM-judged, and one
non-judgemental number is worth having when a judge behaves oddly.

The judge is `gpt-4.1-mini`, **deliberately a different model family from the
Qwen3-32B generator**. Same-model judging inflates scores.

Golden dataset: LLM-drafted from sampled chunks, then human-reviewed, then
hand-curated for coverage. Provenance and results:
[`ragas_evaluation.md`](ragas_evaluation.md).

---

## Backend — FastAPI

Industry standard, async-native (matching LangGraph's `astream`/`ainvoke`),
automatic OpenAPI docs, and Pydantic request validation. The lifespan hook
warm-loads every model at startup so the first user query does not pay a 90 s
penalty.

## Frontend — Chainlit

| Option | Verdict |
|---|---|
| **Chainlit** | ✅ Purpose-built for chat, pure Python, native token streaming |
| React | Separate npm/node toolchain and build step |
| Streamlit | Poor session and state handling; reruns the script on every interaction |
| Gradio | Workable, but weaker multi-turn chat and session primitives |

Chainlit is **mounted into the FastAPI app** rather than run as a second process,
so one `uvicorn` command serves both the UI at `/chainlit` and the JSON API. One
process, one port, one thing to deploy.

Trade-off accepted: less visual control than a custom React frontend. For a
prototype whose interesting parts are retrieval and guardrails, that is the right
place to not spend effort.

---

## Conversation memory — per-thread, summarized past 4,000 tokens

Only the current conversation needs to be in context, per the design brief. State
is per-thread and in-process, keyed by thread id, and older turns are summarized
once history exceeds **4,000 tokens** so the prompt cannot grow without bound.

No cross-session persistence and no vector memory store — both were out of scope,
and a restart clearing threads is acceptable for a prototype. The cost is stated
plainly in the README's limitations rather than hidden.

---

## Chunking

- `CHUNK_MAX_TOKENS = 512` — set by the embedding model's max sequence length,
  not chosen freely. Chunks longer than this get silently truncated at embed time.
- `OCR_CHUNK_TOKENS = 450` with `OCR_CHUNK_OVERLAP = 50` for the OCR-markdown
  splitter — headroom under 512 for the section header prepended to each chunk.
- Tables are split as units where possible rather than mid-row.

The known weakness: `_split_table` does not carry table **headers** onto every
split fragment, which is the root cause of the BSR multi-column rate ambiguity in
the README's limitations. The fix is understood; it was out of scope here.
