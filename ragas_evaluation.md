# Ragas Evaluation Report

End-to-end evaluation of the full RAG pipeline — not just retrieval — over a
human-verified golden dataset, scored with [Ragas](https://docs.ragas.io/).

Every item is run through the **complete LangGraph pipeline** (intent gate →
language detection → hybrid retrieval → rerank → confidence gate → generation →
verification) on a fresh conversation thread, exactly as a real user query would
be. The metrics score what the user would actually have received.

---

## How the golden dataset was built

**Three stages: AI-generated → human-verified → hand-curated for coverage.**

### Stage 1 — AI generation (64 items)

`scripts/06_gen_golden_dataset.py` samples chunks stratified across all six
documents — deliberately including `table` and `figure_caption` chunks, not just
clean prose — and an LLM writes one question/answer pair per sampled chunk, with
query languages round-robined across `en` / `hi` / `hi_latn` / `mixed`.

Each item records the source document, page numbers, and the **exact source chunk
id**, which is what makes the deterministic hit-rate metric possible.

Output: `data/datasets/golden_qa.jsonl.raw` — **64 items**.

### Stage 2 — Human verification (52 kept, 12 dropped)

A **mandatory manual review pass**. The acceptance criterion: *the question must
be answerable from its source chunk alone, and must concern document content
rather than scan artifacts or publisher boilerplate.*

**12 items were dropped.** The reasons are instructive about what LLM-generated
eval data gets wrong on a scanned corpus — full log in
`data/datasets/golden_qa_review_notes.md`:

| Failure mode | Examples | Count |
|---|---|---|
| OCR garbage treated as content | garbled chart headers (`DAL/HAR SPACINO`), `0-00 and 20228` as a reference answer, `150 cm` slab thickness that is really `15.0 cm` | 4 |
| Scan artifacts, not document content | drishtiias.com website logo, RTI Act scan stamp (Public.Resource.Org), a handwritten date on a signature stamp | 4 |
| Reference not supported by the chunk | "quick sand, loose fills" and "200 times the rent" appear nowhere in their source chunks | 2 |
| Empty or malformed premise | a table of entirely empty cells; a question asking for "IS 13920 headquarters" when the source lists BIS branch offices | 2 |

Output: `data/datasets/golden_qa.jsonl.full52` — **52 items**
(`en` 14 · `hi` 13 · `hi_latn` 14 · `mixed` 11; by chunk type: 43 text, 7 table,
2 figure caption).

This 52-item set is retained and is the right set for **statistical** work like
threshold calibration.

### Stage 3 — Curated coverage matrix (8 items)

The 52-item set is unbalanced by construction — 28 of its 52 items come from the
BSR alone, because chunk sampling follows corpus size. For evaluation, a set that
is 54% one document mostly measures that document.

So the shipped evaluation set is **hand-picked to span the full
query-language × document-type matrix**, per
[`plans/human_verified_golden_dataset.txt`](plans/human_verified_golden_dataset.txt).
Each of the hard combinations appears at least once:

| id | Query language | Source document | Document type | Chunk type |
|---|---|---|---|---|
| `golden-005` | mixed | PMGSY-III summary | **Hindi**, selectable text | text |
| `golden-020` | en | PMGSY-III guidelines | **Hindi**, image-only scan | **table** |
| `golden-006` | en | CPWD GCC 2020 | English, selectable text | **table** |
| `golden-027` | **hi** | CPWD GCC 2020 | English, selectable text | text |
| `golden-007` | **hi** | SP 16:1980 | English, image-only scan, poor quality | text |
| `golden-016` | **hi_latn** | RHB BSR 2024 | English, image-only scan, dense tables | text |
| `golden-038` | **hi_latn** | IS 13920:1993 | English, image-only scan | text |
| `golden-040` | en | IS 13920:1993 | English, image-only scan | text |

The cross-language cases are the point: a **Hindi** question answered from an
**English** contract (`golden-027`), an **English** question answered from a
**Hindi** scan (`golden-020`), and **Hinglish** questions against English scans
(`golden-016`, `golden-038`). These are the retrievals that fail if the shared
embedding space does not work.

Output: `data/datasets/golden_qa.jsonl` — **8 items**, the active evaluation set.

---

## Metrics

| Requested metric | Ragas implementation | Judged by |
|---|---|---|
| Context recall@k | `LLMContextRecall` | LLM |
| Context precision@k | `LLMContextPrecisionWithReference` | LLM |
| Answer relevancy | `ResponseRelevancy` | LLM |
| Faithfulness | `Faithfulness` | LLM |
| Retrieval hit rate | source chunk id ∈ retrieved ids | **deterministic** |

**Judge: `gpt-4.1-mini`** — deliberately a different model family from the
`Qwen/Qwen3-32B` generator. A model grading its own output inflates scores.

The deterministic hit-rate is included precisely because the other four are all
LLM-judged. When a judge misbehaves, one non-judgemental number remains
trustworthy.

`k = 6` (`TOP_K_FINAL`), measured over the **final** reranked context.

---

## Results

Source: `data/eval/ragas_report.md` · per-item detail in
`data/eval/ragas_per_item.csv`.

**Items: 8 | k = 6 | judge `gpt-4.1-mini` | generator `Qwen/Qwen3-32B`**

| Metric | Mean | Items scored |
|---|---|---|
| Context recall | **0.8125** | 8/8 |
| Retrieval hit rate (deterministic) | **0.8750** | 8/8 |
| Answer relevancy | 0.7060 | ⚠️ 2/8 |
| Faithfulness | 0.5643 | 8/8 |
| Context precision (with reference) | 1.0000 | ⚠️ 1/8 |

### Per language

| Language | n | Context recall | Answer relevancy | Faithfulness | Hit rate |
|---|---|---|---|---|---|
| `en` | 3 | 0.833 | 1.000 | 0.516 | **1.000** |
| `hi` | 2 | 0.500 | — | 0.500 | 0.500 |
| `hi_latn` | 2 | **1.000** | 0.412 | 0.583 | **1.000** |
| `mixed` | 1 | **1.000** | — | 0.800 | **1.000** |

### Per document

| Document | n | Context recall | Faithfulness | Hit rate |
|---|---|---|---|---|
| IS 13920:1993 | 2 | 1.000 | 0.417 | 1.000 |
| PMGSY-III guidelines (HI scan) | 1 | 1.000 | 0.500 | 1.000 |
| PMGSY-III summary (HI) | 1 | 1.000 | 0.800 | 1.000 |
| RHB BSR 2024 | 1 | 1.000 | 0.667 | 1.000 |
| CPWD GCC 2020 | 2 | 0.750 | 0.607 | 1.000 |
| **SP 16:1980** | 1 | **0.000** | 0.500 | **0.000** |

---

## Reading these numbers honestly

**Retrieval works; generation faithfulness is the weak link.** Hit rate 0.875 and
context recall 0.8125 say the right chunks are usually being found. Faithfulness
0.5643 says the generated answers drift from those chunks more often than they
should. That ordering is the single most useful signal here — effort belongs in
generation and verification, not retrieval.

**Cross-lingual retrieval is confirmed working.** `hi_latn` and `mixed` both score
1.000 context recall and 1.000 hit rate. A Hinglish question retrieving the right
passage out of an English scan is the core claim of the design, and it holds.

**SP 16 fails completely — and this is the expected result.** It scores 0.000 on
both recall and hit rate. SP 16 was included in the corpus *because* its scan is
poor. PP-DocLayout-L frequently classifies its dense tables as `image`/`chart`
rather than `table`, so 121 of the corpus's 185 figure captions come from this one
document — much of it reaches the index as a vision-model caption rather than
table markdown. Retrieval cannot recover a specific chart value from a prose
caption. One item is one item, but this failure is structural, not noise.

**Hindi is the weakest language mode** (0.500 recall, 0.500 hit rate on n=2),
consistent with the known OCR issue: Devanagari recognition drops some matras, so
Hindi keyword search underperforms Hindi vector search.

---

## Caveats — read before quoting any of this

1. **n = 8.** This is a coverage matrix, not a statistical sample. Per-language
   and per-document cells hold 1–3 items each. Treat every number as directional.

2. **Two metrics are barely populated.** Context precision scored **1 of 8** items
   and answer relevancy **2 of 8**; the rest returned `NaN` and are excluded from
   the mean. A 1.000 average over a single item is not a 1.000 metric. Only
   context recall, faithfulness and hit rate have full coverage.

3. **`ResponseRelevancy` is under-sampled by design failure.** The judge returns 1
   generation where Ragas requests 3 (`LLM returned 1 generations instead of
   requested 3`), making it a single-sample estimate and noisier than intended.
   The other metrics are unaffected.

4. **Judge variance is real.** Four of five metrics are LLM-judged. The
   deterministic hit-rate is the only one immune to it.

5. **Cached pipeline runs go stale.** `data/eval/eval_runs.jsonl` caches graph
   outputs so scoring can be retried cheaply. **Re-run with `--rerun-pipeline`
   after any index rebuild**, or you will score old answers against a new index.

---

## Reproducing

```bash
uv run python scripts/07_run_eval.py                    # reuses cached pipeline runs
uv run python scripts/07_run_eval.py --rerun-pipeline   # required after an index rebuild
uv run python scripts/07_run_eval.py --limit 3          # quick smoke run
```

Requires `OPENAI_API_KEY` (the judge). Writes `data/eval/ragas_report.md` and
`data/eval/ragas_per_item.csv`.

To evaluate against the full 52-item set instead of the curated matrix, point the
script at `golden_qa.jsonl.full52` — expect a much longer run (52 graph
invocations plus 4 judged metrics each) and results dominated by the BSR.

**Concurrency note:** Ragas is configured with
`RunConfig(timeout=900, max_workers=64, max_retries=5)`. Those values are
deliberate and counter-intuitive — narrowing the worker pool makes throughput
*worse*, not better, because outer jobs block on inner calls drawing from the same
pool. The full diagnosis is in
[`challenges_faced.md`](challenges_faced.md#ragas-concurrency--worker-starvation-not-slowness).
