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

### Stage 3 — Curated coverage matrix (12 items)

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
| `golden-014` | en | CPWD GCC 2020 | English, selectable text | **table** |
| `golden-026` | en | CPWD GCC 2020 | English, selectable text | text |
| `golden-027` | **hi** | CPWD GCC 2020 | English, selectable text | text |
| `golden-007` | **hi** | SP 16:1980 | English, image-only scan, poor quality | text |
| `golden-016` | **hi_latn** | RHB BSR 2024 | English, image-only scan, dense tables | text |
| `golden-023` | en | RHB BSR 2024 | English, image-only scan, dense tables | text |
| `golden-038` | **hi_latn** | IS 13920:1993 | English, image-only scan | text |
| `golden-040` | en | IS 13920:1993 | English, image-only scan | text |
| `golden-010` | en | IS 13920 Fig. 8 diagram | English, **standalone image** | **figure caption** |

The cross-language cases are the point: a **Hindi** question answered from an
**English** contract (`golden-027`), an **English** question answered from a
**Hindi** scan (`golden-020`), and **Hinglish** questions against English scans
(`golden-016`, `golden-038`). These are the retrievals that fail if the shared
embedding space does not work.

`golden-010` is the one item whose evidence exists *only* as a vision-model
caption — there is no text layer behind it at all. It is the direct test of
whether the captioning path in ingestion produces retrievable content.

Output: `data/datasets/golden_qa.jsonl` — **12 items**, the active evaluation set
(`en` 7 · `hi` 2 · `hi_latn` 2 · `mixed` 1; by chunk type: 8 text, 3 table,
1 figure caption; 7 of the 8 corpus documents represented).

The four items added in the last revision (`golden-010`, `-014`, `-023`, `-026`)
are all `en`, which **tilts the language balance toward English** — 7 of 12,
against 3 of 8 before. They were chosen for document and chunk-type coverage
(the standalone diagram, a second GCC table, a BSR text chunk), so the per-language
cells for `hi` / `hi_latn` / `mixed` are no larger than they were. Read the
per-language table with that in mind.

---

## Metrics

| Requested metric | Ragas implementation | Judged by |
|---|---|---|
| Context recall@k | `metrics.collections.ContextRecall` | LLM |
| Context precision@k | `metrics.collections.ContextPrecision` | LLM |
| Answer relevancy | `metrics.collections.AnswerRelevancy` | LLM |
| Faithfulness | `metrics.collections.Faithfulness` | LLM |
| Retrieval hit rate | source chunk id ∈ retrieved ids | **deterministic** |

These are the **`ragas.metrics.collections`** metrics, not the legacy
`ragas.metrics` + `evaluate()` path. Collections metrics call
`llm.agenerate(prompt, PydanticModel)` through instructor, so the response schema
is enforced by the API. The legacy metrics prompt for free text and, on a parse
failure, fire a *recursive* `fix_output_format` judge call — which on this corpus
(Devanagari and mixed-script contexts, precisely what breaks free-text JSON
extraction) starved context precision until it returned all-`NaN`. Switching
metric families is what moved that metric from 1-of-8 scored to 12-of-12. The
reasoning is documented at length in `evaluate_with_ragas()`
([`scripts/07_run_eval.py`](scripts/07_run_eval.py)).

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

**Items: 12 | k = 6 | judge `gpt-4.1-mini` | generator `Qwen/Qwen3-32B`**

| Metric | Mean | Items scored |
|---|---|---|
| Retrieval hit rate (deterministic) | **0.9167** | 12/12 |
| Context precision (with reference) | **0.9416** | 12/12 |
| Answer relevancy | **0.8488** | 12/12 |
| Context recall | 0.7639 | 12/12 |
| Faithfulness | 0.6631 | 12/12 |

**All five metrics are now fully populated.** In the previous 8-item run, context
precision scored 1 item and answer relevancy 2; the rest returned `NaN`. Moving to
the collections metrics (see [Metrics](#metrics)) removed those failures, so every
mean below is over its full group rather than a surviving subset.

### Per language

| Language | n | Context recall | Context precision | Answer relevancy | Faithfulness | Hit rate |
|---|---|---|---|---|---|---|
| `en` | 7 | 0.810 | **0.982** | **0.955** | 0.670 | **1.000** |
| `hi` | 2 | 0.250 | 0.819 | 0.710 | 0.550 | 0.500 |
| `hi_latn` | 2 | **1.000** | 0.892 | 0.600 | 0.583 | **1.000** |
| `mixed` | 1 | **1.000** | **1.000** | 0.883 | **1.000** | **1.000** |

### Per document

| Document | n | Context recall | Context precision | Answer relevancy | Faithfulness | Hit rate |
|---|---|---|---|---|---|---|
| PMGSY-III guidelines (HI scan) | 1 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 |
| PMGSY-III summary (HI) | 1 | 1.000 | 1.000 | 0.883 | 1.000 | 1.000 |
| RHB BSR 2024 | 2 | 1.000 | 0.983 | 0.894 | 0.667 | 1.000 |
| IS 13920 Fig. 8 (standalone diagram) | 1 | 1.000 | 1.000 | 0.958 | 0.667 | 1.000 |
| IS 13920:1993 | 2 | 0.750 | 0.908 | 0.706 | **0.250** | 1.000 |
| CPWD GCC 2020 | 4 | 0.667 | 0.969 | 0.908 | 0.839 | 1.000 |
| **SP 16:1980** | 1 | **0.000** | 0.639 | 0.511 | 0.600 | **0.000** |

---

## Reading these numbers honestly

**Retrieval works; generation faithfulness is the weak link.** Hit rate 0.9167 and
context precision 0.9416 say the right chunks are being found and are not buried
under noise. Faithfulness 0.6631 says the generated answers still drift from those
chunks more often than they should. That ordering is the single most useful signal
here — effort belongs in generation and verification, not retrieval. It has
survived a change of eval set *and* a change of metric implementation, which is
the strongest form this claim has held in.

**Precision is now measured, and it is high.** 0.9416 over 12/12 items means the
reranker is not padding the top-6 with irrelevant chunks — the earlier report
could not support that statement at all, since the metric scored one item.

**Cross-lingual retrieval is confirmed working.** `hi_latn` and `mixed` both score
1.000 context recall and 1.000 hit rate. A Hinglish question retrieving the right
passage out of an English scan is the core claim of the design, and it holds.

**The captioning path is retrievable.** `golden-010` — a question whose only
evidence is a vision-model caption of a standalone diagram, with no text layer
behind it — scores 1.000 recall, 1.000 precision and 0.958 relevancy. Captions
work as index content *when the caption is the natural representation of the
region*. That is the useful contrast with SP 16 below, where captions stand in for
tables they cannot represent.

**SP 16 fails completely — and this is the expected result.** It scores 0.000 on
both recall and hit rate, and drags its context precision to 0.639, the lowest
cell in the table. SP 16 was included in the corpus *because* its scan is poor.
PP-DocLayout-L frequently classifies its dense tables as `image`/`chart` rather
than `table`, so 121 of the corpus's 185 figure captions come from this one
document — much of it reaches the index as a vision-model caption rather than
table markdown. Retrieval cannot recover a specific chart value from a prose
caption. One item is one item, but this failure is structural, not noise.

**Hindi is the weakest language mode** (0.250 recall, 0.500 hit rate on n=2, both
down from the previous run), consistent with the known OCR issue: Devanagari
recognition drops some matras, so Hindi keyword search underperforms Hindi vector
search. Note that one of those two items *is* the SP 16 failure — with n=2, the
`hi` row and the SP 16 row are largely the same finding counted twice.

**IS 13920 faithfulness collapsed to 0.250**, driven by `golden-040` scoring
**0.000** faithfulness while simultaneously scoring 1.000 answer relevancy and
retrieving the correct chunk. An answer that is on-topic, well-formed, drawn from
the right context and still ungrounded is exactly the failure the verifier layer
exists to catch, and here it did not. This is the most actionable single item in
the run.

---

## Caveats — read before quoting any of this

1. **n = 12.** This is a coverage matrix, not a statistical sample. Per-language
   and per-document cells hold 1–7 items each, and five of the eleven cells hold
   exactly 1. Treat every number as directional.

2. **The set is English-heavy.** 7 of 12 items are `en`, against 2 `hi`, 2
   `hi_latn` and 1 `mixed`. The overall means are therefore weighted toward the
   language mode the system handles best; the per-language table is the honest
   view, and its non-`en` rows are the small ones.

3. **Judge variance is real.** Four of five metrics are LLM-judged. The
   deterministic hit-rate is the only one immune to it.

4. **Cached pipeline runs go stale.** `data/eval/eval_runs.jsonl` caches graph
   outputs so scoring can be retried cheaply, and the cache is matched to the
   dataset only by *row count* — it carries no ids. **Re-run with
   `--rerun-pipeline` after any index rebuild or any change to
   `golden_qa.jsonl`**, or you will score old answers against a new index.

Two caveats from the previous report are **retired**, not merely improved: the
sparse-`n` warning (context precision at 1 of 8, answer relevancy at 2 of 8) and
the `ResponseRelevancy` under-sampling note (`LLM returned 1 generations instead
of requested 3`). Both were artifacts of the legacy metrics. `AnswerRelevancy`
in the collections API issues `strictness` separate calls rather than requesting
n=3 generations from one call, so the score is a genuine multi-sample mean.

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

**Execution note:** scoring is now **strictly sequential** — one item, one metric,
one judge call at a time — with the ceiling enforced per HTTP call by the OpenAI
client (`JUDGE_TIMEOUT_S = 300`, `JUDGE_MAX_RETRIES = 3`) rather than by a Ragas
`RunConfig` worker pool. This supersedes the earlier
`RunConfig(timeout=900, max_workers=64, max_retries=5)` tuning: the collections
metrics each run their own `asyncio.run()`, so there is no shared pool left to
starve. It trades wall time for a run that can be read top to bottom, where each
score is attributable to the log lines directly above it. The worker-starvation
diagnosis that motivated the old settings is still in
[`challenges_faced.md`](challenges_faced.md#ragas-concurrency--worker-starvation-not-slowness)
as history.

`JUDGE_MAX_RETRIES` must stay ≥ 1, and not only for 429s: because each
`metric.score()` opens and closes its own event loop, the client's pooled
connection is stale by the next call. Every metric after the first logs one
retry and then succeeds. At `max_retries=0` that is a hard failure on all but the
first metric.
