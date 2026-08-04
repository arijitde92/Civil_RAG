"""Run the Ragas evaluation over the golden dataset.

    uv run python scripts/07_run_eval.py [--limit N]

Calls the graph directly (fresh thread per item), then scores with the Ragas
`metrics.collections` API, one item and one metric at a time: ContextRecall
(context recall@k), ContextPrecision (context precision@k), AnswerRelevancy,
Faithfulness. See evaluate_with_ragas() for why not the legacy metrics.
Judge LLM: OpenAI (EVAL_JUDGE_MODEL) — independent from the Qwen generator.
Also reports deterministic retrieval hit-rate vs the golden source_chunk_ids.

Output: data/eval/ragas_report.md (+ per-item scores CSV)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag import config

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def load_golden() -> list[dict]:
    path = config.DATASETS_DIR / "golden_qa.jsonl"
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_pipeline(items: list[dict]) -> list[dict]:
    from langchain_core.messages import HumanMessage

    from src.rag.graph.build import get_compiled_graph

    graph = get_compiled_graph()
    runs = []
    for i, item in enumerate(items, 1):
        state = graph.invoke(
            {"messages": [HumanMessage(content=item["question"])]},
            config={"configurable": {"thread_id": f"eval-{uuid.uuid4()}"}},
        )
        chunks = state.get("chunks", [])
        runs.append({
            **item,
            "response": state.get("final_answer", ""),
            "retrieved_contexts": [c["text"] for c in chunks],
            "retrieved_chunk_ids": [c["chunk_id"] for c in chunks],
            "confidence_badge": state.get("confidence_badge", ""),
            "hit": bool(set(item["source_chunk_ids"]) & {c["chunk_id"] for c in chunks}),
        })
        logging.info("[%d/%d] %s hit=%s badge=%s", i, len(items), item["id"],
                     runs[-1]["hit"], runs[-1]["confidence_badge"])
    return runs


METRIC_COLS = ("context_recall", "context_precision",
               "answer_relevancy", "faithfulness")
JUDGE_TIMEOUT_S = 300    # per HTTP call to the judge, enforced by the OpenAI client
# Must stay >= 1, and not only for 429s/5xx. Each metric.score() runs its own
# asyncio.run(), so the previous call's event loop is already closed by the time
# the next one starts and the client's pooled connection is stale. Measured: the
# first request of every call after the first logs one "Retrying request to
# /chat/completions" and then succeeds. At max_retries=0 that becomes a hard
# failure on every metric but the first.
JUDGE_MAX_RETRIES = 3


def _hms(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:d}:{secs:02d}"


def evaluate_with_ragas(runs: list[dict]):
    """Score cached runs with the ragas *collections* metrics, one at a time.

    Deliberately not the legacy `ragas.metrics` + `evaluate()` path. Legacy
    metrics prompt for free text, run `extract_json`, and on a parse failure fire
    a *recursive* `fix_output_format` judge call (prompt/pydantic_prompt.py) on
    top of RunConfig's own retries. On this corpus — Devanagari and mixed-script
    contexts, which is exactly what breaks free-text JSON extraction — that loop
    starved context precision: every one of its jobs blew past even a 1800 s
    ceiling and the metric came back all-NaN, twice.

    Collections metrics call `llm.agenerate(prompt, PydanticModel)` through
    instructor, so the schema is enforced by the API and there is no repair
    recursion. `evaluate()` could not drive them anyway: it type-gates on the
    legacy `Metric` base (evaluation.py:132) and these subclass `SimpleBaseMetric`.
    Using them also retires the ResponseRelevancy caveat — AnswerRelevancy issues
    `strictness` separate calls instead of asking one call for n=3 generations, so
    the score is a real 3-sample mean.

    Execution is strictly sequential: one item, one metric, one at a time. That
    trades wall time for a run you can read top to bottom — each score is
    attributable to the log lines directly above it, and a stall is obviously a
    stall rather than a stuck slot in a worker pool. `metric.score()` is ragas'
    sync entry point; note it wraps `asyncio.run(ascore(...))` internally, and
    that inner path calls `agenerate`, which raises TypeError on a sync client
    (llms/base.py:1092) — so the client stays AsyncOpenAI even though nothing
    here is concurrent. Timeouts are the client's job now: one HTTP-level ceiling
    per call plus retries, instead of a wall-clock budget per (item, metric).
    """
    import time

    import pandas as pd

    from src.rag.eval_compat import install_ragas_compat

    install_ragas_compat()  # must run before any ragas import

    from openai import AsyncOpenAI
    from ragas.embeddings import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    if not config.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY missing from .env — required for the Ragas judge.")
    client = AsyncOpenAI(api_key=config.OPENAI_API_KEY,
                         timeout=JUDGE_TIMEOUT_S, max_retries=JUDGE_MAX_RETRIES)
    judge = llm_factory(config.EVAL_JUDGE_MODEL, client=client)
    embeddings = embedding_factory(
        "openai", model="text-embedding-3-small", client=client, interface="modern")

    # (column, metric, score kwargs) — each metric takes a different subset.
    specs = [
        ("context_recall", ContextRecall(llm=judge),
         ("user_input", "retrieved_contexts", "reference")),
        ("context_precision", ContextPrecision(llm=judge),
         ("user_input", "reference", "retrieved_contexts")),
        ("answer_relevancy", AnswerRelevancy(llm=judge, embeddings=embeddings),
         ("user_input", "response")),
        ("faithfulness", Faithfulness(llm=judge),
         ("user_input", "response", "retrieved_contexts")),
    ]

    total = len(runs) * len(specs)
    done = 0
    failures = 0
    started = time.monotonic()
    scores: list[dict] = []

    logging.info("Scoring %d items x %d metrics = %d judge jobs, sequentially",
                 len(runs), len(specs), total)

    for item_no, run in enumerate(runs, 1):
        row = {
            "user_input": run["question"],
            "retrieved_contexts": run["retrieved_contexts"],
            "response": run["response"],
            "reference": run["reference"],
        }
        record = dict(row)
        logging.info("--- item %d/%d  %s  (%s, %d contexts) ---",
                     item_no, len(runs), run["id"], run["language"],
                     len(run["retrieved_contexts"]))

        for col, metric, argnames in specs:
            job_started = time.monotonic()
            try:
                result = metric.score(**{a: row[a] for a in argnames})
                value = float(result.value)
            except Exception as exc:  # one bad job must not void the whole report
                logging.warning("    %s %s failed: %s: %s",
                                run["id"], col, type(exc).__name__, exc)
                value = float("nan")
                failures += 1
            record[col] = value

            done += 1
            elapsed = time.monotonic() - started
            eta = (elapsed / done) * (total - done)
            logging.info("    [%2d/%d] %-32s = %6.3f   %5.1fs | elapsed %s | eta %s",
                         done, total, col, value, time.monotonic() - job_started,
                         _hms(elapsed), _hms(eta))
        scores.append(record)

    logging.info("Scored %d/%d jobs in %s (%d failed -> NaN)",
                 total - failures, total, _hms(time.monotonic() - started), failures)
    return pd.DataFrame(scores)


def write_report(runs: list[dict], df) -> None:
    import pandas as pd

    meta = pd.DataFrame([{k: r[k] for k in ("id", "language", "source_doc", "hit")} for r in runs])
    df = pd.concat([meta.reset_index(drop=True), df.reset_index(drop=True)], axis=1)
    metric_cols = [c for c in METRIC_COLS if c in df.columns]

    lines = [
        "# RAG Evaluation Report (Ragas)",
        "",
        f"Items: {len(runs)} | k = {config.TOP_K_FINAL} | judge: `{config.EVAL_JUDGE_MODEL}` | "
        f"generator: `{config.RAG_LLM_MODEL}`",
        "",
        "## Overall",
        # n_scored guards the trap this eval has already fallen into twice: a
        # metric whose jobs mostly failed still prints a confident-looking mean.
        "| metric | mean | n scored |",
        "|---|---|---|",
    ]
    for col in metric_cols:
        lines.append(f"| {col} | {df[col].mean():.4f} | {int(df[col].notna().sum())}/{len(df)} |")
    lines.append(f"| retrieval_hit_rate (deterministic) | {meta['hit'].mean():.4f} | {len(df)}/{len(df)} |")

    for group_col, title in (("language", "Per language"), ("source_doc", "Per document")):
        lines += ["", f"## {title}", "| group | n | " + " | ".join(metric_cols) + " | hit_rate |",
                  "|" + "---|" * (len(metric_cols) + 3)]
        for value, group in df.groupby(group_col):
            cells = " | ".join(f"{group[c].mean():.3f}" for c in metric_cols)
            lines.append(f"| {value} | {len(group)} | {cells} | {group['hit'].mean():.3f} |")

    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (config.EVAL_DIR / "ragas_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    df.to_csv(config.EVAL_DIR / "ragas_per_item.csv", index=False)
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rerun-pipeline", action="store_true",
                        help="ignore a cached data/eval/eval_runs.jsonl and re-invoke the graph")
    args = parser.parse_args()

    items = load_golden()
    if args.limit:
        items = items[: args.limit]

    # Resume-safe like the rest of the pipeline: the graph runs are the slow,
    # deterministic-ish half (~10 min for 52 items) while ragas scoring is the
    # part that needs retrying after a judge/timeout failure. Don't redo both.
    runs_path = config.EVAL_DIR / "eval_runs.jsonl"
    cached = []
    if runs_path.exists() and not args.rerun_pipeline:
        with runs_path.open(encoding="utf-8") as fh:
            cached = [json.loads(line) for line in fh if line.strip()]
    if cached and len(cached) == len(items):
        logging.info("Reusing %d cached pipeline runs from %s (--rerun-pipeline to refresh)",
                     len(cached), runs_path)
        runs = cached
    else:
        logging.info("Running pipeline over %d golden items", len(items))
        runs = run_pipeline(items)
        runs_path.parent.mkdir(parents=True, exist_ok=True)
        with runs_path.open("w", encoding="utf-8") as fh:
            for r in runs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    df = evaluate_with_ragas(runs)
    write_report(runs, df)


if __name__ == "__main__":
    main()
