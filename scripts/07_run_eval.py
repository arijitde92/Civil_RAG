"""Run the Ragas evaluation over the golden dataset.

    uv run python scripts/07_run_eval.py [--limit N]

Calls the graph directly (fresh thread per item), then scores with Ragas:
  LLMContextRecall (context recall@k), LLMContextPrecisionWithReference
  (context precision@k), ResponseRelevancy (answer relevancy), Faithfulness.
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


def evaluate_with_ragas(runs: list[dict]):
    from langchain_openai import OpenAIEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    from src.rag.llm import get_judge_llm

    dataset = EvaluationDataset.from_list([
        {
            "user_input": r["question"],
            "retrieved_contexts": r["retrieved_contexts"],
            "response": r["response"],
            "reference": r["reference"],
        }
        for r in runs
    ])
    judge = LangchainLLMWrapper(get_judge_llm())
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))
    result = evaluate(
        dataset=dataset,
        metrics=[LLMContextRecall(), LLMContextPrecisionWithReference(),
                 ResponseRelevancy(), Faithfulness()],
        llm=judge,
        embeddings=embeddings,
    )
    return result


def write_report(runs: list[dict], result) -> None:
    import pandas as pd

    df = result.to_pandas()
    meta = pd.DataFrame([{k: r[k] for k in ("id", "language", "source_doc", "hit")} for r in runs])
    df = pd.concat([meta.reset_index(drop=True), df.reset_index(drop=True)], axis=1)
    metric_cols = [c for c in df.columns if c in (
        "context_recall", "llm_context_precision_with_reference",
        "answer_relevancy", "faithfulness")]

    lines = [
        "# RAG Evaluation Report (Ragas)",
        "",
        f"Items: {len(runs)} | k = {config.TOP_K_FINAL} | judge: `{config.EVAL_JUDGE_MODEL}` | "
        f"generator: `{config.RAG_LLM_MODEL}`",
        "",
        "## Overall",
        "| metric | mean |",
        "|---|---|",
    ]
    for col in metric_cols:
        lines.append(f"| {col} | {df[col].mean():.4f} |")
    lines.append(f"| retrieval_hit_rate (deterministic) | {meta['hit'].mean():.4f} |")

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
    args = parser.parse_args()

    items = load_golden()
    if args.limit:
        items = items[: args.limit]
    logging.info("Running pipeline over %d golden items", len(items))
    runs = run_pipeline(items)
    (config.EVAL_DIR / "eval_runs.jsonl").parent.mkdir(parents=True, exist_ok=True)
    with (config.EVAL_DIR / "eval_runs.jsonl").open("w", encoding="utf-8") as fh:
        for r in runs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    result = evaluate_with_ragas(runs)
    write_report(runs, result)


if __name__ == "__main__":
    main()
