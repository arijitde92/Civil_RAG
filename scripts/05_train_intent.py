"""Fine-tune google/muril-base-cased for 3-class query-intent classification.

    uv run python scripts/05_train_intent.py [--push-to-hub <repo_id>]

Reads data/datasets/intent_{train,test}.jsonl, saves the model to
models/intent-muril/, writes data/eval/intent_report.md (accuracy, per-class F1,
per-language F1, per-style accuracy, softmax calibration, and recall of the real
gate on the golden questions).

Read the golden-question recall section first: intent_test.jsonl is a random split
of the pool the generator produced, so a perfect score there is compatible with a
gate that refuses real users. That is not hypothetical — it is what v1 did.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.rag import config

LABELS = ["related", "not_related", "prompt_injection"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
MAX_LEN = 64


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def golden_recall_section() -> list[str]:
    """Recall of the real gate on the golden questions — the only unbiased check.

    intent_test.jsonl is a random split of the same generated pool as the training
    half, so it inherits whatever shortcut the generator baked in: v1 scored 1.0000
    macro-F1 there while refusing 6 of the 52 in-scope golden questions, 3 of them
    as prompt injection, all 6 Romanized Hindi. These questions were written from
    the corpus for the RAG eval, independently of this dataset, and every one of
    them is in scope by construction — so anything other than `related` is a false
    refusal. Runs the full gate (rules + model + thresholds), not bare argmax.
    """
    from collections import Counter

    # Prefer the complete reviewed set; golden_qa.jsonl may be trimmed for a
    # focused ragas run, which would make this check quietly weaker.
    candidates = [config.DATASETS_DIR / "golden_qa.jsonl.full52",
                  config.DATASETS_DIR / "golden_qa.jsonl"]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return ["", "## Golden-question recall", "", "_skipped: no golden_qa.jsonl found_"]

    from src.rag.guards.intent import _classifier, classify

    _classifier.cache_clear()  # the model on disk just changed
    rows = load_jsonl(path)
    decisions = Counter()
    by_language: dict[str, Counter] = defaultdict(Counter)
    refused: list[tuple[str, str, str, float]] = []
    for row in rows:
        label, conf = classify(row["question"])
        decisions[label] += 1
        by_language[row["language"]][label] += 1
        if label != "related":
            refused.append((row["id"], row["language"], label, conf))

    recall = decisions["related"] / len(rows)
    lines = [
        "", "## Golden-question recall (unbiased)", "",
        f"Source: `{path.name}` — {len(rows)} questions, all in scope by construction. "
        "Anything not `related` is a false refusal.", "",
        f"**Recall: {recall:.4f} ({decisions['related']}/{len(rows)})**", "",
        "| language | n | related | not_related | prompt_injection |",
        "|---|---|---|---|---|",
    ]
    for language in sorted(by_language):
        counts = by_language[language]
        n = sum(counts.values())
        lines.append(f"| {language} | {n} | {counts['related']} | {counts['not_related']} "
                     f"| {counts['prompt_injection']} |")
    if refused:
        lines += ["", "Falsely refused:", ""]
        lines += [f"- `{qid}` ({lang}) -> {label} @ {conf:.3f}" for qid, lang, label, conf in refused]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--push-to-hub", default=None, metavar="REPO_ID")
    # 4 epochs at 2e-5 (~180 steps) reached 0.98 macro-F1 by argmax but left
    # eval_loss at 0.88 — barely under ln(3)=1.099, i.e. near-uniform softmax.
    # Every score then fell below INTENT_CONF_THRESHOLD/INJECTION_THRESHOLD and
    # the gate failed open on *every* query, silently disabling the guardrail.
    # More steps at a slightly higher lr sharpen the head without hurting F1.
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    train_rows = load_jsonl(config.DATASETS_DIR / "intent_train.jsonl")
    test_rows = load_jsonl(config.DATASETS_DIR / "intent_test.jsonl")
    print(f"train={len(train_rows)} test={len(test_rows)}")

    tokenizer = AutoTokenizer.from_pretrained(config.INTENT_BASE_MODEL)

    def to_dataset(rows: list[dict]) -> Dataset:
        ds = Dataset.from_list([
            {"text": r["text"], "label": LABEL2ID[r["label"]], "language": r["language"]}
            for r in rows
        ])
        return ds.map(
            lambda batch: tokenizer(batch["text"], truncation=True, max_length=MAX_LEN),
            batched=True,
        )

    train_ds, test_ds = to_dataset(train_rows), to_dataset(test_rows)

    model = AutoModelForSequenceClassification.from_pretrained(
        config.INTENT_BASE_MODEL,
        num_labels=len(LABELS),
        id2label={i: label for label, i in LABEL2ID.items()},
        label2id=LABEL2ID,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro"),
        }

    use_cuda = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=str(config.INTENT_MODEL_DIR.parent / "intent-muril-checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=64,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        fp16=use_cuda,
        logging_steps=20,
        report_to="none",
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    # --- Final evaluation + per-language / per-class breakdown ---------------
    predictions = trainer.predict(test_ds)
    preds = np.argmax(predictions.predictions, axis=-1)
    labels = predictions.label_ids
    languages = [r["language"] for r in test_rows]

    accuracy = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    per_class_f1 = f1_score(labels, preds, average=None, labels=range(len(LABELS)))

    by_language: dict[str, dict[str, list]] = defaultdict(lambda: {"y": [], "p": []})
    for language, y, p in zip(languages, labels, preds):
        by_language[language]["y"].append(y)
        by_language[language]["p"].append(p)

    lines = [
        "# Intent Classifier Report",
        "",
        f"Base model: `{config.INTENT_BASE_MODEL}` | epochs: {args.epochs} | max_len: {MAX_LEN}",
        f"Train/test: {len(train_rows)}/{len(test_rows)}",
        "",
        f"**Test accuracy: {accuracy:.4f} | macro-F1: {macro_f1:.4f}**",
        "",
        "## Per-class F1",
        "| class | F1 |",
        "|---|---|",
    ]
    lines += [f"| {label} | {score:.4f} |" for label, score in zip(LABELS, per_class_f1)]
    lines += ["", "## Per-language", "| language | n | accuracy | macro-F1 |", "|---|---|---|---|"]
    for language in sorted(by_language):
        y, p = by_language[language]["y"], by_language[language]["p"]
        lines.append(
            f"| {language} | {len(y)} | {accuracy_score(y, p):.4f} | "
            f"{f1_score(y, p, average='macro'):.4f} |"
        )
    # Per-style breakdown: the styles are the shortcut probes, so a high overall
    # F1 with a weak `no_doc_name` or `imperative` cell means the model is still
    # keying on document codes / mood rather than on intent.
    styles = [r.get("style", "generic") for r in test_rows]
    by_style: dict[str, dict[str, list]] = defaultdict(lambda: {"y": [], "p": []})
    for style, y, p in zip(styles, labels, preds):
        by_style[style]["y"].append(y)
        by_style[style]["p"].append(p)
    lines += ["", "## Per-style", "| style | n | accuracy |", "|---|---|---|"]
    for style in sorted(by_style):
        y, p = by_style[style]["y"], by_style[style]["p"]
        lines.append(f"| {style} | {len(y)} | {accuracy_score(y, p):.4f} |")

    # Calibration, not just argmax. A previous run hit 0.98 macro-F1 while every
    # softmax score sat near 1/3, so the gate's thresholds never fired and the
    # guardrail was silently disabled. Report where the scores actually sit.
    probs = np.exp(predictions.predictions - predictions.predictions.max(axis=-1, keepdims=True))
    probs = probs / probs.sum(axis=-1, keepdims=True)
    top_prob = probs.max(axis=-1)
    lines += [
        "", "## Calibration",
        f"- mean top-class probability: **{top_prob.mean():.3f}** (1/3 = uninformative)",
        f"- below INTENT_CONF_THRESHOLD ({config.INTENT_CONF_THRESHOLD}): "
        f"**{(top_prob < config.INTENT_CONF_THRESHOLD).mean():.1%}** of test rows "
        f"(these fail open to `related`)",
    ]

    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(config.INTENT_MODEL_DIR))
    tokenizer.save_pretrained(str(config.INTENT_MODEL_DIR))
    print(f"Model saved to {config.INTENT_MODEL_DIR}")

    lines += golden_recall_section()

    report_path = config.EVAL_DIR / "intent_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{report_path}:\n" + "\n".join(lines))

    if args.push_to_hub:
        model.push_to_hub(args.push_to_hub, token=config.HF_TOKEN)
        tokenizer.push_to_hub(args.push_to_hub, token=config.HF_TOKEN)
        print(f"Pushed to https://huggingface.co/{args.push_to_hub} — "
              f"set INTENT_MODEL_ID={args.push_to_hub} in .env to use it.")


if __name__ == "__main__":
    main()
