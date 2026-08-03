"""Fine-tune google/muril-base-cased for 3-class query-intent classification.

    uv run python scripts/05_train_intent.py [--push-to-hub <repo_id>]

Reads data/datasets/intent_{train,test}.jsonl, saves the model to
models/intent-muril/, writes data/eval/intent_report.md (accuracy, per-class F1,
per-language F1).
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--push-to-hub", default=None, metavar="REPO_ID")
    parser.add_argument("--epochs", type=int, default=4)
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
        learning_rate=2e-5,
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
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    report_path = config.EVAL_DIR / "intent_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{report_path}:\n" + "\n".join(lines))

    trainer.save_model(str(config.INTENT_MODEL_DIR))
    tokenizer.save_pretrained(str(config.INTENT_MODEL_DIR))
    print(f"Model saved to {config.INTENT_MODEL_DIR}")

    if args.push_to_hub:
        model.push_to_hub(args.push_to_hub, token=config.HF_TOKEN)
        tokenizer.push_to_hub(args.push_to_hub, token=config.HF_TOKEN)
        print(f"Pushed to https://huggingface.co/{args.push_to_hub} — "
              f"set INTENT_MODEL_ID={args.push_to_hub} in .env to use it.")


if __name__ == "__main__":
    main()
