"""Query-intent gate backed by the fine-tuned MuRIL classifier.

Labels: related | not_related | prompt_injection.
Decision policy (plans/guardrails.txt):
  - empty / overlong / non-text queries -> not_related (code, not model)
  - prompt_injection at score >= INJECTION_THRESHOLD -> refuse
  - otherwise top label, but below INTENT_CONF_THRESHOLD fail OPEN to related
    (the retrieval-confidence gate catches truly out-of-scope queries later).
Before the model is trained the gate degrades to allow-all with a warning.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from src.rag import config

LABELS = ("related", "not_related", "prompt_injection")


@lru_cache(maxsize=1)
def _classifier():
    try:
        import torch
        from transformers import pipeline

        source = config.INTENT_MODEL_ID
        if Path(source).is_dir() and not (Path(source) / "config.json").exists():
            raise FileNotFoundError(f"no trained model at {source}")
        return pipeline(
            "text-classification",
            model=source,
            device=0 if torch.cuda.is_available() else -1,
            top_k=None,
        )
    except Exception as exc:
        logging.warning("Intent classifier unavailable (%s) — gate degrades to allow-all", exc)
        return None


def classify(query: str) -> tuple[str, float]:
    """Return (decision_label, confidence). decision_label is what the graph acts on."""
    text = (query or "").strip()
    if not text or len(text) > config.MAX_QUERY_CHARS:
        return "not_related", 1.0

    clf = _classifier()
    if clf is None:
        return "related", 0.0

    scores = {row["label"]: row["score"] for row in clf(text[:1000])[0]}
    injection = scores.get("prompt_injection", 0.0)
    if injection >= config.INJECTION_THRESHOLD:
        return "prompt_injection", injection

    top_label = max(scores, key=scores.get)
    top_score = scores[top_label]
    if top_score < config.INTENT_CONF_THRESHOLD:
        return "related", top_score  # fail open
    return top_label, top_score
