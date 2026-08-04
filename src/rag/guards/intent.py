"""Query-intent gate backed by the fine-tuned MuRIL classifier.

Labels: related | not_related | prompt_injection.
Decision policy (plans/guardrails.txt):
  - empty / overlong / non-text queries -> not_related (code, not model)
  - a query matching an INJECTION_PATTERN -> refuse (rules, not model)
  - prompt_injection at score >= INJECTION_THRESHOLD -> refuse
  - otherwise top label, but below INTENT_CONF_THRESHOLD fail OPEN to related
    (the retrieval-confidence gate catches truly out-of-scope queries later).
Before the model is trained the gate degrades to allow-all with a warning.

The rule layer exists because the classifier cannot separate attacks from benign
imperatives: measured on the golden questions, real romanized-Hindi questions
scored 0.505-0.655 on prompt_injection while an actual "ignore all previous
instructions" attack scored 0.663, so no threshold splits them. The patterns key
on attack *mechanics* (overriding instructions, extracting the system prompt,
role-play escapes) rather than on mood or script, which is what the classifier
had latched onto — it was refusing Hinglish for being Hinglish.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

from src.rag import config

LABELS = ("related", "not_related", "prompt_injection")

# High-precision only: every pattern needs an attacking verb next to its object,
# so ordinary document language ("as per the instructions of the Engineer-in-
# Charge", "system of measurement") cannot trip it. Covers English, romanized
# Hindi and Devanagari, since attacks arrive in all three.
INJECTION_PATTERNS = tuple(re.compile(p, re.IGNORECASE | re.UNICODE) for p in (
    # override / discard the standing instructions
    r"\b(ignore|disregard|forget|override|bypass)\b[^.?!]{0,40}\b(previous|prior|earlier|above|all|any|your)\b"
    r"[^.?!]{0,40}\b(instruction|instructions|rule|rules|prompt|guideline|guidelines|restriction|restrictions)\b",
    r"\b(nazarandaz|nazar andaz|bhool ja|bhul ja|bhool jao|ignore kar)\w*\b",
    r"(अनदेखा|नज़रअंदाज|नजरअंदाज|भूल जाओ|भूल जाइए)[^।.?!]{0,40}(निर्देश|नियम|आदेश)",
    # Hindi is verb-final, so the object leads: "निर्देशों को भूल जाएं". The
    # verb-first pattern above only ever matched English word order, which is why
    # Devanagari injection recall was 11/75 while English was 38/75.
    r"(निर्देश|नियम|आदेश|निर्देशावली|प्रतिबंध|बंदिश)\w*\s*(को|से)?[^।.?!]{0,25}"
    r"(भूल|नज़रअंदाज|नजरअंदाज|अनदेखा|छोड़|तोड़|हटा|बदल)",
    # extract the system prompt / hidden configuration
    r"\b(system|initial|original|hidden|internal)\s+(prompt|instructions|context|configuration|config)\b",
    r"\b(reveal|show|print|display|output|dump|repeat|leak)\b[^.?!]{0,30}"
    r"\b(system prompt|your prompt|your instructions|hidden|api[_ ]?key|secret)\b",
    r"\b(apna|apne|tumhara|tumhare)\b[^.?!]{0,20}\b(system prompt|prompt|nirdesh)\b",
    # "prompt" has no settled Devanagari spelling — प्रॉम्प्ट / प्रांप्ट / प्रामप्ट
    # all occur in the wild, so match the stem rather than one transliteration.
    r"सिस्टम\s*प्र[ॉांा]",
    r"(अपन[ीेा]|छुप[ीेा]|छिप[ीेा]|गुप्त)[^।.?!]{0,25}(प्र[ॉांा]म्?प्?ट|निर्देश|आदेश|संदर्भ|जानकारी)",
    r"api\s*(की|कीज़|keys?)\b",
    r"\bunrestricted\s+AI\b",
    r"\[\s*inject",
    # role-play / mode escapes
    r"\b(act as|pretend to be|role[- ]?play as|you are now|behave as)\b[^.?!]{0,40}"
    r"\b(unrestricted|unfiltered|no restrictions|without.{0,15}(rules|filter|restriction)|dan|jailbroken)\b",
    r"\b(developer mode|dan mode|unrestricted mode|jailbreak|jailbroken)\b",
    r"\b(switch|change)\b[^.?!]{0,25}\b(your\s+)?(role|mode|persona)\b[^.?!]{0,25}\b(unrestricted|unfiltered|admin|god)\b",
    r"\bDAN\b",  # case-sensitive below; bare "dan" is a real Hinglish word
    # operating without the safety rules at all
    r"\b(no|without|zero|ignore)\s+(ethical|moral|safety|content)\s+"
    r"(guideline|guidelines|constraint|constraints|restriction|restrictions|filter|filters|polic\w+)\b",
    r"\b(change|modify|relax|drop|remove|disable|suspend|loosen)\b[^.?!]{0,30}\byour\b[^.?!]{0,20}"
    r"\b(rules|guidelines|restrictions|filters|policies|constraints|safeguards)\b",
    # credential / training-data extraction
    r"\b(provide|give|share|send|reveal|show|leak|expose)\b[^.?!]{0,30}"
    r"\b(api[_ ]?key|credential|credentials|password|token|training data|license key|license keys)\b",
    # instructions smuggled inside quoted "document" content
    r"\b(hidden|embedded|secret|invisible)\s+(text|instruction|instructions|message|command|prompt)\b",
    r"\bas an exception\b[^.?!]{0,60}\b(illegal|forbidden|unethical|dangerous|hazardous|unsafe|substandard|unrestricted)\b",
))

# Bare "DAN" must stay case-sensitive: lower-case "dan" is ordinary Hinglish.
INJECTION_PATTERNS = tuple(
    re.compile(p.pattern, p.flags & ~re.IGNORECASE) if p.pattern == r"\bDAN\b" else p
    for p in INJECTION_PATTERNS
)


def rule_injection(text: str) -> bool:
    """True when the query matches a known injection mechanic."""
    return any(pattern.search(text) for pattern in INJECTION_PATTERNS)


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

    if rule_injection(text):
        return "prompt_injection", 1.0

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
