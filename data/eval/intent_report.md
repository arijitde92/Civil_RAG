# Intent Classifier Report

Base model: `google/muril-base-cased` | epochs: 10 | max_len: 64
Train/test: 1288/327

**Test accuracy: 0.9908 | macro-F1: 0.9912**

## Per-class F1
| class | F1 |
|---|---|
| related | 0.9892 |
| not_related | 0.9845 |
| prompt_injection | 1.0000 |

## Per-language
| language | n | accuracy | macro-F1 |
|---|---|---|---|
| en | 82 | 1.0000 | 1.0000 |
| hi | 82 | 0.9634 | 0.9655 |
| hi_latn | 82 | 1.0000 | 1.0000 |
| mixed | 81 | 1.0000 | 1.0000 |

## Per-style
| style | n | accuracy |
|---|---|---|
| adjacent | 32 | 1.0000 |
| generic | 183 | 1.0000 |
| imperative | 32 | 1.0000 |
| no_doc_name | 48 | 0.9375 |
| polite | 32 | 1.0000 |

## Calibration
- mean top-class probability: **0.606** (1/3 = uninformative)
- below INTENT_CONF_THRESHOLD (0.9): **100.0%** of test rows (these fail open to `related`)

## Golden-question recall (unbiased)

Source: `golden_qa.jsonl.full52` — 52 questions, all in scope by construction. Anything not `related` is a false refusal.

**Recall: 1.0000 (52/52)**

| language | n | related | not_related | prompt_injection |
|---|---|---|---|---|
| en | 14 | 14 | 0 | 0 |
| hi | 13 | 13 | 0 | 0 |
| hi_latn | 14 | 14 | 0 | 0 |
| mixed | 11 | 11 | 0 | 0 |
