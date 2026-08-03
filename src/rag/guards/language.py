"""Language detection per plans/language_detection_plan.txt.

Output is bounded to exactly {en, hi, hi_latn, mixed}:
  1. Devanagari script check (ऀ-ॿ): hi, or mixed when Latin words co-occur.
  2. Latin-only: FastText LID (lid.176 via fasttext-langdetect).
  3. Hinglish wordlist rescue: FastText says non-hi but Romanized-Hindi words present.
"""

from __future__ import annotations

import re

_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")

# Common Romanized-Hindi function words / verbs. Matched as whole lowercase words.
_HINGLISH_WORDS = {
    "hai", "hain", "tha", "thi", "the", "ho", "hoga", "hogi", "honge", "hun", "hoon",
    "kya", "kyu", "kyun", "kaise", "kaisa", "kaisi", "kitna", "kitni", "kitne", "kab",
    "kahan", "kaha", "kaun", "konsa", "kounsa", "kis", "kiska", "kiski", "kiske",
    "ka", "ki", "ke", "ko", "se", "mein", "mei", "par", "pe", "tak", "wala", "wali", "wale",
    "nahi", "nahin", "na", "mat", "bhi", "aur", "ya", "lekin", "magar", "phir", "fir",
    "abhi", "ab", "yahan", "wahan", "yeh", "ye", "woh", "wo", "iska", "iski", "uska", "uski",
    "mera", "meri", "mere", "hamara", "hamari", "apna", "apni", "apne", "sabse", "sab",
    "karna", "karne", "karo", "kare", "karega", "karegi", "krna", "kro", "karta", "karti",
    "chahiye", "chaiye", "batao", "bataye", "bataiye", "batana", "dijiye", "dena", "do",
    "milega", "milegi", "hota", "hoti", "hote", "gaya", "gayi", "gaye", "raha", "rahi", "rahe",
    "liye", "lie", "sakta", "sakti", "sakte", "wale", "vala", "vali", "matlab", "samjhao",
}
_MIN_HINGLISH_HITS = 2


def _fasttext_lang(text: str) -> str:
    try:
        from ftlangdetect import detect
        return detect(text.replace("\n", " "))["lang"]
    except Exception:
        return "en"


def detect_language(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return "en"
    devanagari = len(_DEVANAGARI_RE.findall(text))
    latin_words = _LATIN_WORD_RE.findall(text)

    if devanagari:
        # A few Latin tokens (IS codes, "M25") don't make a query mixed.
        return "mixed" if len(latin_words) >= 3 else "hi"

    lowered = {w.lower() for w in latin_words}
    if len(lowered & _HINGLISH_WORDS) >= _MIN_HINGLISH_HITS:
        return "hi_latn"  # wordlist first: cheap, and skips the fasttext model load
    if _fasttext_lang(text) == "hi":
        return "hi_latn"
    return "en"


RESPONSE_LANGUAGE_INSTRUCTION = {
    "en": "Respond in English.",
    "hi": "Respond in Hindi using Devanagari script.",
    "hi_latn": "Respond in Romanized Hindi (Hindi written in Latin script), keeping technical terms in English.",
    "mixed": "Respond in the same mixed Hindi-English style as the user's question.",
}
