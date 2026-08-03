"""Single source of truth: paths, model IDs, document routing, and all thresholds."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

# --- Paths -------------------------------------------------------------------
CORPUS_DIR = ROOT / "corpus"
PAGE_IMAGES_DIR = CORPUS_DIR / "page-images"
DATA_DIR = ROOT / "data"
OCR_OUT_DIR = DATA_DIR / "ocr_out"
CHUNKS_PATH = DATA_DIR / "chunks" / "chunks.jsonl"
LANCEDB_DIR = DATA_DIR / "lancedb"
DATASETS_DIR = DATA_DIR / "datasets"
EVAL_DIR = DATA_DIR / "eval"
INTENT_MODEL_DIR = ROOT / "models" / "intent-muril"

# --- Models ------------------------------------------------------------------
EMBEDDING_MODEL = "AkshitaS/bhasha-embed-v0"          # 768-dim, 512 tokens, no prefixes
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"            # multilingual cross-encoder
INTENT_BASE_MODEL = "google/muril-base-cased"         # pre-trained on transliterated Hindi
# After training, 05_train_intent.py can push to HF Hub; set INTENT_MODEL_ID to
# that repo id so fresh machines auto-download. Falls back to the local dir.
INTENT_MODEL_ID = os.getenv("INTENT_MODEL_ID", str(INTENT_MODEL_DIR))

# Inference chat LLM (generation, rewrite, verify, summarize):
#   primary Qwen3-32B via HF Inference Providers, backup OpenAI GPT-5.
# Set RAG_LLM_PROVIDER="openai" to invert (GPT-5 primary, Qwen backup).
RAG_LLM_PROVIDER = os.getenv("RAG_LLM_PROVIDER", "qwen")  # "qwen" | "openai"
RAG_LLM_MODEL = os.getenv("RAG_LLM_MODEL", "Qwen/Qwen3-32B")
HF_ROUTER_BASE_URL = "https://router.huggingface.co/v1"
OPENAI_INFERENCE_MODEL = os.getenv("OPENAI_INFERENCE_MODEL", "gpt-5")  # inference backup

# Offline data generation (intent + golden datasets):
#   primary OpenAI gpt-4.1-mini, backup Qwen3-32B.
DATASET_GEN_MODEL = os.getenv("DATASET_GEN_MODEL", "gpt-4.1-mini")

# Vision captioning: Gemini Flash through Gemini's OpenAI-compatible endpoint.
VISION_MODEL = os.getenv("VISION_MODEL", "gemini-2.5-flash")
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Independent judge for Ragas (avoid the generator grading its own answers).
EVAL_JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", "gpt-4.1-mini")

# --- Document routing --------------------------------------------------------
# path: "docling" (selectable text) | "ppstructure" (scanned -> PaddleOCR PP-StructureV3)
# rec_model: PaddleOCR text recognition model name (scanned docs only)
DOC_ROUTING: dict[str, dict] = {
    "CPWD-GCC-2020_construction-contract_EN_selectable-text.pdf": {
        "path": "docling", "language": "en",
        "title": "CPWD General Conditions of Contract 2020",
    },
    "PMGSY-III-summary_HINDI_selectable-text.pdf": {
        "path": "docling", "language": "hi",
        "title": "PMGSY-III Summary (Hindi)",
    },
    "IS13920-1993_ductile-detailing_EN_image-only-scan.pdf": {
        "path": "ppstructure", "language": "en",
        "rec_model": "en_PP-OCRv4_mobile_rec",
        "title": "IS 13920:1993 Ductile Detailing of RC Structures",
    },
    "PMGSY-III-guidelines_HINDI_image-only-scan.pdf": {
        "path": "ppstructure", "language": "hi",
        "rec_model": "devanagari_PP-OCRv3_mobile_rec",
        "title": "PMGSY-III Guidelines (Hindi)",
    },
    "RHB-BSR-2024_schedule-of-rates_EN.pdf": {
        "path": "ppstructure", "language": "en",
        "rec_model": "en_PP-OCRv4_mobile_rec",
        "title": "Rajasthan Housing Board BSR 2024 (Schedule of Rates)",
    },
    "SP16-1980_design-aids-RC_dense-tables_EN.pdf": {
        "path": "ppstructure", "language": "en",
        "rec_model": "en_PP-OCRv4_mobile_rec",
        "title": "SP 16:1980 Design Aids for Reinforced Concrete",
    },
}
STANDALONE_IMAGES: dict[str, dict] = {
    "diagram_IS13920-fig8-column-shear-force.png": {
        "language": "en", "caption_only": True,
        "title": "IS 13920 Fig. 8 — Column Shear Force Diagram",
    },
    "hindi-scan_RajasthanPWD-tender-page1.jpg": {
        "language": "hi", "caption_only": False,
        "rec_model": "devanagari_PP-OCRv3_mobile_rec",
        "title": "Rajasthan PWD Tender Notice (Hindi scan)",
    },
}

# --- Chunking ----------------------------------------------------------------
CHUNK_MAX_TOKENS = 512        # == bhasha-embed-v0 max sequence length
OCR_CHUNK_TOKENS = 450        # budget for the OCR-markdown splitter
OCR_CHUNK_OVERLAP = 50

# --- Retrieval ---------------------------------------------------------------
TOP_K_RETRIEVE = 24           # hybrid candidates before reranking
TOP_K_FINAL = 6               # chunks passed to the LLM
CONF_HIGH = 0.70              # >= -> "High" badge eligible
CONF_LOW = 0.45               # < -> query rewrite retry, "Low" badge
MAX_RETRIEVAL_ATTEMPTS = 2    # initial + one rewritten retry
MAX_REGEN_ATTEMPTS = 1        # one corrective regeneration after failed verify
# Confidence score weights: reranker, embedding similarity, metadata consistency
CONF_W_RERANK, CONF_W_EMBED, CONF_W_META = 0.6, 0.3, 0.1
# Fallback if ICU-tokenized Hindi FTS proves weak: route Devanagari queries to
# pure vector search instead of hybrid.
HINDI_VECTOR_ONLY = False

# --- Guardrails --------------------------------------------------------------
INTENT_CONF_THRESHOLD = 0.65  # below -> fail open to "related"
INJECTION_THRESHOLD = 0.50    # injection at/above -> refuse regardless
MAX_QUERY_CHARS = 2000        # longer queries rejected as out of scope
REFUSAL_MESSAGE = "Sorry, this request cannot be fulfilled as it is out of scope"
NOT_FOUND_MESSAGES = {
    "en": "I could not find sufficient evidence in the indexed documents to answer this. "
          "Please rephrase, or ask about the indexed construction documents.",
    "hi": "अनुक्रमित दस्तावेज़ों में इस प्रश्न का उत्तर देने के लिए पर्याप्त प्रमाण नहीं मिला। "
          "कृपया प्रश्न को दोबारा लिखें या अनुक्रमित निर्माण दस्तावेज़ों के बारे में पूछें।",
    "hi_latn": "Indexed documents mein is sawaal ka jawaab dene ke liye paryaapt praman nahi mila. "
               "Kripya sawaal dobara likhein ya indexed construction documents ke baare mein poochhein.",
    "mixed": "अनुक्रमित documents में इस प्रश्न का पर्याप्त प्रमाण नहीं मिला। "
             "कृपया rephrase करें या indexed construction documents के बारे में पूछें।",
}

# --- Conversation memory -----------------------------------------------------
SUMMARY_TRIGGER_TOKENS = 4000  # summarize history beyond this
KEEP_LAST_MESSAGES = 4         # recent turns kept verbatim after summarization

# --- Secrets -----------------------------------------------------------------
HF_TOKEN = os.getenv("HF_TOKEN", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
