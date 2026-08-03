"""Post-generation guardrails: LLM groundedness/relevancy check + deterministic
citation validation against the retrieved chunk set."""

from __future__ import annotations

import json
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from src.rag.graph.prompts import VERIFY_SYSTEM, VERIFY_USER, format_context
from src.rag.llm import get_chat_llm, strip_thinking

# Matches "[<doc>, p. 12]" (also "p.12", "page 12", "pp. 12-14" first page).
_CITATION_RE = re.compile(r"\[([^\[\]]+?),\s*(?:p\.?|pp\.?|page)\s*(\d+)", re.IGNORECASE)
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9ऀ-ॿ]+", "", name.lower())


def check_citations(answer: str, chunks: list[dict]) -> tuple[bool, list[str]]:
    """Every [doc, p. N] in the answer must point into the retrieved set."""
    valid_pairs = set()
    for c in chunks:
        keys = {_normalize(c["doc_name"]), _normalize(c["doc_title"])}
        pages = set(c.get("pages") or []) | {c["page_no"]}
        for key in keys:
            for page in pages:
                valid_pairs.add((key, int(page)))

    citations = _CITATION_RE.findall(answer)
    problems = []
    if not citations:
        problems.append("The answer contains no [doc_name, p. N] citations.")
        return False, problems
    for doc, page in citations:
        if (_normalize(doc), int(page)) not in valid_pairs:
            problems.append(
                f"Citation [{doc.strip()}, p. {page}] does not match any retrieved excerpt "
                "(wrong document name or page)."
            )
    return not problems, problems


def llm_verify(query: str, chunks: list[dict], answer: str) -> dict:
    """Second-LLM groundedness + relevancy judgment. Lenient JSON parsing; on
    total failure the deterministic citation check still stands."""
    default = {"grounded": True, "relevant": True, "unsupported_claims": []}
    try:
        response = get_chat_llm(temperature=0.0, max_tokens=500).invoke([
            SystemMessage(content=VERIFY_SYSTEM),
            HumanMessage(content=VERIFY_USER.format(
                query=query, context=format_context(chunks), answer=answer)),
        ])
        text = strip_thinking(response.content)
        match = _JSON_RE.search(text)
        if not match:
            logging.warning("Verifier returned no JSON: %r", text[:200])
            return default
        data = json.loads(match.group(0))
        return {
            "grounded": bool(data.get("grounded", True)),
            "relevant": bool(data.get("relevant", True)),
            "unsupported_claims": [str(c) for c in data.get("unsupported_claims", [])][:5],
        }
    except Exception as exc:
        logging.warning("Verifier call failed: %s", exc)
        return default
