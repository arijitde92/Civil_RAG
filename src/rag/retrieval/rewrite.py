"""Low-confidence query expansion per plans/query_expansion.txt (one LLM call)."""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from src.rag.graph.prompts import REWRITE_SYSTEM
from src.rag.llm import get_chat_llm, strip_thinking


def rewrite_query(query: str) -> str:
    try:
        response = get_chat_llm(temperature=0.0, max_tokens=200).invoke([
            SystemMessage(content=REWRITE_SYSTEM),
            HumanMessage(content=query),
        ])
        rewritten = strip_thinking(response.content).strip().strip('"')
        if rewritten:
            logging.info("Query rewritten: %r -> %r", query, rewritten)
            return rewritten
    except Exception as exc:
        logging.warning("Query rewrite failed (%s) — reusing original", exc)
    return query
