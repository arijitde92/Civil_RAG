"""Graph nodes: guardrails, retrieval loop, grounded generation, verification."""

from __future__ import annotations

import logging

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langchain_core.messages.utils import count_tokens_approximately

from src.rag import config
from src.rag.graph import prompts
from src.rag.graph.state import RAGState
from src.rag.guards import intent as intent_guard
from src.rag.guards.language import RESPONSE_LANGUAGE_INSTRUCTION, detect_language
from src.rag.guards.verifiers import _CITATION_RE, check_citations, llm_verify
from src.rag.llm import get_chat_llm, strip_thinking
from src.rag.retrieval.confidence import retrieval_confidence
from src.rag.retrieval.rewrite import rewrite_query
from src.rag.retrieval.search import retrieve

INSUFFICIENT = "INSUFFICIENT_EVIDENCE"


# --- Guardrail: intent gate ---------------------------------------------------

def intent_gate(state: RAGState) -> dict:
    query = ""
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            query = str(message.content)
            break
    label, conf = intent_guard.classify(query)
    return {
        "query": query, "intent": label, "intent_conf": conf,
        # reset per-turn fields (thread state persists across turns)
        "rewritten_query": None, "retrieval_attempts": 0, "regen_attempts": 0,
        "verify_feedback": "", "chunks": [], "draft": "",
    }


def route_intent(state: RAGState) -> str:
    return "refuse" if state["intent"] in ("not_related", "prompt_injection") else "detect_language"


def refuse(state: RAGState) -> dict:
    return {
        "final_answer": config.REFUSAL_MESSAGE,
        # The badge means "how well grounded is this answer", so it is meaningless
        # on a path that retrieved nothing. It used to read "High", which rendered
        # a confident-looking refusal in the UI and made an intent-gate false
        # positive (a real question wrongly refused) look like a deliberate,
        # well-founded decision in both the UI and the eval logs.
        "confidence_badge": "N/A",
        "sources": [],
        "messages": [AIMessage(content=config.REFUSAL_MESSAGE)],
    }


# --- Language + memory --------------------------------------------------------

def detect_language_node(state: RAGState) -> dict:
    return {"language": detect_language(state["query"])}


def needs_summary(state: RAGState) -> str:
    if count_tokens_approximately(state["messages"]) > config.SUMMARY_TRIGGER_TOKENS:
        return "summarize"
    return "retrieve"


def summarize(state: RAGState) -> dict:
    messages = state["messages"]
    old, kept = messages[:-config.KEEP_LAST_MESSAGES], messages[-config.KEEP_LAST_MESSAGES:]
    if not old:
        return {}
    previous = state.get("summary") or ""
    previous_block = (
        f"\n\nExtend this existing summary instead of starting over:\n{previous}" if previous else ""
    )
    transcript = "\n".join(f"{m.type}: {m.content}" for m in old if m.content)
    try:
        response = get_chat_llm(temperature=0.0, max_tokens=400).invoke([
            SystemMessage(content=prompts.SUMMARIZE_SYSTEM.format(previous_block=previous_block)),
            HumanMessage(content=transcript),
        ])
        summary = strip_thinking(response.content)
    except Exception as exc:
        logging.warning("Summarization failed (%s) — keeping full history", exc)
        return {}
    return {"summary": summary, "messages": [RemoveMessage(id=m.id) for m in old if m.id]}


# --- Retrieval loop -----------------------------------------------------------

def retrieve_node(state: RAGState) -> dict:
    query = state.get("rewritten_query") or state["query"]
    if state.get("rewritten_query"):
        query = f"{state['query']}\n{state['rewritten_query']}"
    chunks = retrieve(query, state["language"])
    return {
        "chunks": chunks,
        "retrieval_confidence": retrieval_confidence(chunks),
        "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
    }


def route_confidence(state: RAGState) -> str:
    low = state["retrieval_confidence"] < config.CONF_LOW
    if low and state["retrieval_attempts"] < config.MAX_RETRIEVAL_ATTEMPTS:
        return "rewrite"
    return "generate"


def rewrite_node(state: RAGState) -> dict:
    return {"rewritten_query": rewrite_query(state["query"])}


# --- Generation + verification ------------------------------------------------

def generate(state: RAGState) -> dict:
    if not state["chunks"]:
        return {"draft": INSUFFICIENT}
    feedback = state.get("verify_feedback") or ""
    feedback_block = prompts.FEEDBACK_BLOCK.format(feedback=feedback) if feedback else ""
    system = prompts.GENERATE_SYSTEM.format(
        language_instruction=RESPONSE_LANGUAGE_INSTRUCTION[state["language"]],
        feedback_block=feedback_block,
        context=prompts.format_context(state["chunks"]),
    )
    llm_messages = [SystemMessage(content=system)]
    if state.get("summary"):
        llm_messages.append(SystemMessage(content=f"Conversation summary so far:\n{state['summary']}"))
    llm_messages.extend(state["messages"])
    response = get_chat_llm(temperature=0.2, max_tokens=1200).invoke(llm_messages)
    return {"draft": strip_thinking(response.content)}


def verify(state: RAGState) -> dict:
    draft = state["draft"]
    if draft.strip() == INSUFFICIENT or not state["chunks"]:
        return {"grounded": True, "relevant": True, "citations_valid": True, "verify_feedback": ""}

    verdict = llm_verify(state["query"], state["chunks"], draft)
    citations_valid, citation_problems = check_citations(draft, state["chunks"])
    problems = []
    if not verdict["grounded"]:
        problems.append("Unsupported claims: " + "; ".join(verdict["unsupported_claims"] or ["unspecified"]))
    if not verdict["relevant"]:
        problems.append("The answer does not address the user's question.")
    problems.extend(citation_problems)
    failed = bool(problems)
    return {
        "grounded": verdict["grounded"],
        "relevant": verdict["relevant"],
        "citations_valid": citations_valid,
        "verify_feedback": "\n".join(problems),
        "regen_attempts": state.get("regen_attempts", 0) + (1 if failed else 0),
    }


def route_verify(state: RAGState) -> str:
    failed = not (state["grounded"] and state["relevant"] and state["citations_valid"])
    if failed and state["regen_attempts"] <= config.MAX_REGEN_ATTEMPTS:
        return "generate"
    return "finalize"


def finalize(state: RAGState) -> dict:
    draft = state["draft"].strip()
    verified = state["grounded"] and state["relevant"] and state["citations_valid"]
    conf = state.get("retrieval_confidence", 0.0)

    if draft == INSUFFICIENT or not state["chunks"] or not verified:
        answer = config.NOT_FOUND_MESSAGES.get(state["language"], config.NOT_FOUND_MESSAGES["en"])
        return {
            "final_answer": answer, "confidence_badge": "Low", "sources": [],
            "messages": [AIMessage(content=answer)],
        }

    if conf >= config.CONF_HIGH:
        badge = "High"
    elif conf < config.CONF_LOW:
        badge = "Low"
    else:
        badge = "Medium"

    cited = {(m[0].strip(), int(m[1])) for m in _CITATION_RE.findall(draft)}
    sources, seen = [], set()
    for chunk in state["chunks"]:
        pages = set(chunk.get("pages") or []) | {chunk["page_no"]}
        is_cited = any(page in pages for _, page in cited)
        key = (chunk["doc_name"], chunk["page_no"])
        if is_cited and key not in seen:
            seen.add(key)
            sources.append({
                "doc_name": chunk["doc_name"], "doc_title": chunk["doc_title"],
                "page_no": chunk["page_no"], "section": chunk["section"],
                "content_type": chunk["content_type"],
            })
    if not sources:
        for chunk in state["chunks"][:3]:
            key = (chunk["doc_name"], chunk["page_no"])
            if key not in seen:
                seen.add(key)
                sources.append({
                    "doc_name": chunk["doc_name"], "doc_title": chunk["doc_title"],
                    "page_no": chunk["page_no"], "section": chunk["section"],
                    "content_type": chunk["content_type"],
                })

    return {
        "final_answer": draft, "confidence_badge": badge, "sources": sources,
        "messages": [AIMessage(content=draft)],
    }
