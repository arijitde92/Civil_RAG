"""Wire the RAG graph.

START -> intent_gate -(not_related | prompt_injection)-> refuse -> END
                     -(related)-> detect_language -(>4k tokens)-> summarize -> retrieve
                                                 -(else)---------------------> retrieve
retrieve -> confidence gate -(low, first attempt)-> rewrite -> retrieve
                            -(else)-> generate -> verify -(failed, retry left)-> generate
                                                        -(else)-> finalize -> END
"""

from __future__ import annotations

from functools import lru_cache

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.rag.graph import nodes
from src.rag.graph.state import RAGState


def build_graph():
    graph = StateGraph(RAGState)
    graph.add_node("intent_gate", nodes.intent_gate)
    graph.add_node("refuse", nodes.refuse)
    graph.add_node("detect_language", nodes.detect_language_node)
    graph.add_node("summarize", nodes.summarize)
    graph.add_node("retrieve", nodes.retrieve_node)
    graph.add_node("rewrite", nodes.rewrite_node)
    graph.add_node("generate", nodes.generate)
    graph.add_node("verify", nodes.verify)
    graph.add_node("finalize", nodes.finalize)

    graph.add_edge(START, "intent_gate")
    graph.add_conditional_edges("intent_gate", nodes.route_intent,
                                {"refuse": "refuse", "detect_language": "detect_language"})
    graph.add_edge("refuse", END)
    graph.add_conditional_edges("detect_language", nodes.needs_summary,
                                {"summarize": "summarize", "retrieve": "retrieve"})
    graph.add_edge("summarize", "retrieve")
    graph.add_conditional_edges("retrieve", nodes.route_confidence,
                                {"rewrite": "rewrite", "generate": "generate"})
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges("verify", nodes.route_verify,
                                {"generate": "generate", "finalize": "finalize"})
    graph.add_edge("finalize", END)
    return graph


@lru_cache(maxsize=1)
def get_compiled_graph():
    return build_graph().compile(checkpointer=InMemorySaver())
