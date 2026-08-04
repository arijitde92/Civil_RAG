"""Chainlit chat UI: streams draft tokens, then replaces with the verified answer."""

from __future__ import annotations

import uuid

import chainlit as cl
from langchain_core.messages import HumanMessage

from src.rag import config
from src.rag.graph.build import get_compiled_graph

BADGE_ICONS = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}


@cl.on_chat_start
async def on_chat_start() -> None:
    cl.user_session.set("thread_id", str(uuid.uuid4()))
    await cl.Message(
        content=(
            "Ask me about the indexed Indian construction documents — CPWD GCC 2020, "
            "IS 13920, SP 16, Rajasthan BSR 2024, PMGSY-III (English / हिंदी / Hinglish)."
        )
    ).send()


def _format_final(answer: str, badge: str, sources: list[dict]) -> str:
    parts = [answer]
    if badge and badge != "N/A":  # refusals have nothing to be confident about
        parts.append(f"\n\n**Confidence:** {BADGE_ICONS.get(badge, '')} {badge}")
    if sources:
        lines = [
            f"- {s['doc_name']}, p. {s['page_no']}"
            + (f" ({s['section']})" if s.get("section") else "")
            for s in sources
        ]
        parts.append("\n**Sources:**\n" + "\n".join(lines))
    return "".join(parts)


@cl.on_message
async def on_message(message: cl.Message) -> None:
    thread_id = cl.user_session.get("thread_id")
    graph = get_compiled_graph()
    run_config = {"configurable": {"thread_id": thread_id}}

    msg = cl.Message(content="")
    streamed = False
    async for chunk, metadata in graph.astream(
        {"messages": [HumanMessage(content=message.content)]},
        config=run_config,
        stream_mode="messages",
    ):
        if metadata.get("langgraph_node") == "generate" and getattr(chunk, "content", ""):
            streamed = True
            await msg.stream_token(chunk.content)

    state = graph.get_state(run_config).values
    answer = state.get("final_answer", "")
    if answer == config.REFUSAL_MESSAGE:
        msg.content = answer
    else:
        msg.content = _format_final(
            answer, state.get("confidence_badge", "Low"), state.get("sources", [])
        )
    if streamed:
        await msg.update()
    else:
        await msg.send()
