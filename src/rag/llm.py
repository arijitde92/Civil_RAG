"""LLM client factory with provider fallback chains.

Two chains with deliberately different preference orders:

* Inference (generation, rewrite, verify, summarize) — ``get_chat_llm``:
  primary Qwen3-32B (HF Inference Providers router), backup OpenAI GPT-5.
* Offline data generation — ``get_dataset_gen_llm``:
  primary OpenAI gpt-4.1-mini (reliable, non-refusing on synthetic
  prompt-injection data), backup Qwen3-32B.

Flip ``RAG_LLM_PROVIDER`` to invert the inference order. Each chain skips any
provider whose credentials are absent, and falls back automatically on error
(e.g. HF 402 credit exhaustion). Vision captioning uses Gemini (OpenAI-compatible
endpoint); the Ragas judge is a fixed OpenAI model.

GPT-5 is a reasoning model: it rejects a custom ``temperature`` (only the default
is allowed), so the OpenAI-reasoning path omits it. ``max_tokens`` is aliased to
``max_completion_tokens`` by langchain_openai, which every current model accepts.
"""

from __future__ import annotations

import re

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI
from openai import OpenAI

from src.rag import config

_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)

# Qwen3 soft switch. Measured against the HF Inference Providers router: the
# provider ignores extra_body.chat_template_kwargs.enable_thinking and reasons
# anyway, but *hides* the reasoning instead of emitting <think> blocks — so
# strip_thinking() cannot help and the tokens still count against max_tokens.
# A 500-token verify call came back finish_reason="length" with empty content,
# which silently degraded llm_verify() to its permissive default. "/no_think"
# in the system message actually suppresses it (74 -> 7 tokens on a trivial
# prompt). Harmless no-op if a provider already honors enable_thinking.
_NO_THINK = "/no_think"


def strip_thinking(text: str) -> str:
    """Remove any <think>...</think> block a provider may emit despite enable_thinking=False."""
    return _THINK_BLOCK.sub("", text or "").strip()


def _inject_no_think(payload):
    """Prepend the Qwen3 /no_think switch without mutating the caller's messages."""
    if isinstance(payload, str):
        return [SystemMessage(content=_NO_THINK), HumanMessage(content=payload)]
    if isinstance(payload, list) and payload and all(isinstance(m, BaseMessage) for m in payload):
        head, *rest = payload
        if isinstance(head, SystemMessage):
            patched = head.model_copy(update={"content": f"{_NO_THINK}\n{head.content}"})
            return [patched, *rest]
        return [SystemMessage(content=_NO_THINK), *payload]
    return payload  # prompt values / dicts: pass through untouched


def _openai_chat(model: str, temperature: float, max_tokens: int, reasoning: bool):
    if not config.OPENAI_API_KEY:
        return None
    kwargs = {"model": model, "max_tokens": max_tokens}  # -> max_completion_tokens (aliased)
    if not reasoning:  # reasoning models (gpt-5) only accept the default temperature
        kwargs["temperature"] = temperature
    return ChatOpenAI(**kwargs)


def _qwen_chat(temperature: float, max_tokens: int):
    if not config.HF_TOKEN:
        return None
    llm = ChatOpenAI(
        model=config.RAG_LLM_MODEL,
        base_url=config.HF_ROUTER_BASE_URL,
        api_key=config.HF_TOKEN,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    # Belt and braces: the kwarg above is the documented switch, _NO_THINK is the
    # one this router actually honors. Wrapped here so only the Qwen branch of a
    # fallback chain is affected — GPT-5 never sees the token.
    return RunnableLambda(_inject_no_think) | llm


def _chain(primary, backups, err: str) -> Runnable:
    llms = [x for x in [primary, *backups] if x is not None]
    if not llms:
        raise RuntimeError(err)
    return llms[0].with_fallbacks(llms[1:]) if len(llms) > 1 else llms[0]


def get_chat_llm(temperature: float = 0.2, max_tokens: int = 1024) -> Runnable:
    """Inference LLM: Qwen3-32B primary, OpenAI GPT-5 backup (or inverted)."""
    qwen = _qwen_chat(temperature, max_tokens)
    gpt5 = _openai_chat(config.OPENAI_INFERENCE_MODEL, temperature, max_tokens, reasoning=True)
    err = "No inference LLM available — set HF_TOKEN (Qwen) and/or OPENAI_API_KEY (GPT-5)."
    if config.RAG_LLM_PROVIDER == "openai":
        return _chain(gpt5, [qwen], err)
    return _chain(qwen, [gpt5], err)


def get_dataset_gen_llm(temperature: float = 0.7, max_tokens: int = 2048) -> Runnable:
    """Data-generation LLM: OpenAI gpt-4.1-mini primary, Qwen3-32B backup."""
    gpt = _openai_chat(config.DATASET_GEN_MODEL, temperature, max_tokens, reasoning=False)
    qwen = _qwen_chat(temperature, max_tokens)
    err = "No data-gen LLM available — set OPENAI_API_KEY (gpt-4.1-mini) and/or HF_TOKEN (Qwen)."
    return _chain(gpt, [qwen], err)


def get_openai_chat_llm(temperature: float = 0.7, max_tokens: int = 2048,
                        model: str | None = None) -> ChatOpenAI:
    """Single OpenAI chat model, no fallback (forced-provider data generation)."""
    llm = _openai_chat(model or config.DATASET_GEN_MODEL, temperature, max_tokens, reasoning=False)
    if llm is None:
        raise RuntimeError("OPENAI_API_KEY missing from .env — required for OpenAI generation.")
    return llm


def get_qwen_chat_llm(temperature: float = 0.7, max_tokens: int = 2048) -> Runnable:
    """Single Qwen chat model, no fallback (forced-provider data generation)."""
    llm = _qwen_chat(temperature, max_tokens)
    if llm is None:
        raise RuntimeError("HF_TOKEN missing from .env — required for the Qwen chat LLM.")
    return llm


def get_vision_client() -> OpenAI:
    """Captioning client for config.VISION_PROVIDER ("openai" | "gemini").

    Gemini is reached through its OpenAI-compatible endpoint, so both providers
    use the same call shape in ingestion/captioning.py.
    """
    if config.VISION_PROVIDER == "openai":
        if not config.OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY missing from .env — required for OpenAI figure captioning. "
                "Add it and re-run; captioning is resume-safe."
            )
        return OpenAI(api_key=config.OPENAI_API_KEY)
    if not config.GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY missing from .env — required for Gemini Flash figure captioning. "
            "Add it and re-run; captioning is resume-safe."
        )
    return OpenAI(base_url=config.GEMINI_OPENAI_BASE_URL, api_key=config.GEMINI_API_KEY)


def get_judge_llm(temperature: float = 0.0) -> ChatOpenAI:
    if not config.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY missing from .env — required for the Ragas judge.")
    return ChatOpenAI(model=config.EVAL_JUDGE_MODEL, temperature=temperature)
