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

from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from openai import OpenAI

from src.rag import config

_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove any <think>...</think> block a provider may emit despite enable_thinking=False."""
    return _THINK_BLOCK.sub("", text or "").strip()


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
    return ChatOpenAI(
        model=config.RAG_LLM_MODEL,
        base_url=config.HF_ROUTER_BASE_URL,
        api_key=config.HF_TOKEN,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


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


def get_qwen_chat_llm(temperature: float = 0.7, max_tokens: int = 2048) -> ChatOpenAI:
    """Single Qwen chat model, no fallback (forced-provider data generation)."""
    llm = _qwen_chat(temperature, max_tokens)
    if llm is None:
        raise RuntimeError("HF_TOKEN missing from .env — required for the Qwen chat LLM.")
    return llm


def get_vision_client() -> OpenAI:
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
