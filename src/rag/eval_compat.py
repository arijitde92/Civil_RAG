"""Compatibility shim so ragas 0.4.x imports against langchain-community 0.4.x.

`ragas/llms/base.py` does an unconditional
`from langchain_community.chat_models.vertexai import ChatVertexAI`, but
langchain-community 0.4 removed that module (Vertex AI moved to the standalone
`langchain-google-vertexai` package). Because `ragas/__init__.py` reaches
`ragas.llms.base` transitively, *any* ragas import raises ModuleNotFoundError.

ragas only uses `ChatVertexAI` as a class object in its
`MULTIPLE_COMPLETION_SUPPORTED` isinstance list, so a stub class is behaviorally
equivalent here: this project judges with OpenAI, never Vertex AI, so no
instance is ever tested against it.

Import `install_ragas_compat()` and call it *before* importing ragas.
Remove once ragas ships a release that drops the langchain-community import.
"""

from __future__ import annotations

import sys
import types


def install_ragas_compat() -> None:
    name = "langchain_community.chat_models.vertexai"
    if name in sys.modules:
        return
    try:  # a future langchain-community may restore it — prefer the real thing
        __import__(name)
        return
    except ImportError:
        pass

    module = types.ModuleType(name)

    class ChatVertexAI:  # noqa: D401 - stub, never instantiated
        """Placeholder for the removed langchain-community Vertex AI chat model."""

    module.ChatVertexAI = ChatVertexAI
    sys.modules[name] = module
