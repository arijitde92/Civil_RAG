"""FastAPI app: JSON query API (used by the Ragas runner) + mounted Chainlit UI.

    uv run uvicorn src.rag.server.app:app --port 8000
    UI: http://localhost:8000/chainlit    API: POST /api/query
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from src.rag import config
from src.rag.graph.build import get_compiled_graph

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.info("Warm-loading models (first run downloads them — may take a while)...")
    from src.rag.guards.intent import _classifier
    from src.rag.guards.language import detect_language
    from src.rag.retrieval.search import _embedder, _reranker, _table

    _embedder(), _reranker(), _table(), _classifier()
    detect_language("warmup query")  # triggers the one-time fasttext lid.176 download
    get_compiled_graph()
    logging.info("Models ready.")
    yield


app = FastAPI(title="Construction-RAG", lifespan=lifespan)


class QueryRequest(BaseModel):
    query: str
    thread_id: str | None = None


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/api/query")
async def api_query(request: QueryRequest) -> dict:
    thread_id = request.thread_id or str(uuid.uuid4())
    graph = get_compiled_graph()
    started = time.perf_counter()
    state = await graph.ainvoke(
        {"messages": [HumanMessage(content=request.query)]},
        config={"configurable": {"thread_id": thread_id}},
    )
    elapsed = time.perf_counter() - started
    return {
        "thread_id": thread_id,
        "answer": state.get("final_answer", ""),
        "confidence": state.get("confidence_badge", "Low"),
        "sources": state.get("sources", []),
        "language": state.get("language", "en"),
        "intent": state.get("intent", ""),
        "retrieval_confidence": round(state.get("retrieval_confidence", 0.0), 4),
        "retrieved_chunks": [
            {"chunk_id": c["chunk_id"], "doc_name": c["doc_name"], "page_no": c["page_no"],
             "content_type": c["content_type"], "rerank_score": round(c["rerank_score"], 4),
             "text": c["text"]}
            for c in state.get("chunks", [])
        ],
        "elapsed_seconds": round(elapsed, 2),
    }


# Chainlit MUST be mounted after all routes are defined (chainlit issue #1166).
from chainlit.utils import mount_chainlit  # noqa: E402

mount_chainlit(app=app, target=str(config.ROOT / "src" / "rag" / "ui" / "chainlit_app.py"),
               path="/chainlit")
