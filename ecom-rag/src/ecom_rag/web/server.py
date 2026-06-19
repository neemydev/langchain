"""FastAPI backend for the sales-agent chat UI.

Run:  cd ecom-rag && PYTHONPATH=src uv run uvicorn ecom_rag.web.server:app --reload --port 8000
Then open http://localhost:8000
"""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ecom_rag.agent.agent import build_agent

log = logging.getLogger("ecom_rag.web")

# ecom-rag/web/index.html  (server.py is at ecom-rag/src/ecom_rag/web/server.py)
WEB_DIR = Path(__file__).resolve().parents[3] / "web"

app = FastAPI(title="ecom-rag · sales agent")

# Built once at startup — MemorySaver checkpointer persists across requests,
# keyed per browser session via thread_id.
_agent = build_agent()


class ChatIn(BaseModel):
    session_id: str
    message: str


class ChatOut(BaseModel):
    reply: str


@app.post("/api/chat", response_model=ChatOut)
def chat(body: ChatIn) -> ChatOut:
    """One conversational turn. Sync def → FastAPI runs it in a threadpool."""
    config = {"configurable": {"thread_id": body.session_id}, "recursion_limit": 12}
    try:
        result = _agent.invoke(
            {"messages": [{"role": "user", "content": body.message}]}, config=config
        )
        return ChatOut(reply=result["messages"][-1].content)
    except Exception as exc:  # keep the UI alive on rate limits / transient errors
        log.exception("chat turn failed")
        return ChatOut(
            reply=(
                "⚠️ Sorry — I hit a snag handling that. "
                "(The Cohere trial key allows ~20 calls/min; please try again in a moment.)"
            )
        )


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")
