"""
FastAPI service for the GDPR QA system.

Endpoints:
  POST /ask     — ask a question; JSON answer, or SSE stream with ?stream=true
  GET  /health  — liveness probe (never rate-limited, no dependencies touched)

Run:
  uv run uvicorn app.api:app --reload
"""

import json
from collections.abc import Iterator
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.config import DEFAULT_TOP_K, GENERATION_MODEL
from app.generator import (
    _StreamResult,
    answer,
    answer_stream,
    extract_citations,
    validate_citations,
)

app = FastAPI(
    title="GDPR QA",
    description="RAG-backed question answering over the GDPR with validated citations.",
    version="0.2.0",
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)
    stream: bool = False


class SourceChunk(BaseModel):
    article_number: str
    page_number: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    unsupported_citations: list[str]
    not_addressed: bool
    sources: list[SourceChunk]
    model: str


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _stream_events(question: str, k: int) -> Iterator[str]:
    """SSE protocol: `sources` once retrieval completes, `delta` per text
    chunk, `done` with validated citations, `error` on failure."""
    result = _StreamResult()
    try:
        gen = answer_stream(question, k=k, _result=result)
        first_delta = next(gen, None)
        # Retrieval has completed by the time the first delta arrives —
        # emit sources before any prose so the UI can render them early.
        yield _sse(
            "sources",
            {
                "sources": [
                    {
                        "article_number": c.article_number,
                        "page_number": c.page_number,
                        "score": c.score,
                    }
                    for c in result.chunks
                ]
            },
        )
        if first_delta is not None:
            yield _sse("delta", {"text": first_delta})
        for delta in gen:
            yield _sse("delta", {"text": delta})

        text = "".join(result.text_parts)
        cited = extract_citations(text)
        yield _sse(
            "done",
            {
                "citations": cited,
                "unsupported_citations": validate_citations(cited, result.chunks),
            },
        )
    except Exception as exc:  # surface mid-stream failures to the client
        yield _sse("error", {"message": str(exc)})


@app.post("/ask", response_model=None)
def ask(req: AskRequest):
    if req.stream:
        return StreamingResponse(
            _stream_events(req.question, req.k),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        result = answer(req.question, k=req.k)
    except RuntimeError as exc:  # collection missing → misconfiguration, not 500
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return AskResponse(
        answer=result.text,
        citations=result.citations,
        unsupported_citations=result.unsupported_citations,
        not_addressed=result.not_addressed,
        sources=[
            SourceChunk(
                article_number=c.article_number,
                page_number=c.page_number,
                score=c.score,
                text=c.text,
            )
            for c in result.chunks
        ],
        model=result.model,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": GENERATION_MODEL}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")
