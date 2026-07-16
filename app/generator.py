"""
Cited-answer generation for the GDPR QA system.

Takes a question, retrieves the most relevant GDPR chunks, and asks Claude
to answer *only* from those chunks, citing articles inline as [Article N].
Citations are then parsed out of the prose and validated against what was
actually retrieved, so a hallucinated citation can never reach the caller
unflagged.

Design decisions:
- Grounding is enforced by prompt + post-hoc validation, not trust.
  `Answer.unsupported_citations` lists any cited article that was NOT in
  the retrieved context — callers (and the eval suite) treat a non-empty
  list as a grounding failure.
- Out-of-scope honesty: the system prompt instructs the model to say the
  GDPR text does not address the question rather than improvise. The eval
  suite tests this with adversarial out-of-scope questions.
- Streaming-first: `answer_stream()` yields text deltas for the API's SSE
  path; `answer()` wraps it and returns the full validated Answer.

Run as CLI:
  uv run python -m app.generator "How long do I have to report a data breach?"
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field

import anthropic
from pydantic import BaseModel

from app.config import (
    ANTHROPIC_API_KEY,
    DEFAULT_TOP_K,
    GENERATION_MAX_TOKENS,
    GENERATION_MODEL,
)
from app.retriever import Chunk, retrieve

# Matches inline citations like [Article 33] or [Article 33(1)] — we key
# on the bare article number; sub-paragraph references are kept in prose.
_CITATION_RE = re.compile(r"\[Article\s+(\d+)")

# The phrase the model is instructed to use verbatim when the retrieved
# context doesn't cover the question. The eval suite greps for it.
NOT_ADDRESSED_MARKER = "not addressed in the retrieved GDPR text"

SYSTEM_PROMPT = f"""You are a GDPR compliance assistant. You answer questions using ONLY the \
GDPR article excerpts provided in each request.

Rules:
- Base every claim on the provided excerpts. Cite the source inline as [Article N] \
immediately after each claim it supports. Every substantive claim needs a citation.
- If the excerpts do not contain the information needed to answer, respond that the \
question is "{NOT_ADDRESSED_MARKER}" and briefly say what the excerpts do cover, if \
anything is adjacent. Never answer from general knowledge.
- Quote exact deadlines, thresholds, and amounts verbatim from the excerpts \
(e.g. "not later than 72 hours").
- Be precise and concise: a direct answer first, then supporting detail. \
This is informational assistance, not legal advice — do not add a disclaimer \
saying so; the product UI already displays one."""


class Answer(BaseModel):
    """A generated answer with validated citations."""

    text: str
    citations: list[str]  # article numbers cited in the answer, deduped, in order
    unsupported_citations: list[str]  # cited articles NOT present in retrieved chunks
    not_addressed: bool  # model declined because the corpus doesn't cover it
    chunks: list[Chunk]  # the retrieved context the answer was grounded in
    model: str


@dataclass
class _StreamResult:
    """Mutable holder the stream generator fills in as it runs."""

    text_parts: list[str] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)


_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    return _client


def _format_context(chunks: list[Chunk]) -> str:
    """Render retrieved chunks as a numbered context block for the prompt."""
    blocks = []
    for chunk in chunks:
        label = (
            f"Article {chunk.article_number}"
            if chunk.article_number != "0"
            else "Preamble/Recitals"
        )
        blocks.append(
            f'<excerpt source="{label}" page="{chunk.page_number}">\n{chunk.text}\n</excerpt>'
        )
    return "\n\n".join(blocks)


def _build_user_message(question: str, chunks: list[Chunk]) -> str:
    return (
        f"GDPR excerpts retrieved for this question:\n\n{_format_context(chunks)}\n\n"
        f"Question: {question}"
    )


def extract_citations(text: str) -> list[str]:
    """Extract cited article numbers from answer prose, deduped, in order."""
    seen: dict[str, None] = {}
    for match in _CITATION_RE.finditer(text):
        seen.setdefault(match.group(1))
    return list(seen)


def validate_citations(cited: list[str], chunks: list[Chunk]) -> list[str]:
    """Return cited article numbers that are NOT in the retrieved chunks."""
    retrieved_articles = {c.article_number for c in chunks}
    return [a for a in cited if a not in retrieved_articles]


def answer_stream(
    question: str,
    k: int = DEFAULT_TOP_K,
    _result: _StreamResult | None = None,
) -> Iterator[str]:
    """Stream an answer's text deltas.

    Retrieval happens first (blocking, ~450ms), then Claude's response
    streams token by token. Pass a `_StreamResult` to also capture the
    retrieved chunks and accumulated text (used by `answer()` and the API).
    """
    chunks = retrieve(question, k=k)
    if _result is not None:
        _result.chunks = chunks

    client = _get_client()
    with client.messages.stream(
        model=GENERATION_MODEL,
        max_tokens=GENERATION_MAX_TOKENS,
        thinking={"type": "adaptive"},
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                # The system prompt is byte-identical across requests;
                # cache it so repeat questions only pay for the excerpts.
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": _build_user_message(question, chunks)}],
    ) as stream:
        for delta in stream.text_stream:
            if _result is not None:
                _result.text_parts.append(delta)
            yield delta


def answer(question: str, k: int = DEFAULT_TOP_K) -> Answer:
    """Generate a complete, citation-validated answer."""
    result = _StreamResult()
    for _ in answer_stream(question, k=k, _result=result):
        pass

    text = "".join(result.text_parts)
    cited = extract_citations(text)
    return Answer(
        text=text,
        citations=cited,
        unsupported_citations=validate_citations(cited, result.chunks),
        not_addressed=NOT_ADDRESSED_MARKER in text,
        chunks=result.chunks,
        model=GENERATION_MODEL,
    )


# ============================================================
# CLI test
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ask the GDPR QA system a question")
    parser.add_argument("question", help="The question to answer")
    parser.add_argument(
        "--k", type=int, default=DEFAULT_TOP_K, help="Chunks to retrieve"
    )
    args = parser.parse_args()

    print(f'Question: "{args.question}"\n' + "=" * 60)
    result = _StreamResult()
    try:
        for delta in answer_stream(args.question, k=args.k, _result=result):
            print(delta, end="", flush=True)
        print("\n" + "=" * 60)
        text = "".join(result.text_parts)
        cited = extract_citations(text)
        unsupported = validate_citations(cited, result.chunks)
        print(f"Citations: {', '.join(f'Article {a}' for a in cited) or 'none'}")
        if unsupported:
            print(f"⚠ UNSUPPORTED citations (not in retrieved context): {unsupported}")
        print(f"Retrieved: {[f'Art {c.article_number}' for c in result.chunks]}")
    finally:
        # Same qdrant-client teardown workaround as app/retriever.py
        from app.retriever import _get_clients

        _, qdrant = _get_clients()
        qdrant.close()
