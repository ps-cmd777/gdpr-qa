# GDPR Q&A System

> A focused RAG system over the EU's General Data Protection Regulation. Ask any question about GDPR; get a cited answer drawn from the official text — with every citation validated against what was actually retrieved.

**Status:** Retrieval, generation, API, web UI, and eval suite complete. Deployment landing next.

## Why this project

Compliance Q&A is one of the most common enterprise applications of retrieval-augmented generation. GDPR is a useful demonstration corpus: it's a single ~88-page document, structured into 99 articles plus recitals, with the kind of cross-reference density and legal phrasing that makes naive RAG approaches break.

This project is built as a portfolio piece. The goal is to demonstrate the full retrieval-augmented generation pattern with production-quality engineering — including the part most demos skip: proving the answers are grounded.

## Architecture

```
PDF (88 pages, GDPR full text)
│
▼
Ingestion pipeline (scripts/ingest.py)
  • Article-aware regex (validated against the known 99-article count)
  • Token-accurate chunking (cl100k_base, 500 tokens, 50-token overlap)
  • Voyage AI embeddings (voyage-3-large, 1024d, input_type="document")
│
▼
Qdrant vector store (local file-based)
  • Cosine similarity, 251 chunks indexed
│
▼
Retriever (app/retriever.py)
  • Voyage embeddings (input_type="query") — asymmetric retrieval
  • Top-k via Qdrant cosine search (~430ms p50, dominated by the embed call)
│
▼
Generator (app/generator.py)
  • Claude answers ONLY from retrieved excerpts, citing [Article N] inline
  • Citations parsed from prose and validated against retrieved chunks —
    a hallucinated citation can never reach the caller unflagged
  • Out-of-scope questions get an honest "not addressed" instead of improv
  • Streaming-first; system prompt is prompt-cached across requests
│
▼
FastAPI service (app/api.py)
  • POST /ask — JSON answer, or SSE stream (sources → deltas → validated citations)
  • GET /health
│
▼
Web UI (app/static/index.html, served at /)
  • Streams the answer live; renders [Article N] citations as chips
  • Retrieved-context panel with per-chunk similarity scores
  • Grounding badge: ✓ all citations validated / ⚠ unsupported citation
  • Zero build step — one dependency-free HTML file
```

## Grounding as a contract, not a hope

The generator's response object makes grounding failures machine-checkable:

- `citations` — article numbers cited in the prose, parsed and deduped
- `unsupported_citations` — cited articles that were **not** in the retrieved context. Non-empty means the model cited from memory; the eval suite treats it as a failure.
- `not_addressed` — the model declined because the corpus doesn't cover the question

## Evaluation

Two eval layers over a 25-question golden dataset (15 factual, 5 multi-hop, 5 adversarial out-of-scope):

- **Retrieval (`evals/run_retrieval.py`)** — recall@k, hit-rate@k, and full-recall rate against the articles each answer must be grounded in. Full recall is the metric that matters for multi-hop questions.
- **Answers (`evals/run_answers.py`)** — deterministic checks (citations present, all citations supported by retrieved context, expected article cited, out-of-scope questions declined) plus an LLM-as-judge scoring groundedness / correctness / completeness 1–5. String checks catch structural failures; only a reader catches prose that leans on unretrieved knowledge.

```bash
uv run python -m evals.run_retrieval              # recall@k (embeds 20 queries)
uv run python -m evals.run_answers --limit 6      # smoke run across all categories
uv run python -m evals.run_answers                # full 25-case run with judge
```

Results are written to `evals/results/` as timestamped JSON.

## Design decisions

**Article-aware chunking before token chunking.** GDPR articles are self-contained legal units. A chunk that mixes Article 33 (breach notification timing) with Article 34 (communication to data subjects) would confuse retrieval — both topics would receive a middling relevance score instead of one getting a high score. The pipeline segments at article boundaries first, then chunks within each article.

**No score thresholding in the retriever.** The retriever returns the top-k by similarity, regardless of score magnitude. Filtering by threshold is fragile (depends on model, domain, query style) and confuses concerns. The generator sees the retrieved content and decides whether to refuse — that's the layer where "not addressed in the retrieved GDPR text" lives, and the eval suite tests it with adversarial out-of-scope questions.

**Citations validated post-hoc, not trusted.** The system prompt demands inline `[Article N]` citations, but prompts are hopes, not guarantees. Every citation is parsed out of the prose and checked against the articles actually retrieved; anything unsupported is surfaced in `unsupported_citations` for callers and graded as a failure in evals.

**Asymmetric retrieval (`input_type="document"` at ingestion, `input_type="query"` at retrieval).** Voyage trains its models to handle queries and documents differently — queries are short and intent-bearing, documents are dense and content-bearing. Using the right `input_type` for each gives a 2–5% precision improvement at zero additional cost.

**Lazy client initialization.** The Voyage, Qdrant, and Anthropic clients are initialized on first call, not at module import. Eager init would create a Qdrant file lock simply by importing the module, which breaks tests and fails before first ingestion.

**No LangChain, no orchestration framework.** The pipeline is a few hundred lines of readable Python; every step is inspectable. Removing the framework dependencies cut 33 packages from the environment.

## Stack

- **Language:** Python 3.12 with `uv`
- **Embeddings:** [Voyage AI](https://www.voyageai.com/) `voyage-3-large` (1024d) — Anthropic's recommended embedding partner
- **Vector store:** [Qdrant](https://qdrant.tech/) (local file-based)
- **Generation & judge:** Anthropic Claude (`claude-opus-4-8`), streaming, adaptive thinking, prompt caching
- **API:** FastAPI + SSE, Pydantic validation at every AI and HTTP boundary
- **PDF parsing:** `pypdf` with custom article-segmentation regex

## Running locally

### Prerequisites

- Python 3.12+
- `uv` ([install](https://docs.astral.sh/uv/getting-started/installation/))
- API keys: Voyage AI, Anthropic
- The GDPR PDF at `data/raw/gdpr.pdf` (download from [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2016/679/oj))

### Setup

```bash
git clone https://github.com/[YOUR_USERNAME]/gdpr-qa
cd gdpr-qa
uv sync
cp .env.example .env
# Edit .env with your API keys
```

### Ingest the corpus

```bash
uv run python scripts/ingest.py
```

Outputs: 251 chunks indexed in `./qdrant_storage/`.

### Ask a question

```bash
uv run python -m app.retriever "How long do I have to report a data breach?"   # retrieval only, --debug for latency
uv run python -m app.generator "How long do I have to report a data breach?"   # full cited answer, streamed
```

### Run the app

```bash
uv run uvicorn app.api:app --reload
# Web UI:           http://127.0.0.1:8000
# Interactive docs: http://127.0.0.1:8000/docs
```

```bash
curl -N http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "When must a breach be reported?", "stream": true}'
```

### Run the tests

```bash
uv run pytest
```

## Roadmap

- [ ] Hybrid search (BM25 + vector with reciprocal rank fusion)
- [ ] Reranker (Cohere Rerank or BGE local)
- [ ] Deployment (Hugging Face Spaces or Render)

## Notes

- This is informational tooling, not legal advice.
- The GDPR text is public EU law; the corpus contains no private data.

## License

MIT.

## Contact

Sh P — building production AI systems
