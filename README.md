# GDPR Q&A System

> A focused RAG system over the EU's General Data Protection Regulation. Ask any question about GDPR; get a cited answer drawn from the official text.

**Status:** Work in progress. Phase 1 (ingestion + retrieval) complete. Generator, API, UI, and evaluation suite landing next.

## Why this project

Compliance Q&A is one of the most common enterprise applications of retrieval-augmented generation. GDPR is a useful demonstration corpus: it's a single ~88-page document, structured into 99 articles plus recitals, with the kind of cross-reference density and legal phrasing that makes naive RAG approaches break.

This project is built as a portfolio piece and a learning exercise. The goal is to demonstrate the full retrieval-augmented generation pattern with production-quality engineering, not just a tutorial reproduction.

## Architecture (current)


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
• Dimension-aware collection management
• Cosine similarity, 251 chunks indexed
│
▼
Retriever (app/retriever.py)
• Voyage embeddings (input_type="query") — asymmetric retrieval
• Top-k via Qdrant cosine search
• Latency: ~430ms p50 (425ms Voyage, 5ms Qdrant)


## Stack

- **Language:** Python 3.12 with `uv`
- **Embeddings:** [Voyage AI](https://www.voyageai.com/) `voyage-3-large` (1024 dimensions). Voyage is [Anthropic's officially recommended embedding partner](https://docs.claude.com/en/docs/build-with-claude/embeddings).
- **Vector store:** [Qdrant](https://qdrant.tech/) (local file-based)
- **Generation (planned):** Anthropic Claude
- **PDF parsing:** `pypdf` with custom article-segmentation regex
- **Tokenization:** `tiktoken` (`cl100k_base` encoding)

## What's done (Day 1)

- ✅ Ingestion: PDF → 99 articles detected → 251 chunks → Qdrant
- ✅ Retrieval: query → embedded with asymmetric `input_type="query"` → top-k cosine search
- ✅ Dimension-aware collection management (handles provider switches gracefully)
- ✅ Latency profile measured: ~430ms total, dominated by embedding network call
- ✅ Calibration verified: in-corpus queries score noticeably higher than out-of-corpus

## What's next

- [ ] Generator with cited answers using Claude
- [ ] FastAPI service with `POST /ask`
- [ ] Streamlit UI with example queries and citation display
- [ ] 25-question Ragas eval suite across factual / multi-hop / out-of-scope categories
- [ ] Hugging Face Spaces deployment
- [ ] Hybrid search (BM25 + vector with reciprocal rank fusion)
- [ ] Reranker (Cohere Rerank or BGE local)

## Design decisions

A few decisions worth flagging:

**Article-aware chunking before token chunking.** GDPR articles are self-contained legal units. A chunk that mixes Article 33 (breach notification timing) with Article 34 (communication to data subjects) would confuse retrieval — both topics would receive a middling relevance score instead of one getting a high score. The pipeline segments at article boundaries first, then chunks within each article.

**No score thresholding in the retriever.** The retriever returns the top-k by similarity, regardless of score magnitude. Filtering by threshold is fragile (depends on model, domain, query style) and confuses concerns. The generator (planned) will see scores and chunk content, and decide whether to refuse — that's the layer where "I don't have that information" lives.

**Asymmetric retrieval (`input_type="document"` at ingestion, `input_type="query"` at retrieval).** Voyage trains its models to handle queries and documents differently — queries are short and intent-bearing, documents are dense and content-bearing. Using the right `input_type` for each gives a 2–5% precision improvement at zero additional cost.

**Lazy client initialization.** The Voyage and Qdrant clients are initialized on first call, not at module import. Eager init would create a Qdrant file lock simply by importing the module, which breaks tests and fails before first ingestion.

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

### Test retrieval

```bash
uv run python -m app.retriever "How long do I have to report a data breach?"
uv run python -m app.retriever "What is the maximum GDPR fine?" --debug
```

The `--debug` flag prints latency breakdown (Voyage embed vs Qdrant search).

## License

MIT.

## Contact

Sh P — building production AI systems
