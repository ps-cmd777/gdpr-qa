"""
GDPR PDF ingestion pipeline.

Loads the GDPR PDF, splits it into article-aware chunks, embeds them with
Voyage AI (voyage-3-large), and upserts into a Qdrant collection.

Run:
  uv run python scripts/ingest.py          # upsert into existing collection
  uv run python scripts/ingest.py --reset  # force drop and recreate collection
"""

import re
import sys
import time
import uuid

import tiktoken
import voyageai
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

sys.path.insert(0, ".")
from app.config import (
    CHUNK_OVERLAP_TOKENS,
    CHUNK_SIZE_TOKENS,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    GDPR_PDF_PATH,
    QDRANT_COLLECTION,
    QDRANT_STORAGE_PATH,
    VOYAGE_API_KEY,
)

# Tokenizer for accurate token counting. cl100k_base is used by both
# OpenAI and Voyage models for context window purposes.
TOKENIZER = tiktoken.get_encoding("cl100k_base")

# --- Embedding batch config ---
# Voyage's batch limit is 128 texts per call (vs OpenAI's 2048).
# We use 128 to maximize throughput within Voyage's constraints.
EMBEDDING_BATCH_SIZE = 128
MAX_RETRIES = 5
INITIAL_BACKOFF_SECONDS = 1.0


def _redact_secrets(msg: str) -> str:
    """Strip anything that looks like an API key from error output.
    Defensive: SDK error messages sometimes include partial keys."""
    return re.sub(r"(sk-[a-z]+-|sk-|pa-|voyage-)[A-Za-z0-9_-]+", "[REDACTED]", msg)


# ============================================================
# Step 1: Extract text from PDF, preserving page numbers
# ============================================================


def extract_pages(pdf_path: str) -> list[dict]:
    """Extract text from each page of the PDF.

    Returns a list of dicts with 'page_number' (1-indexed) and 'text'.
    We track page numbers so every chunk can cite its source page.
    """
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({"page_number": i + 1, "text": text})
    return pages


# ============================================================
# Step 2: Segment the full text into article-level blocks
# ============================================================

# (a) REGEX FOR PDF SPACING QUIRKS:
# pypdf often inserts spaces inside words (e.g., "Ar ticle" instead of "Article").
# This regex accounts for optional whitespace between characters in "Article"
# followed by one or more digits.
#
# CRITICAL: We require "Article N" to appear on its own line (preceded and
# followed by a newline). Without this, the regex matches all 394 occurrences
# including cross-references like "referred to in Article 6". With the newline
# anchors, it matches exactly the 99 real article headings.
ARTICLE_PATTERN = re.compile(
    r"(?:^|\n)\s*Ar\s*t\s*i\s*c\s*l\s*e\s+(\d+)\s*\n",
    re.IGNORECASE,
)


def segment_into_articles(pages: list[dict]) -> list[dict]:
    """Split the full document into article-level segments.

    (b) ARTICLE-BOUNDARY-AWARE CHUNKING STRATEGY:
    We split at article boundaries BEFORE chunking into fixed-size pieces.
    Why? GDPR articles are self-contained legal units. A chunk that mixes
    Article 33 (breach notification timing) with Article 34 (communication
    to data subjects) would confuse the retriever — both topics would get
    a middling relevance score instead of one getting a high score.

    By segmenting first, we guarantee no chunk crosses an article boundary.
    Each segment tracks which article it belongs to and which pages it spans.

    Text before Article 1 (the preamble/recitals) is tagged as article "0".
    """
    # Build one continuous text with page markers so we can trace back
    full_text = ""
    page_boundaries: list[tuple[int, int]] = []  # (char_start, page_number)
    for page in pages:
        start = len(full_text)
        full_text += page["text"] + "\n"
        page_boundaries.append((start, page["page_number"]))

    def _page_for_char(pos: int) -> int:
        """Return the page number for a character position in full_text."""
        result = 1
        for start, page_num in page_boundaries:
            if start <= pos:
                result = page_num
            else:
                break
        return result

    # Find all article start positions
    matches = list(ARTICLE_PATTERN.finditer(full_text))

    segments = []

    # Preamble / recitals (everything before first Article match)
    first_article_pos = matches[0].start() if matches else len(full_text)
    if first_article_pos > 0:
        preamble_text = full_text[:first_article_pos].strip()
        if preamble_text:
            segments.append({
                "article_number": "0",
                "text": preamble_text,
                "start_page": 1,
                "end_page": _page_for_char(first_article_pos),
            })

    # Each article: from its match start to the next article's match start
    for i, match in enumerate(matches):
        article_num = match.group(1)
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        text = full_text[start:end].strip()
        if text:
            segments.append({
                "article_number": article_num,
                "text": text,
                "start_page": _page_for_char(start),
                "end_page": _page_for_char(end),
            })

    return segments


# ============================================================
# Step 3: Chunk each article segment into ~500-token pieces
# ============================================================


def chunk_article(segment: dict) -> list[dict]:
    """Split an article segment into token-sized chunks with overlap.

    Uses tiktoken's cl100k_base tokenizer for accurate token counting.
    Chunks are ~CHUNK_SIZE_TOKENS tokens with CHUNK_OVERLAP_TOKENS overlap
    so context isn't lost at boundaries.

    Each chunk gets a chunk_index_in_article (0-indexed) so we can reconstruct
    the reading order within an article if needed.
    """
    text = segment["text"]
    tokens = TOKENIZER.encode(text)

    if len(tokens) <= CHUNK_SIZE_TOKENS:
        return [{
            "chunk_id": str(uuid.uuid4()),
            "text": text,
            "article_number": segment["article_number"],
            "page_number": segment["start_page"],
            "chunk_index_in_article": 0,
            "token_count": len(tokens),
        }]

    chunks = []
    start = 0
    chunk_index = 0

    while start < len(tokens):
        end = min(start + CHUNK_SIZE_TOKENS, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = TOKENIZER.decode(chunk_tokens)

        chunks.append({
            "chunk_id": str(uuid.uuid4()),
            "text": chunk_text,
            "article_number": segment["article_number"],
            "page_number": segment["start_page"],
            "chunk_index_in_article": chunk_index,
            "token_count": len(chunk_tokens),
        })

        # Advance by (chunk_size - overlap) so consecutive chunks share
        # CHUNK_OVERLAP_TOKENS tokens of context at boundaries.
        start += CHUNK_SIZE_TOKENS - CHUNK_OVERLAP_TOKENS
        chunk_index += 1

    return chunks


# ============================================================
# Step 4: Embed chunks using Voyage AI with retry
# ============================================================


def embed_chunks(chunks: list[dict], client: voyageai.Client) -> list[list[float]]:
    """Embed all chunks using Voyage AI's batch embedding endpoint.

    WHY VOYAGE AI:
    Voyage is Anthropic's officially recommended embedding partner. It offers
    quality comparable to OpenAI text-embedding-3-small and supports asymmetric
    retrieval via input_type — a feature that improves retrieval precision for free.

    ASYMMETRIC RETRIEVAL (input_type="document" vs "query"):
    Voyage trains its models to distinguish between documents and queries.
    Documents are dense paragraphs meant to be *found*; queries are short
    questions meant to *find*. By telling the model which role each text plays,
    embeddings are optimized for their side of the retrieval pair. This gives
    ~2-5% better retrieval precision vs treating both the same way.
    Here we use input_type="document" because we're embedding source chunks.
    At query time (in the retriever), we use input_type="query".

    (c) BATCHING AND RETRY APPROACH:
    Voyage supports up to 128 texts per API call. We batch at that limit for
    maximum throughput. On failure (rate limits, transient errors), we use
    exponential backoff: wait 1s, 2s, 4s, 8s, 16s before giving up. Each batch
    is retried independently so a failure in batch 5 doesn't re-embed batches 1-4.
    """
    all_embeddings: list[list[float]] = [[] for _ in chunks]
    texts = [c["text"] for c in chunks]

    total_batches = (len(texts) + EMBEDDING_BATCH_SIZE - 1) // EMBEDDING_BATCH_SIZE

    for batch_idx in range(total_batches):
        batch_start = batch_idx * EMBEDDING_BATCH_SIZE
        batch_end = min(batch_start + EMBEDDING_BATCH_SIZE, len(texts))
        batch_texts = texts[batch_start:batch_end]

        backoff = INITIAL_BACKOFF_SECONDS
        for attempt in range(MAX_RETRIES):
            try:
                result = client.embed(
                    texts=batch_texts,
                    model=EMBEDDING_MODEL,
                    input_type="document",
                )
                for i, embedding in enumerate(result.embeddings):
                    all_embeddings[batch_start + i] = embedding
                print(f"  Batch {batch_idx + 1}/{total_batches} embedded ({len(batch_texts)} chunks)")
                break
            except Exception as e:
                if attempt == MAX_RETRIES - 1:
                    print(f"  FATAL: Batch {batch_idx + 1} failed after {MAX_RETRIES} retries: {_redact_secrets(str(e))}")
                    raise
                print(f"  Batch {batch_idx + 1} failed (attempt {attempt + 1}): {_redact_secrets(str(e))}. Retrying in {backoff:.1f}s...")
                time.sleep(backoff)
                backoff *= 2

    return all_embeddings


# ============================================================
# Step 5: Ensure Qdrant collection exists with correct dimensions
# ============================================================


def ensure_collection(client: QdrantClient, force_reset: bool = False) -> None:
    """Ensure the Qdrant collection exists with the correct vector dimensions.

    DIMENSION-AWARE COLLECTION MANAGEMENT:
    You cannot mix embedding dimensions in one Qdrant collection (e.g., 1536
    from OpenAI and 1024 from Voyage). Rather than silently dropping data on
    every run, we handle this safely:

    - If --reset flag is passed: always drop and recreate (explicit intent)
    - If collection doesn't exist: create it
    - If collection exists with MATCHING dimensions: keep it, upsert into it
    - If collection exists with WRONG dimensions: drop and recreate, because
      the existing vectors are incompatible anyway (no data is usable)

    This prevents the footgun of accidentally nuking a good collection on a
    routine re-run, while still handling provider switches gracefully.
    """
    exists = client.collection_exists(QDRANT_COLLECTION)

    if force_reset and exists:
        print(f"  --reset flag: dropping existing '{QDRANT_COLLECTION}' collection")
        client.delete_collection(QDRANT_COLLECTION)
        exists = False

    if exists:
        info = client.get_collection(QDRANT_COLLECTION)
        existing_dim = info.config.params.vectors.size
        if existing_dim != EMBEDDING_DIMENSIONS:
            print(
                f"  Dimension mismatch: collection has {existing_dim}d vectors, "
                f"config expects {EMBEDDING_DIMENSIONS}d. Recreating collection."
            )
            client.delete_collection(QDRANT_COLLECTION)
            exists = False
        else:
            print(f"  Collection '{QDRANT_COLLECTION}' exists with correct dimensions ({existing_dim}d). Upserting.")

    if not exists:
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(
                size=EMBEDDING_DIMENSIONS,
                distance=Distance.COSINE,
            ),
        )
        print(f"  Created collection '{QDRANT_COLLECTION}' ({EMBEDDING_DIMENSIONS}d, cosine)")


def upsert_to_qdrant(
    chunks: list[dict],
    embeddings: list[list[float]],
    client: QdrantClient,
) -> None:
    """Upsert all chunk vectors into the Qdrant collection.

    Uses local file-based storage (QdrantClient(path=...)) so data persists
    across runs without Docker. For HF Spaces deployment, we'll switch to
    in-memory mode and load from a pre-computed parquet file instead.
    """
    points = [
        PointStruct(
            id=chunk["chunk_id"],
            vector=embedding,
            payload={
                "text": chunk["text"],
                "article_number": chunk["article_number"],
                "page_number": chunk["page_number"],
                "chunk_index_in_article": chunk["chunk_index_in_article"],
                "token_count": chunk["token_count"],
            },
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]

    # Upsert in batches of 100
    UPSERT_BATCH = 100
    for i in range(0, len(points), UPSERT_BATCH):
        batch = points[i : i + UPSERT_BATCH]
        client.upsert(collection_name=QDRANT_COLLECTION, points=batch)

    print(f"  Upserted {len(points)} points to '{QDRANT_COLLECTION}' collection")


# ============================================================
# Main
# ============================================================


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Ingest GDPR PDF into Qdrant")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Force drop and recreate the Qdrant collection",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("GDPR Ingestion Pipeline")
    print(f"  Embedding: {EMBEDDING_MODEL} ({EMBEDDING_DIMENSIONS}d)")
    print("=" * 60)

    # 1. Extract
    print("\n[1/5] Extracting text from PDF...")
    pages = extract_pages(GDPR_PDF_PATH)
    print(f"  Extracted {len(pages)} pages")

    # 2. Segment into articles
    print("\n[2/5] Segmenting into articles...")
    segments = segment_into_articles(pages)
    article_count = len([s for s in segments if s["article_number"] != "0"])
    print(f"  Found {article_count} articles + preamble/recitals")

    # 3. Chunk
    print("\n[3/5] Chunking (target: {0} tokens, overlap: {1} tokens)...".format(
        CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS
    ))
    all_chunks: list[dict] = []
    for segment in segments:
        all_chunks.extend(chunk_article(segment))
    total_tokens = sum(c["token_count"] for c in all_chunks)
    print(f"  Created {len(all_chunks)} chunks ({total_tokens:,} tokens total)")

    # 4. Embed
    print("\n[4/5] Embedding chunks with {0}...".format(EMBEDDING_MODEL))
    voyage_client = voyageai.Client(api_key=VOYAGE_API_KEY)
    embeddings = embed_chunks(all_chunks, voyage_client)

    # 5. Upsert to Qdrant
    print("\n[5/5] Upserting to Qdrant (local storage: {0})...".format(QDRANT_STORAGE_PATH))
    qdrant_client = QdrantClient(path=QDRANT_STORAGE_PATH)
    ensure_collection(qdrant_client, force_reset=args.reset)
    upsert_to_qdrant(all_chunks, embeddings, qdrant_client)

    # Summary
    print("\n" + "=" * 60)
    print("DONE")
    print(f"  Pages:    {len(pages)}")
    print(f"  Articles: {article_count}")
    print(f"  Chunks:   {len(all_chunks)}")
    print(f"  Tokens:   {total_tokens:,}")
    print("=" * 60)


if __name__ == "__main__":
    main()
