"""
Retrieval module for the GDPR QA system.

Embeds a query with Voyage AI and searches the Qdrant vector store for
the most similar chunks. Uses the asymmetric retrieval pattern: documents
were embedded with input_type="document", queries are embedded with
input_type="query".

Run as CLI:
  uv run python -m app.retriever "How long to report a data breach?"
  uv run python -m app.retriever "..." --k 10 --debug
"""

import time

import voyageai
from pydantic import BaseModel
from qdrant_client import QdrantClient

from app.config import (
    EMBEDDING_MODEL,
    QDRANT_COLLECTION,
    QDRANT_STORAGE_PATH,
    VOYAGE_API_KEY,
)


class Chunk(BaseModel):
    """A retrieved chunk from the GDPR vector store."""

    chunk_id: str
    text: str
    score: float
    article_number: str
    page_number: int
    chunk_index_in_article: int
    token_count: int


# --- Module-level singleton clients ---
# Lazy initialization: we don't create clients at import time because
# (1) importing this module in tests or type-checking shouldn't open a
#     Qdrant file lock or create network connections
# (2) it would fail if qdrant_storage/ doesn't exist yet (pre-ingestion)
# The ~50ms cost on first call is negligible vs the Voyage API round-trip.
_voyage_client: voyageai.Client | None = None
_qdrant_client: QdrantClient | None = None


def _get_clients() -> tuple[voyageai.Client, QdrantClient]:
    """Return cached Voyage and Qdrant clients, creating them on first call."""
    global _voyage_client, _qdrant_client
    if _voyage_client is None:
        _voyage_client = voyageai.Client(api_key=VOYAGE_API_KEY)
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(path=QDRANT_STORAGE_PATH)
    return _voyage_client, _qdrant_client


def retrieve(query: str, k: int = 5, debug: bool = False) -> list[Chunk]:
    """Retrieve the top-k most relevant GDPR chunks for a query.

    Uses Voyage AI's asymmetric retrieval pattern:
    - Documents were embedded with input_type="document" during ingestion
    - Queries are embedded with input_type="query" here
    This tells the model to optimize embeddings for each role in the
    retrieval pair, giving ~2-5% better precision vs symmetric embedding.

    Similarity is measured by cosine distance (configured in Qdrant at
    collection creation with Distance.COSINE). Scores range from 0 to 1,
    with higher meaning more similar.

    IMPORTANT: This assumes the collection was ingested with the same
    embedding model (EMBEDDING_MODEL). Mixing models produces garbage
    results because the vector spaces are incompatible.

    Args:
        query: The user's question.
        k: Number of top results to return.
        debug: If True, returns timing info via print statements.

    Returns:
        List of Chunk objects sorted by score descending.

    Raises:
        RuntimeError: If the Qdrant collection doesn't exist.
        Exception: If the Voyage API call or Qdrant search fails.
    """
    voyage, qdrant = _get_clients()

    # Verify collection exists before querying
    if not qdrant.collection_exists(QDRANT_COLLECTION):
        raise RuntimeError(
            f"Collection '{QDRANT_COLLECTION}' does not exist. "
            f"Run scripts/ingest.py first."
        )

    # 1. Embed the query
    # input_type="query" is the other half of asymmetric retrieval —
    # paired with input_type="document" used during ingestion.
    t0 = time.perf_counter()
    result = voyage.embed(
        texts=[query],
        model=EMBEDDING_MODEL,
        input_type="query",
    )
    query_vector = result.embeddings[0]
    t_embed = time.perf_counter()

    # 2. Search Qdrant
    hits = qdrant.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_vector,
        limit=k,
    ).points
    t_search = time.perf_counter()

    if debug:
        print(f"  [debug] Voyage embed: {(t_embed - t0) * 1000:.0f}ms")
        print(f"  [debug] Qdrant search: {(t_search - t_embed) * 1000:.0f}ms")
        print(f"  [debug] Total: {(t_search - t0) * 1000:.0f}ms")

    # 3. Convert to Chunk objects
    chunks = [
        Chunk(
            chunk_id=str(hit.id),
            text=hit.payload["text"],
            score=hit.score,
            article_number=hit.payload["article_number"],
            page_number=hit.payload["page_number"],
            chunk_index_in_article=hit.payload["chunk_index_in_article"],
            token_count=hit.payload["token_count"],
        )
        for hit in hits
    ]

    return chunks


# ============================================================
# CLI test
# ============================================================

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Test GDPR retriever")
    parser.add_argument("query", help="The question to search for")
    parser.add_argument(
        "--k", type=int, default=5, help="Number of results (default: 5)"
    )
    parser.add_argument("--debug", action="store_true", help="Print latency breakdown")
    args = parser.parse_args()

    print(f'Query: "{args.query}"')
    print(f"Model: {EMBEDDING_MODEL} | Top {args.k} results")
    print("=" * 60)

    try:
        results = retrieve(args.query, k=args.k, debug=args.debug)

        if not results:
            print("\nNo results found.")
            sys.exit(0)

        for i, chunk in enumerate(results, 1):
            article_label = (
                f"Article {chunk.article_number}"
                if chunk.article_number != "0"
                else "Preamble"
            )
            preview = chunk.text[:200].replace("\n", " ")
            print(
                f"\n[{i}] Score: {chunk.score:.4f} | {article_label} | Page {chunk.page_number} | Chunk {chunk.chunk_index_in_article}"
            )
            print(f"    {preview}...")

        print("\n" + "=" * 60)
    except RuntimeError as e:
        print(f"\nError: {e}")
        sys.exit(1)
    finally:
        # Workaround for qdrant-client local-mode shutdown bug:
        # If the client's __del__ runs during interpreter teardown,
        # sys.meta_path is already None and an ImportError spills out.
        # Closing explicitly here while the import system is still alive.
        _, qdrant = _get_clients()
        qdrant.close()
