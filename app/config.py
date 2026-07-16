"""Shared configuration constants for the GDPR QA system."""

import os

from dotenv import load_dotenv

load_dotenv()

# --- Embedding Provider ---
# We use Voyage AI instead of OpenAI for embeddings.
# Why Voyage: It's Anthropic's officially recommended embedding partner,
# offers quality comparable to OpenAI text-embedding-3-small, and doesn't
# require identity verification. Clean swap if we ever want to switch back.
EMBEDDING_PROVIDER = "voyage"
EMBEDDING_MODEL = "voyage-3-large"
EMBEDDING_DIMENSIONS = 1024
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY")

# --- OpenAI embeddings (uncomment to switch back) ---
# EMBEDDING_PROVIDER = "openai"
# EMBEDDING_MODEL = "text-embedding-3-small"
# EMBEDDING_DIMENSIONS = 1536
# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# --- LLM (used for generation, not embeddings) ---
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GENERATION_MODEL = "claude-opus-4-8"
# Max output tokens for a generated answer. Answers are a few paragraphs of
# cited legal prose; 8K leaves ample headroom without risking runaway cost.
GENERATION_MAX_TOKENS = 8000

# --- Retrieval defaults ---
DEFAULT_TOP_K = 6

# --- Chunking ---
CHUNK_SIZE_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 50

# --- Qdrant ---
QDRANT_COLLECTION = "gdpr"
QDRANT_STORAGE_PATH = "./qdrant_storage"

# --- Paths ---
GDPR_PDF_PATH = "data/raw/gdpr.pdf"
