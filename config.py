"""All settings in one place. Change values here as needed."""

from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")  # loads GROQ_API_KEY / ANTHROPIC_API_KEY from the .env file

DATA_DIR = BASE_DIR / "data"          # put your documents (.txt / .md / .pdf) here
INDEX_DIR = BASE_DIR / "index"        # chunks + embeddings are saved here

# --- Chunking (same as the first approach) ---
CHUNK_SIZE = 500        # characters per chunk
CHUNK_OVERLAP = 100     # overlap between consecutive chunks

# --- Models ---
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# --- LLM ---
LLM_PROVIDER = "groq"                     # "groq" or "claude"
GROQ_MODEL = "openai/gpt-oss-120b"       # or "qwen/qwen3.8-27b" / "openai/gpt-oss-20b"
CLAUDE_MODEL = "claude-opus-5-5"

# --- Retrieval ---
BM25_TOP_K = 20         # candidates taken from BM25
VECTOR_TOP_K = 20       # candidates taken from vector search
RRF_K = 60              # RRF constant: score = 1 / (RRF_K + rank)
FUSED_TOP_K = 20        # chunks passed to the re-ranker after fusion
FINAL_TOP_K = 4         # chunks passed to the LLM after re-ranking
