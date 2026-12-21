"""Settings, read from environment variables or the .env file at the project root."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
MIGRATIONS = ROOT / "migrations"

load_dotenv(ROOT / ".env")   # real environment variables take priority


def database_settings() -> dict[str, str]:
    """Connection arguments for psycopg."""
    try:
        return {"host": os.getenv("POSTGRES_HOST", "127.0.0.1"), "port": os.getenv("POSTGRES_PORT", "5434"),
                "user": os.environ["POSTGRES_USER"], "password": os.environ["POSTGRES_PASSWORD"],
                "dbname": os.environ["POSTGRES_DB"]}
    except KeyError as e:
        raise RuntimeError(f"{e.args[0]} is not set. Copy .env.example to .env and fill it in.") from e


def chunk_settings() -> tuple[int, int]:
    """Passage size and overlap, in tokens."""
    from .embedding import MAX_TOKENS
    size, overlap = int(os.getenv("CHUNK_TOKENS", "350")), int(os.getenv("CHUNK_OVERLAP", "50"))
    if not 0 <= overlap < size <= MAX_TOKENS:
        raise ValueError(f"Need 0 <= CHUNK_OVERLAP < CHUNK_TOKENS <= {MAX_TOKENS}, the embedding model's limit")
    return size, overlap


def retrieval_settings() -> tuple[int, float | None]:
    """How many passages to fetch, and the lowest similarity to accept (None = no cutoff)."""
    cutoff = os.getenv("RAG_MIN_SIMILARITY", "").strip()
    return int(os.getenv("RAG_TOP_K", "4")), float(cutoff) if cutoff else None


def generation_settings() -> tuple[str, float]:
    """The Claude model, and the most this project may ever spend on it in US dollars."""
    return os.getenv("RAG_MODEL", "claude-haiku-5-5"), float(os.getenv("RAG_BUDGET_USD", "5"))
