"""What the app can do. The command line uses this, and a web API can import the same functions."""
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import psycopg

from llmqa.pipeline import read_records

from . import evaluate as evaluation
from . import generation, llm, retrieval
from . import ingest as ingestion
from .config import chunk_settings, generation_settings, retrieval_settings
from .db import connect


@dataclass(frozen=True)
class Stats:
    documents: dict[str, int]    # file type -> how many
    passages: int
    average_tokens: int
    embedding_models: list[str]
    last_ingested: datetime | None
    questions: int               # calls to Claude
    spent_usd: float
    budget_usd: float


@contextmanager
def session() -> Iterator[psycopg.Connection]:
    """One database connection, with the two usual setup problems explained."""
    try:
        with connect(autocommit=True) as con:
            yield con
    except psycopg.OperationalError as e:
        raise RuntimeError(f"Cannot use the database. Is it running? Start it with: docker compose up -d --wait\n{e}") from e
    except psycopg.ProgrammingError as e:   # tables, columns or the vector type are missing
        raise RuntimeError(f"The database is not set up. Run: python -m rag.db\n{e}") from e


def ingest(folder: Path, force: bool = False, progress: Callable[[str], None] = lambda _: None) -> ingestion.Summary:
    chunk_settings()   # report a bad setting once, not once per file
    with session() as con:
        return ingestion.ingest(con, folder, force, progress)


def search(question: str, k: int | None = None, min_similarity: float | None = None) -> list[retrieval.Passage]:
    """The closest passages, without calling Claude. Settings left out come from .env."""
    default_k, default_cutoff = retrieval_settings()
    with session() as con:
        return retrieval.retrieve(con, question, default_k if k is None else k,
                                  default_cutoff if min_similarity is None else min_similarity)


def ask(question: str, k: int | None = None, min_similarity: float | None = None) -> generation.Answer:
    """Answer from the documents. Costs money, up to RAG_BUDGET_USD in total."""
    default_k, default_cutoff = retrieval_settings()
    with session() as con:
        return generation.answer(con, question, default_k if k is None else k,
                                 default_cutoff if min_similarity is None else min_similarity)


def stats() -> Stats:
    with session() as con:
        types = dict(con.execute("SELECT file_type, count(*) FROM documents GROUP BY 1 ORDER BY 1").fetchall())
        last = con.execute("SELECT max(ingested_at) FROM documents").fetchone()[0]
        passages, average, models = con.execute(
            "SELECT count(*), coalesce(round(avg(token_count)), 0)::int, "
            "coalesce(array_agg(DISTINCT embedding_model), '{}') FROM chunks").fetchone()
        questions = con.execute("SELECT count(*) FROM api_calls WHERE cost_usd > 0").fetchone()[0]
        return Stats(types, passages, average, models, last, questions, llm.spent(con), generation_settings()[1])


def evaluate(data: Path) -> dict:
    """Score retrieval with the accepted pairs in an llmqa dataset folder. Does not call Claude."""
    try:
        records = read_records(data)
    except FileNotFoundError as e:
        raise ValueError(f"No question-answer pairs in {data}. Create them with: llmqa run") from e
    with session() as con:
        return evaluation.evaluate(con, records)
