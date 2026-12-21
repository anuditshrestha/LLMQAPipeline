"""Database tests use a throwaway database, never your real one. They skip if Postgres is not running."""
import hashlib
from uuid import uuid4

import numpy as np
import psycopg
import pytest

from rag import embedding
from rag.config import database_settings
from rag.db import connect, migrate


@pytest.fixture(scope="session")
def test_db():
    try:
        admin = psycopg.connect(**database_settings(), autocommit=True, connect_timeout=3)
    except (RuntimeError, psycopg.OperationalError) as e:
        pytest.skip(f"Postgres is not available: {e}")
    name = f"rag_test_{uuid4().hex[:8]}"
    with admin:
        admin.execute(f"CREATE DATABASE {name}")
        try:
            migrate(dbname=name)
            yield name
        finally:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
def con(test_db):
    """A connection whose changes are undone after each test."""
    connection = connect(dbname=test_db)
    connection.execute("SELECT 1")   # opens the outer transaction; otherwise con.transaction() would commit
    yield connection
    connection.rollback()
    connection.close()


@pytest.fixture
def embedded(monkeypatch):
    """Every text sent to the stand-in embedder."""
    seen: list[str] = []

    def fake(texts):
        seen.extend(texts)
        seeds = [int(hashlib.sha256(t.encode()).hexdigest()[:8], 16) for t in texts]
        return [np.random.default_rng(s).normal(size=384).astype(np.float32) for s in seeds]

    monkeypatch.setattr(embedding, "embed_passages", fake)
    monkeypatch.setattr(embedding, "count_tokens", lambda text: len(text.split()))
    return seen
