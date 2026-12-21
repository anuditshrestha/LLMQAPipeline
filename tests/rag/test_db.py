import numpy as np
import psycopg
import pytest

from rag.db import migrate


def add_document(con) -> int:
    return con.execute("INSERT INTO documents (path, sha256, file_type) VALUES ('a.txt', 'x', 'txt') "
                       "RETURNING id").fetchone()[0]


def add_chunk(con, doc: int, index: int, vector: np.ndarray) -> None:
    con.execute("INSERT INTO chunks (document_id, chunk_index, content, token_count, embedding, embedding_model) "
                "VALUES (%s, %s, %s, 1, %s, 'test')", (doc, index, f"chunk {index}", vector))


def axis(i: int, size: int = 384) -> np.ndarray:
    vector = np.zeros(size, dtype=np.float32)
    vector[i] = 1
    return vector


def test_migrations_run_only_once(test_db):
    assert migrate(dbname=test_db) == []


def test_nearest_vector_comes_first(con):
    doc = add_document(con)
    for i in range(3):
        add_chunk(con, doc, i, axis(i))
    query = axis(1) + 0.1 * axis(2)
    rows = con.execute("SELECT chunk_index FROM chunks ORDER BY embedding <=> %s", (query,)).fetchall()
    assert [r[0] for r in rows] == [1, 2, 0]


def test_wrong_vector_size_is_refused(con):
    doc = add_document(con)
    with pytest.raises(psycopg.errors.DataException):
        add_chunk(con, doc, 0, axis(0, size=10))


def test_deleting_a_document_deletes_its_chunks(con):
    doc = add_document(con)
    add_chunk(con, doc, 0, axis(0))
    con.execute("DELETE FROM documents WHERE id = %s", (doc,))
    assert con.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
