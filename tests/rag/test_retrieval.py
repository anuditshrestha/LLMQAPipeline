from pathlib import Path

import numpy as np
import pytest

from rag import embedding, retrieval
from rag.ingest import ingest
from rag.retrieval import retrieve


def at_angle(cosine: float) -> np.ndarray:
    """A unit vector whose similarity to the test question is `cosine`."""
    v = np.zeros(384, dtype=np.float32)
    v[0], v[1] = cosine, np.sqrt(1 - cosine**2)
    return v


@pytest.fixture
def store(con, monkeypatch):
    """Save one passage per similarity value; the question itself points along the first axis."""
    monkeypatch.setattr(embedding, "embed_query", lambda q: at_angle(1.0))

    def add(similarities, model=embedding.MODEL):
        doc = con.execute("INSERT INTO documents (path, sha256, file_type) VALUES (%s, 'x', 'pdf') RETURNING id",
                          (f"/docs/{model}.pdf",)).fetchone()[0]
        con.cursor().executemany(
            "INSERT INTO chunks (document_id, chunk_index, page, content, token_count, embedding, embedding_model) "
            "VALUES (%s, %s, %s, %s, 1, %s, %s)",
            [(doc, i, i + 1, f"similarity {s}", at_angle(s), model) for i, s in enumerate(similarities)])
    return add


def test_best_first_with_source_page_and_score(con, store):
    store([0.2, 0.9, 0.5], model=embedding.MODEL)
    first, second = retrieve(con, "question", k=2)
    assert (first.content, second.content) == ("similarity 0.9", "similarity 0.5")
    assert first.similarity == pytest.approx(0.9, abs=1e-5)
    assert (first.page, first.source) == (2, "bge-small-en-v1.5.pdf, page 2")


def test_cutoff_can_leave_nothing(con, store):
    store([0.2, 0.9, 0.5])
    assert len(retrieve(con, "question", min_similarity=0.4)) == 2
    assert retrieve(con, "question", min_similarity=0.95) == []


def two_far_apart_groups(con, store) -> None:
    """Closer passages from another model, then the ones that should be found. Prefers the index if allowed."""
    store(np.linspace(0.90, 0.99, 100).tolist(), model="another-model")
    store(np.linspace(0.10, 0.80, 100).tolist())
    con.execute("SET LOCAL enable_seqscan = off")
    con.execute("SET LOCAL enable_sort = off")


def check_sixty_best(found) -> None:
    assert len(found) == 60   # more than the 40 candidates HNSW considers by default
    assert found[0].similarity == pytest.approx(0.8, abs=1e-5)
    assert [p.similarity for p in found] == sorted((p.similarity for p in found), reverse=True)


def test_small_collections_are_searched_exactly(con, store):
    # Deleted rows stay in the index for a while. These three split it into two unlinked groups,
    # and searching through the index then found nothing at all.
    con.execute("TRUNCATE documents CASCADE")   # start from an empty index
    store([0.2, 0.9, 0.5], model="deleted")
    con.execute("DELETE FROM documents")
    two_far_apart_groups(con, store)
    check_sixty_best(retrieve(con, "question", k=60))


def test_large_collections_use_the_index(con, store, monkeypatch):
    monkeypatch.setattr(retrieval, "EXACT_LIMIT", 0)
    con.execute("TRUNCATE documents CASCADE")
    two_far_apart_groups(con, store)
    plan = con.execute("EXPLAIN SELECT id FROM chunks ORDER BY embedding <=> %s LIMIT 60", (at_angle(1.0),)).fetchall()
    assert "chunks_embedding_hnsw" in str(plan)
    check_sixty_best(retrieve(con, "question", k=60))


@pytest.mark.parametrize("question, k", [("  ", 4), ("question", 0), ("question", 1001)])
def test_bad_input_is_refused(con, question, k):
    with pytest.raises(ValueError):
        retrieve(con, question, k)


def test_empty_database_returns_nothing(con, store):
    assert retrieve(con, "question") == []


@pytest.mark.parametrize("question, answer", [
    ("How tall is the lighthouse?", "31 metres"),
    ("When does the final boat of the day depart?", "22:15"),
    ("Who planned the north pier?", "Dr. Lind")])
def test_real_model_finds_the_right_section(con, tmp_path, monkeypatch, question, answer):
    if not (embedding.ROOT / ".cache" / "fastembed").exists():
        pytest.skip("the embedding model has not been downloaded")
    monkeypatch.setenv("CHUNK_TOKENS", "40")
    monkeypatch.setenv("CHUNK_OVERLAP", "0")
    (tmp_path / "guide.md").write_text(Path(__file__).with_name("sample.md").read_text())
    assert ingest(con, tmp_path).chunks >= 3
    assert answer in retrieve(con, question, k=1)[0].content
