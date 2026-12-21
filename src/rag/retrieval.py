"""Find the passages closest in meaning to a question."""
from dataclasses import dataclass
from pathlib import Path

import psycopg

from . import embedding

MAX_K = 1000   # pgvector's upper limit for hnsw.ef_search
# Up to this many passages, compare the question with every one: exact, and about 11 ms on an M4.
# The HNSW index is faster beyond that, but approximate: it can miss passages, even all of them.
EXACT_LIMIT = 50_000


@dataclass(frozen=True)
class Passage:
    chunk_id: int
    content: str
    path: str
    page: int | None
    similarity: float   # 1 means the same direction, about 0 means unrelated

    @property
    def source(self) -> str:
        """For people: "report.pdf, page 3"."""
        name = Path(self.path).name
        return name if self.page is None else f"{name}, page {self.page}"


def retrieve(con: psycopg.Connection, question: str, k: int = 4,
             min_similarity: float | None = None) -> list[Passage]:
    """The k closest passages, best first. Fewer, or none, if min_similarity rules some out."""
    if not question.strip():
        raise ValueError("The question is empty")
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}")
    vector = embedding.embed_query(question.strip())
    with con.transaction():   # these settings last only until the end of this block
        stored = con.execute("SELECT count(*) FROM (SELECT FROM chunks LIMIT %s) t", (EXACT_LIMIT + 1,)).fetchone()[0]
        # The index can only serve a plain "ORDER BY distance", so adding 0 guarantees an exact search.
        order = "(c.embedding <=> %(v)s)" + (" + 0" if stored <= EXACT_LIMIT else "")
        # The index looks at ef_search candidates (40 by default), so it could not return more than that.
        con.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(max(40, k)),))
        # Keep searching if the model filter below discards some candidates.
        con.execute("SELECT set_config('hnsw.iterative_scan', 'strict_order', true)")
        # <=> is cosine distance. Vectors from different models cannot be compared, hence the filter.
        rows = con.execute(
            "SELECT c.id, c.content, d.path, c.page, 1 - (c.embedding <=> %(v)s) "
            "FROM chunks c JOIN documents d ON d.id = c.document_id "
            f"WHERE c.embedding_model = %(model)s ORDER BY ({order}) LIMIT %(k)s",
            {"v": vector, "model": embedding.MODEL, "k": k}).fetchall()
    passages = [Passage(*row) for row in rows]
    return [p for p in passages if min_similarity is None or p.similarity >= min_similarity]
