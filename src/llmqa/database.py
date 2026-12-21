"""Save passages and question-answer pairs, with every decision, to one SQLite file."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .models import QARecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS passages (
    id     TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    text   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pairs (
    id          TEXT PRIMARY KEY,
    passage_id  TEXT NOT NULL REFERENCES passages(id),
    question    TEXT NOT NULL,
    answer      TEXT NOT NULL,
    evidence    TEXT NOT NULL,
    accepted    INTEGER NOT NULL CHECK (accepted IN (0, 1)),
    rejected_by TEXT,
    detail      TEXT NOT NULL,
    human_label INTEGER CHECK (human_label IN (0, 1)),   -- NULL until someone labels it
    saved_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS pairs_by_passage ON pairs(passage_id);
"""


def read_labels(out: Path) -> dict[str, bool]:
    path = out / "labels.json"
    return json.loads(path.read_text()) if path.exists() else {}


def save_records(db: Path, records: list[QARecord], labels: dict[str, bool]) -> dict[str, int]:
    """Saving a passage again replaces its pairs, so nothing is stored twice. All or nothing."""
    passages = {r.chunk_id: (r.chunk_id, r.source, r.passage) for r in records}
    with closing(sqlite3.connect(db)) as con:
        con.execute("PRAGMA foreign_keys = ON")
        con.executescript(SCHEMA)
        with con:   # one transaction
            con.executemany("INSERT INTO passages VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE SET "
                            "source = excluded.source, text = excluded.text", passages.values())
            con.executemany("DELETE FROM pairs WHERE passage_id = ?", [(p,) for p in passages])
            con.executemany(
                "INSERT INTO pairs (id, passage_id, question, answer, evidence, accepted, rejected_by, detail, "
                "human_label) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(r.id, r.chunk_id, r.question, r.answer, r.evidence, r.accepted, r.rejected_by, r.detail,
                  labels.get(r.id)) for r in records])
        total, accepted, labelled = con.execute(
            "SELECT count(*), coalesce(sum(accepted), 0), count(human_label) FROM pairs").fetchone()
    return {"pairs": total, "accepted": accepted, "labelled": labelled}
