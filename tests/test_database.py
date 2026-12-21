import sqlite3

import pytest

from llmqa.database import save_records
from llmqa.models import QARecord


def pair(i, **kw):
    return QARecord(**(dict(id=f"c-{i}", chunk_id="c", source="s", passage="p", question="It's a \"q\"; DROP TABLE pairs?",
                            answer="a", evidence="e", accepted=True) | kw))


def rows(db, sql):
    con = sqlite3.connect(db)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def test_saves_pairs_with_decisions_and_labels(tmp_path):
    db = tmp_path / "qa.db"
    totals = save_records(db, [pair(0), pair(1, accepted=False, rejected_by="malformed")], {"c-1": False})
    assert totals == {"pairs": 2, "accepted": 1, "labelled": 1}
    assert rows(db, "SELECT accepted, rejected_by, human_label FROM pairs ORDER BY id") == [(1, None, None), (0, "malformed", 0)]
    assert rows(db, "SELECT question FROM pairs")[0][0] == pair(0).question


def test_saving_again_replaces_instead_of_duplicating(tmp_path):
    db = tmp_path / "qa.db"
    save_records(db, [pair(0), pair(1)], {})
    save_records(db, [pair(0, answer="new")], {})
    save_records(db, [pair(9, id="d-0", chunk_id="d")], {})
    assert rows(db, "SELECT id, answer FROM pairs ORDER BY id") == [("c-0", "new"), ("d-0", "a")]


def test_a_failed_save_changes_nothing(tmp_path):
    db = tmp_path / "qa.db"
    save_records(db, [pair(0)], {})
    with pytest.raises(sqlite3.IntegrityError):
        save_records(db, [pair(1), pair(1)], {})   # repeated id
    assert rows(db, "SELECT id FROM pairs") == [("c-0",)]
