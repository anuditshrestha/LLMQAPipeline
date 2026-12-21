"""The commands end to end, on a throwaway database, with stand-ins for the embedder and Claude."""
import pytest
from typer.testing import CliRunner

from rag import embedding, llm
from rag.cli import app
from rag.db import connect


@pytest.fixture
def rag(test_db, embedded, monkeypatch):
    monkeypatch.setenv("POSTGRES_DB", test_db)
    monkeypatch.setenv("RAG_TOP_K", "4")
    monkeypatch.setenv("RAG_MIN_SIMILARITY", "")
    monkeypatch.setattr(embedding, "embed_query", lambda q: embedding.embed_passages([q])[0])
    monkeypatch.setattr(llm, "complete", lambda con, system, prompt: llm.Completion("It opened in 1902 [1].", 0.0003))
    yield lambda *args: CliRunner().invoke(app, [str(a) for a in args])
    with connect(dbname=test_db, autocommit=True) as con:   # the commands really save, so clean up
        con.execute("TRUNCATE documents, api_calls CASCADE")


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "pier.txt").write_text("The pier opened in 1902.")
    (tmp_path / "ferry.txt").write_text("Ferries leave hourly.")
    return tmp_path


def test_ingest_then_ask_then_stats(rag, folder):
    assert "2 saved (2 passages)" in rag("ingest", folder).output
    assert "2 unchanged" in rag("ingest", folder).output

    plain = rag("ask", "The pier opened in 1902.")   # the stand-in embedder only matches identical text
    assert plain.exit_code == 0
    assert "It opened in 1902 [1]." in plain.output and "[1] pier.txt" in plain.output
    assert "Ferries leave hourly." not in plain.output

    detailed = rag("ask", "The pier opened in 1902.", "--show-passages").output
    assert "[1] 1.000  pier.txt" in detailed and "Ferries leave hourly." in detailed
    assert "Ferries" not in rag("ask", "The pier opened in 1902.", "--k", 1, "--show-passages").output

    assert "Documents:  2 (2 txt)" in rag("stats").output


def test_search_never_calls_claude(rag, folder, monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *args: pytest.fail("Claude was called"))
    rag("ingest", folder)
    assert "[1] 1.000  ferry.txt" in rag("search", "Ferries leave hourly.").output
    assert "No passages found." in rag("search", "Unrelated", "--min-similarity", 0.9).output


def test_stats_on_an_empty_database(rag):
    result = rag("stats")
    assert result.exit_code == 0
    assert "Documents:  0" in result.output and "never" in result.output


@pytest.mark.parametrize("args, message", [
    (("ask", " "), "question is empty"), (("ask", "x", "--k", 0), "k must be"), (("ingest", "/no/such"), "not a folder")])
def test_mistakes_get_a_short_message(rag, args, message):
    result = rag(*args)
    assert result.exit_code == 1
    assert message in result.output and "Traceback" not in result.output


def test_setup_problems_say_what_to_run(rag, monkeypatch):
    with monkeypatch.context() as m:   # undone before the fixture cleans up
        m.setenv("POSTGRES_DB", "template1")   # exists, but was never migrated
        assert "python -m rag.db" in rag("stats").output
        m.setenv("POSTGRES_PORT", "1")
        assert "docker compose up" in rag("stats").output
