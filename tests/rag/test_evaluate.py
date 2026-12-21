import pytest

from llmqa.models import QARecord
from rag import embedding
from rag.evaluate import evaluate, first_right, name_of, right_passages, score
from rag.ingest import ingest


def record(question: str, evidence: str, source: str = "https://example.com/files/pier.pdf", accepted=True) -> QARecord:
    return QARecord(id=question, chunk_id="c", source=source, passage="p", question=question, answer="a",
                    evidence=evidence, accepted=accepted)


@pytest.mark.parametrize("source", ["https://x.org/a/NIST.AI.100-1.pdf", "/docs/NIST.AI.100-1.pdf",
                                    "https://x.org/NIST.AI.100-1/"])
def test_a_url_and_its_file_get_the_same_name(source):
    assert name_of(source) == "NIST.AI.100-1"


def test_right_passages_prefer_the_whole_quote():
    passages = {1: "The pier opened in 1902. It has two decks.", 2: "The pier opened in 1902.", 3: "Ferries leave hourly."}
    assert right_passages("The pier opened in 1902. It has two decks.", passages) == {1}
    assert right_passages("It has two decks. Ferries leave hourly.", passages) == {1, 3}   # spread over two
    assert right_passages("Nothing like this is stored anywhere.", passages) == set()


def test_scores():
    assert first_right([7, 8, 9], frozenset({9, 8})) == 2
    s = score([1, 2, 4, None])
    assert [s[f"recall@{k}"]["hits"] for k in (1, 3, 5)] == [1, 2, 3]
    assert [s[f"mrr@{k}"] for k in (1, 3, 5)] == [0.25, 0.375, 0.438]


def test_evaluate_uses_accepted_pairs_from_the_right_document(con, tmp_path, embedded, monkeypatch):
    monkeypatch.setattr(embedding, "embed_query", lambda q: embedding.embed_passages([q])[0])
    (tmp_path / "pier.txt").write_text("The pier opened in 1902.")
    (tmp_path / "copy.txt").write_text("The pier opened in 1902. Or so they say.")
    ingest(con, tmp_path)
    result = evaluate(con, [
        record("The pier opened in 1902.", "The pier opened in 1902."),   # identical text, so it ranks first
        record("Lost", "This quote is not stored in any passage."),
        record("Rejected", "The pier opened in 1902.", accepted=False)])
    assert result["questions"] == 1 and result["unmatched"] == ["Lost"]
    assert result["overall"]["recall@1"]["hits"] == 1
    assert list(result["by_document"]) == ["pier"]
