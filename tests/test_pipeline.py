import json

import pytest

from llmqa import evaluate as ev
from llmqa.checks import is_duplicate, numbers, quality_check, quote_similarity, rule_check
from llmqa.chunker import chunk, split_sentences
from llmqa.llm import LLMError, OllamaClient
from llmqa.loaders import clean, drop_running_headers, html_text, load
from llmqa.models import Document, Judgement, QABatch, QADraft, QARecord
from llmqa.pipeline import export, pick_evenly, read_records, run
from llmqa.report import write_report

PASSAGE = "Apollo 11 launched on July 16, 1969. The crew had 3 members. It landed on the Moon four days later."


def record(**kw):
    base = dict(id="c-0", chunk_id="c", source="s", passage=PASSAGE, question="When did Apollo 11 launch?",
                answer="It launched on July 16, 1969.", evidence="Apollo 11 launched on July 16, 1969.")
    return QARecord(**(base | kw))


class FakeLLM:
    """Returns one good pair per passage, plus a repeat; approves or rejects everything."""
    def __init__(self, supported=True):
        self.supported, self.judged = supported, 0

    def ask(self, prompt, schema, temperature=0.0):
        if schema is Judgement:
            self.judged += 1
            return Judgement(reason="because", supported=self.supported)
        good = QADraft(question="When did Apollo 11 launch?", answer="July 16, 1969.",
                       evidence="Apollo 11 launched on July 16, 1969.")
        return QABatch(pairs=[good, good])


def test_clean_joins_wrapped_and_hyphenated_lines():
    assert clean("risk man-\nagement is\nhard\n\nNext") == "risk management is hard\n\nNext"


def test_running_headers_are_dropped_but_body_text_stays():
    bodies = [[f"{word} line {i}" for i in range(8)] for word in ("alpha", "beta", "gamma")]
    pages = ["\n".join(["My Report 1.0", *body, f"Page {n}"]) for n, body in enumerate(bodies)]
    # Digits are ignored when matching, so each body line needs its own word to count as unique.
    assert drop_running_headers(pages) == ["\n".join(body) for body in bodies]


def test_html_keeps_prose_and_drops_navigation():
    html = b"<body><nav><li>Menu</li></nav><main><p>Real text.</p><script>x()</script></main></body>"
    assert html_text(html) == "Real text."


def test_load_rejects_empty_file(tmp_path):
    (tmp_path / "a.txt").write_text("  \n ")
    with pytest.raises(ValueError, match="No text"):
        load(str(tmp_path / "a.txt"))


def test_chunks_cover_text_once_and_respect_size():
    sentences = [f"This is sentence number {w} and it talks about a simple topic." for w in "abcdefghijklmnopqrst"]
    chunks = chunk(Document(source="s", text=" ".join(sentences)), max_words=60)
    assert " ".join(c.text for c in chunks) == " ".join(sentences)
    assert all(len(c.text.split()) <= 60 for c in chunks)


def test_table_of_contents_is_skipped():
    assert chunk(Document(source="s", text="Overview ........ 4 Risks ........ 9 " * 20)) == []


def test_sentence_split():
    assert split_sentences("One is here. Two is here? Yes.") == ["One is here.", "Two is here?", "Yes."]


def test_quote_similarity():
    assert quote_similarity("apollo 11 LAUNCHED on July 16 1969", PASSAGE) == 1.0
    assert quote_similarity("The rocket was built in Alabama by engineers", PASSAGE) < 0.5


def test_numbers_ignore_commas_and_trailing_stop():
    assert numbers("In 1969, 1,500 people paid 2.5.") == {"1969", "1500", "2.5"}


@pytest.mark.parametrize("change, expected", [
    ({}, None),
    ({"evidence": "Apollo 11 launched on July 16, 1969. It landed on the Moon four days later."}, None),
    ({"evidence": "Apollo 11 launched on July 16, 1969. The rocket was built in Alabama."}, "evidence_not_found"),
    ({"question": "Launch date"}, "malformed"),
    ({"question": "What does the passage say about Apollo?"}, "not_standalone"),
    ({"evidence": "The rocket was built in Alabama by engineers."}, "evidence_not_found"),
    ({"answer": "It launched in 1968."}, "number_not_in_source"),
])
def test_rules(change, expected):
    failure = rule_check(record(**change))
    assert (failure and failure[0]) == expected


def test_judge_runs_only_after_rules_pass():
    llm = FakeLLM(supported=False)
    assert quality_check(record(answer="It launched in 1968."), llm)[0] == "number_not_in_source"
    assert llm.judged == 0
    assert quality_check(record(), llm)[0] == "judge_unsupported"


def test_duplicates():
    kept = ["When did Apollo 11 launch?"]
    assert is_duplicate("When did the Apollo 11 launch?", kept)
    assert not is_duplicate("Who commanded Apollo 11?", kept)


def test_pick_evenly_spreads_over_the_document():
    assert pick_evenly(list(range(10)), 3) == [0, 3, 6]
    assert pick_evenly([1, 2], 0) == [1, 2]


def test_run_export_and_report(tmp_path):
    source = tmp_path / "a.txt"
    source.write_text(PASSAGE + " " + "The mission was watched by many people around the whole world. " * 4)
    records, stats = run([str(source)], FakeLLM())
    assert (stats["generated"], stats["accepted"], stats["rejected_by"]) == (2, 1, {"duplicate": 1})
    export(records, stats | {"model": "fake"}, tmp_path)
    assert read_records(tmp_path) == records
    lines = ((tmp_path / "train.jsonl").read_text() + (tmp_path / "val.jsonl").read_text()).splitlines()
    assert json.loads(lines[0])["messages"][1]["content"] == "July 16, 1969."
    assert "Apollo 11" in write_report(tmp_path).read_text()


def test_report_escapes_html(tmp_path):
    export([record(question="Is <script>alert(1)</script> safe here?", rejected_by="malformed")],
           {"sources": ["s"], "passages": 1, "generated": 1, "accepted": 0, "rejected_by": {}, "model": "m"}, tmp_path)
    assert "<script>" not in write_report(tmp_path).read_text()


def test_wilson_matches_known_value():
    low, high = ev.wilson(8, 10)
    assert (round(low, 3), round(high, 3)) == (0.490, 0.943)


def test_human_agreement_weights_by_real_share():
    # 90 accepted and 10 rejected; every accepted label agrees, every rejected label disagrees.
    records = [record(id=str(i), accepted=i < 90, rejected_by=None if i < 90 else "malformed") for i in range(100)]
    labels = {str(i): True for i in list(range(5)) + list(range(90, 95))}
    assert ev.human_agreement(records, labels)["agreement_weighted"] == 0.9


def test_planted_errors_really_change_the_answer():
    records = [record(id=str(i), chunk_id=str(i), accepted=True, answer=f"It was {i + 1960}.") for i in range(5)]
    originals = {r.id: r.answer for r in records}
    planted = ev.planted_errors(records)
    assert len(planted["answer_swapped"]) == len(planted["number_changed"]) == 5
    assert all(r.answer != originals[r.id] for group in planted.values() for r in group)


def test_client_retries_then_caches(tmp_path):
    client, calls = OllamaClient(cache_dir=tmp_path), []

    class Response:
        def __init__(self, content): self.content = content
        def raise_for_status(self): pass
        def json(self): return {"message": {"content": self.content}}

    def post(url, json):
        calls.append(json["options"]["seed"])
        return Response("not json" if len(calls) == 1 else '{"reason": "ok", "supported": true}')

    client.http.post = post
    assert client.ask("p", Judgement).supported
    assert calls == [0, 1]
    client.http.post = lambda url, json: Response("still not json")
    with pytest.raises(LLMError):
        client.ask("another prompt", Judgement)
