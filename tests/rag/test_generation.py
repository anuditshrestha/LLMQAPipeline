"""Claude is always replaced by a stand-in here, so running the tests costs nothing."""
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from rag import generation, llm
from rag.generation import NOTHING_FOUND, answer, build_prompt, cited
from rag.retrieval import Passage

PASSAGES = [Passage(1, "The pier opened in 1902.", "/docs/guide.pdf", 3, 0.9),
            Passage(2, "Ferries leave hourly.", "/docs/ferries.md", None, 0.8)]


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv("RAG_MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("RAG_BUDGET_USD", "5")


@pytest.fixture
def claude(monkeypatch):
    """Set .reply to a text or an exception; read .requests to see what would have been sent."""
    fake = SimpleNamespace(reply="It opened in 1902 [1].", stop_reason="end_turn", requests=[])

    def create(**request):
        fake.requests.append(request)
        if isinstance(fake.reply, Exception):
            raise fake.reply
        return SimpleNamespace(content=[SimpleNamespace(type="thinking", thinking=""),
                                        SimpleNamespace(type="text", text=fake.reply)],
                               stop_reason=fake.stop_reason,
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=100))

    monkeypatch.setattr(llm, "client", lambda: SimpleNamespace(messages=SimpleNamespace(create=create)))
    monkeypatch.setattr(generation, "retrieve", lambda *args: PASSAGES)
    return fake


def api_error(kind, status: int):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return kind("problem", response=httpx2.Response(status, request=request), body=None)


def test_answer_lists_only_the_sources_it_cites(con, claude):
    result = answer(con, "When did the pier open?")
    assert result.text == "It opened in 1902 [1]."
    assert result.sources == [(1, "guide.pdf, page 3")]
    assert result.cost_usd == pytest.approx(0.00015)   # 1,000 in at $0.10 and 100 out at $0.50 per million
    assert llm.spent(con) == pytest.approx(0.00015)


def test_prompt_numbers_the_passages_and_ends_with_the_question():
    prompt = build_prompt(" When? ", PASSAGES)
    assert '<passage number="2" source="ferries.md">\nFerries leave hourly.' in prompt
    assert prompt.endswith("Question: When?")


def test_citations_are_found_and_invented_numbers_are_dropped(con, claude):
    assert cited("A [2]. B [1, 3][2]. In [year] and [x1].") == [1, 2, 3]
    claude.reply = "Something [7]."
    assert answer(con, "question").sources == []


def test_nothing_retrieved_costs_nothing(con, claude, monkeypatch):
    monkeypatch.setattr(generation, "retrieve", lambda *args: [])
    assert answer(con, "question").text == NOTHING_FOUND
    assert claude.requests == [] and llm.spent(con) == 0


def test_a_call_that_could_pass_the_limit_is_never_sent(con, claude, monkeypatch):
    monkeypatch.setenv("RAG_BUDGET_USD", "0.002")
    con.execute("INSERT INTO api_calls (model, cost_usd) VALUES ('m', 0.0015)")
    with pytest.raises(llm.BudgetError):
        answer(con, "question")
    assert claude.requests == [] and llm.spent(con) == pytest.approx(0.0015)


def test_rejected_calls_are_free_but_lost_connections_count_as_worst_case(con, claude):
    claude.reply = api_error(anthropic.RateLimitError, 429)
    with pytest.raises(llm.LLMError, match="Try again"):
        answer(con, "question")
    assert llm.spent(con) == 0
    claude.reply = anthropic.APITimeoutError(request=httpx2.Request("POST", "https://api.anthropic.com"))
    with pytest.raises(llm.LLMError, match="internet"):
        answer(con, "question")
    assert llm.spent(con) > 0.0015


def test_missing_sign_in_is_explained_and_free(con, claude):
    claude.reply = TypeError("Could not resolve authentication method.")   # what the SDK raises
    with pytest.raises(llm.LLMError, match="ant auth login"):
        answer(con, "question")
    assert llm.spent(con) == 0


def test_refused_and_cut_off_answers_are_reported_and_paid_for(con, claude):
    claude.stop_reason = "refusal"
    with pytest.raises(llm.LLMError, match="declined"):
        answer(con, "question")
    claude.stop_reason = "max_tokens"
    assert "cut off" in answer(con, "question").text
    assert llm.spent(con) == pytest.approx(0.0003)


def test_a_model_without_a_known_price_is_refused(con, claude, monkeypatch):
    monkeypatch.setenv("RAG_MODEL", "some-new-model")
    with pytest.raises(llm.LLMError, match="No price"):
        answer(con, "question")
    assert claude.requests == []


def test_an_oversized_prompt_is_refused(con, claude):
    with pytest.raises(llm.LLMError, match="smaller k"):
        llm.complete(con, "system", "x" * 100_000)
    assert claude.requests == []
