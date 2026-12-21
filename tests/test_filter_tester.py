from collections import Counter

from llmqa.checks import quote_similarity
from llmqa.models import Judgement, QARecord
from llmqa.tester import filter_tester as tester
from llmqa.tester.filter_tester import BrokenAnswer, Plan

PAIR = QARecord(id="c-0", chunk_id="c", source="s", passage="Mira designed the hall. Paul built the hall.",
                question="Who designed the town hall?", answer="Mira designed the hall.",
                evidence="Mira designed the hall.", accepted=True)


class FakeLLM:
    """An agent that always picks one attack, and a judge with a fixed verdict."""
    def __init__(self, supported, new_answer="Paul designed the hall."):
        self.supported, self.new_answer = supported, new_answer

    def ask(self, prompt, schema, temperature=0.0):
        if schema is Plan:
            return Plan(reason="r", attack="swap_names")
        if schema is BrokenAnswer:
            return BrokenAnswer(new_answer=self.new_answer, what_is_wrong="w")
        return Judgement(reason="j", supported=self.supported)


def test_fixed_cases_are_well_formed():
    cases = tester.load_cases()
    assert Counter(ok for _, ok, _ in cases) == {True: 14, False: 28}
    # A good case, or a bad case about its answer, must not fail just because its quote is off.
    assert all(quote_similarity(r.evidence, r.passage) == 1 for kind, _, r in cases if kind != "fake_quote")


def test_scores_follow_the_judge():
    result = tester.run_cases(FakeLLM(supported=False))
    assert result["bad_answers_caught"]["rate"] == 1 and result["good_answers_kept"]["hits"] == 0
    assert len(result["wrong"]) == 14


def test_agent_records_caught_and_missed_attacks():
    assert tester.run_agent([PAIR], FakeLLM(supported=False))["caught"] == 1
    assert tester.run_agent([PAIR], FakeLLM(supported=True))["suspected_failures"] == 1


def test_agent_does_not_count_an_unchanged_answer():
    result = tester.run_agent([PAIR], FakeLLM(True, new_answer=PAIR.answer))
    assert result["attacks_run"] == 0 and result["steps"][0]["result"] == "no_attack_written"


def test_agent_tries_every_attack_before_repeating():
    steps = tester.run_agent([PAIR] * 6, FakeLLM(supported=False))["steps"]
    assert {s["attack"] for s in steps} == set(tester.ATTACKS)


def test_agent_may_follow_up_an_attack_that_got_through():
    tried = Counter(list(tester.ATTACKS)) + Counter(["overclaim"])
    assert "overclaim" in tester.allowed_attacks(tried, Counter(["overclaim"]))
    assert "overclaim" not in tester.allowed_attacks(tried, Counter())


def test_report_renders():
    result = {"cases": tester.run_cases(FakeLLM(True)), "inputs": tester.run_input_checks(),
              "agent": tester.run_agent([PAIR], FakeLLM(True))}
    text = tester.to_markdown(result)
    assert "Suspected failures" in text and "Paul designed the hall." in text


def test_awkward_files_never_crash_or_become_passages():
    assert [x for x in tester.run_input_checks() if not x["passed"]] == []
