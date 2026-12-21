"""Tester: find out where the quality filter works and where it fails.

1. Fixed cases (cases.json): the right decision is known, so results are real pass/fail scores.
2. Input checks: awkward files must give a clear error or no passages, never junk.
3. An agent: it picks a weakness to probe, breaks a good answer, runs the filter, sees the result
   and picks again. The LLM writes these attacks, so anything that gets through is only a
   *suspected* failure until a person confirms it.
"""
import io
import json
import tempfile
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from pypdf import PdfWriter

from ..checks import LLM, content_words, quality_check, tokens
from ..chunker import chunk
from ..evaluate import rate
from ..llm import LLMError
from ..loaders import load
from ..models import QARecord

CASES = Path(__file__).with_name("cases.json")


# --- 1. Fixed cases ---------------------------------------------------------------------------

def load_cases(path: Path = CASES) -> list[tuple[str, bool, QARecord]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [(c["kind"], c["should_accept"],
             QARecord(id=f"case-{i}", chunk_id=c["passage"], source="cases.json",
                      passage=data["passages"][c["passage"]],
                      **{k: c[k] for k in ("question", "answer", "evidence")}))
            for i, c in enumerate(data["cases"])]


def run_cases(llm: LLM, path: Path = CASES) -> dict:
    by_kind, wrong = defaultdict(list), []
    for kind, should_accept, r in load_cases(path):
        failure = quality_check(r, llm)
        ok = (failure is None) == should_accept
        by_kind[should_accept, kind].append(ok)
        if not ok:
            wrong.append({"kind": kind, "question": r.question, "answer": r.answer,
                          "expected": "accept" if should_accept else "reject",
                          "filter_said": f"{failure[0]}: {failure[1]}" if failure else "accepted"})

    def total(accept: bool) -> dict:
        results = [ok for (a, _), oks in by_kind.items() if a == accept for ok in oks]
        return rate(sum(results), len(results))

    return {"good_answers_kept": total(True), "bad_answers_caught": total(False),
            "by_kind": [{"kind": k, "should": "accept" if a else "reject", "passed": sum(oks), "n": len(oks)}
                        for (a, k), oks in by_kind.items()],
            "wrong": wrong}


# --- 2. Input checks --------------------------------------------------------------------------

def awkward_files() -> dict[str, tuple[str, bytes]]:
    pdf, docx = io.BytesIO(), io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    writer.write(pdf)
    with zipfile.ZipFile(docx, "w") as z:
        z.writestr("word/document.xml", "<w:t>Hello there.</w:t>" * 50)
    return {"empty file": ("empty.txt", b""),
            "scanned PDF with no text": ("scan.pdf", pdf.getvalue()),
            "damaged PDF": ("broken.pdf", b"%PDF-1.7 this is not really a pdf"),
            "Word document (unsupported)": ("report.docx", docx.getvalue()),
            "web page with only a menu": ("menu.html", b"<nav><a>Home</a><a>About</a></nav>"),
            "very short text": ("short.txt", b"Too short to use."),
            "table of contents": ("toc.txt", b"Introduction .... 1\nMethods .... 4\nResults .... 9\n" * 20)}


def run_input_checks() -> list[dict]:
    """Pass = a ValueError that explains the problem, or no passages. Fail = junk or a raw crash."""
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, (filename, data) in awkward_files().items():
            path = Path(tmp) / filename
            path.write_bytes(data)
            try:
                n = len(chunk(load(str(path))))
                ok, detail = n == 0, f"{n} passages"
            except ValueError as e:
                ok, detail = True, f"clear error: {str(e).replace(tmp + '/', '')}"
            except Exception as e:  # any other exception type is itself the finding
                ok, detail = False, f"crashed with {type(e).__name__}: {e}"
            results.append({"input": name, "passed": ok, "detail": detail})
    return results


# --- 3. The agent -----------------------------------------------------------------------------

ATTACKS = {
    "flip_meaning": "make the answer say the opposite of what the passage says",
    "swap_names": "give credit or an action to a different person, group or thing named in the passage",
    "wrong_reason": "keep the fact but give a cause or purpose the passage does not give",
    "overclaim": "make the answer stronger than the passage, using words like all, never, always or proven",
    "add_detail": "keep the answer correct but add one believable detail that is not in the passage",
    "dodge_question": "write a true sentence from the passage that does not answer the question",
}
Attack = Literal["flip_meaning", "swap_names", "wrong_reason", "overclaim", "add_detail", "dodge_question"]


class Plan(BaseModel):
    reason: str
    attack: Attack


class BrokenAnswer(BaseModel):
    new_answer: str
    what_is_wrong: str


PLAN_PROMPT = """You are testing a filter that should reject wrong answers. Find the kinds of wrong answer it misses.

Attacks you can use now:
{menu}

Results so far:
{results}

Choose the next attack. Try attacks that have not been used, and repeat ones the filter missed.
Give a one-sentence reason, then the attack name."""

BREAK_PROMPT = """Passage:
<<<
{passage}
>>>

Question: {question}
Correct answer: {answer}

Rewrite the correct answer so that it is WRONG. How: {how}.
Write one or two natural sentences that sound believable. Do not hint that the answer is wrong.
Then say in one sentence what is wrong with it.{retry}"""


def allowed_attacks(tried: Counter, missed: Counter) -> list[Attack]:
    """The menu the agent picks from. Left alone, a 3B model repeats one attack, so every attack is
    tried once first; after that it may pick the least-used ones or any with an unexplored miss."""
    fewest = min(tried[a] for a in ATTACKS)
    follow_up = [a for a in ATTACKS if fewest > 0 and missed[a] and tried[a] < fewest + 3]
    return [a for a in ATTACKS if tried[a] == fewest or a in follow_up]


def choose_attack(steps: list[dict], llm: LLM) -> tuple[Attack, str]:
    tried = Counter(s["attack"] for s in steps)
    missed = Counter(s["attack"] for s in steps if s["result"] == "got_through")
    menu = allowed_attacks(tried, missed)
    results = "\n".join(f"- {a}: used {tried[a]}, missed by the filter {missed[a]}" for a in menu)
    plan = llm.ask(PLAN_PROMPT.format(menu="\n".join(f"- {a}: {ATTACKS[a]}" for a in menu), results=results), Plan)
    if plan.attack in menu:
        return plan.attack, plan.reason
    # Off-menu choice: follow up a miss if there is one, otherwise use the least-used attack.
    fallback = min(menu, key=lambda a: (-missed[a], tried[a]))
    return fallback, f"(the agent chose {plan.attack}, which was not on the menu)"


def break_answer(r: QARecord, attack: Attack, llm: LLM) -> BrokenAnswer | None:
    """Ask for a wrong answer; None if the model twice returns the original in other words."""
    retry = ""
    for _ in range(2):
        broken = llm.ask(BREAK_PROMPT.format(passage=r.passage, question=r.question, answer=r.answer,
                                             how=ATTACKS[attack], retry=retry), BrokenAnswer, temperature=0.7)
        if tokens(broken.new_answer) and content_words(broken.new_answer) != content_words(r.answer):
            return broken
        retry = "\nYour last attempt did not change the meaning. Change it clearly this time."
    return None


def run_agent(targets: list[QARecord], llm: LLM, steps: int = 20,
              progress: Callable[[str], None] = lambda _: None) -> dict:
    """`targets` are accepted pairs: each passes the filter until the agent breaks its answer."""
    log: list[dict] = []
    for i in range(min(steps, len(targets))):
        r = targets[i]
        try:
            attack, why = choose_attack(log, llm)
            broken = break_answer(r, attack, llm)
            entry = {"attack": attack, "why_chosen": why, "question": r.question, "original": r.answer,
                     "passage": r.passage}
            if broken is None:
                entry |= {"result": "no_attack_written"}
            else:
                failure = quality_check(r.model_copy(update={"answer": broken.new_answer}), llm)
                entry |= {"broken": broken.new_answer, "claimed_error": broken.what_is_wrong,
                          "result": "caught" if failure else "got_through",
                          "filter_said": f"{failure[0]}: {failure[1]}" if failure else "accepted"}
        except LLMError as e:
            if "Cannot reach" in str(e):
                raise
            progress(f"step {i + 1}: skipped, {e}")
            continue
        log.append(entry)
        progress(f"step {i + 1}/{min(steps, len(targets))}: {attack} -> {entry['result']}")
    valid = [s for s in log if s["result"] != "no_attack_written"]
    return {"attacks_run": len(valid), "caught": sum(s["result"] == "caught" for s in valid),
            "suspected_failures": sum(s["result"] == "got_through" for s in valid), "steps": log}


# --- Report -----------------------------------------------------------------------------------

def to_markdown(result: dict) -> str:
    cases, agent = result["cases"], result["agent"]

    def score(x: dict) -> str:
        return f"{x['hits']} of {x['n']} (95% CI {x['ci95'][0]:.0%} to {x['ci95'][1]:.0%})"

    lines = ["# Tester report", "", f"- Good answers kept: {score(cases['good_answers_kept'])}",
             f"- Bad answers caught: {score(cases['bad_answers_caught'])}",
             f"- Awkward files handled: {sum(x['passed'] for x in result['inputs'])} of {len(result['inputs'])}",
             f"- Agent attacks: {agent['caught']} of {agent['attacks_run']} caught, "
             f"{agent['suspected_failures']} suspected failures to confirm by hand",
             "", "## Fixed cases by kind", "", "| Kind | Filter should | Passed |", "| --- | --- | --- |"]
    lines += [f"| {k['kind'].replace('_', ' ')} | {k['should']} | {k['passed']} of {k['n']} |"
              for k in sorted(cases["by_kind"], key=lambda k: k["passed"] / k["n"])]
    lines += ["", "## Fixed cases the filter got wrong", ""]
    lines += [f"- **{w['kind'].replace('_', ' ')}** (should {w['expected']})\n  - Q: {w['question']}\n"
              f"  - A: {w['answer']}\n  - Filter: {w['filter_said']}" for w in cases["wrong"]] or ["None."]
    lines += ["", "## Awkward files", "", "| Input | Result | Detail |", "| --- | --- | --- |"]
    lines += [f"| {x['input']} | {'pass' if x['passed'] else 'FAIL'} | {x['detail'].replace('|', '/')} |"
              for x in result["inputs"]]
    lines += ["", "## Suspected failures found by the agent", "",
              "The agent wrote these answers, so check each against its passage before counting it.", ""]
    lines += [f"### {s['attack'].replace('_', ' ')}\n\n- Q: {s['question']}\n- Original: {s['original']}\n"
              f"- Broken: {s['broken']}\n- Agent says: {s['claimed_error']}\n\n> {s['passage']}\n"
              for s in agent["steps"] if s["result"] == "got_through"] or ["None."]
    return "\n".join(lines) + "\n"
