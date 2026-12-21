"""Quality checks. Cheap deterministic rules run first; the LLM judge sees only what survives."""
import re
from collections.abc import Iterable
from difflib import SequenceMatcher
from typing import Protocol

from .chunker import split_sentences
from .models import Judgement, QARecord

STOPWORDS = set("a an and are as at be by did do does for from had has have how in is it its of on or "
                "that the their this to was were what when where which who why will with".split())
# A training question must make sense without the passage beside it.
NEEDS_PASSAGE = re.compile(
    r"\b(the|this|that) (passage|text|excerpt|paragraph|section|article|document|author)\b"
    r"|\b(mentioned|described|listed|stated|discussed) (above|here|below)\b|\baccording to (the|this) \w*$", re.I)

JUDGE_PROMPT = """You check answers against a source passage.

Passage:
<<<
{passage}
>>>

Question: {question}
Answer: {answer}

Is every claim in the answer stated in, or directly implied by, the passage, and does the answer
respond to the question? Use only the passage, not your own knowledge. If a name, number, date or
detail differs from the passage, or is missing from it, the answer is not supported.
Give a one-sentence reason, then set supported to true or false."""


class LLM(Protocol):
    def ask(self, prompt, schema, temperature=0.0): ...


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def content_words(text: str) -> set[str]:
    return {t for t in tokens(text) if t not in STOPWORDS}


def numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def quote_similarity(quote: str, passage: str) -> float:
    """1.0 for a verbatim quote, ignoring case and punctuation; lower for a loose paraphrase."""
    q, p = tokens(quote), tokens(passage)
    if not q:
        return 0.0
    if f" {' '.join(q)} " in f" {' '.join(p)} ":
        return 1.0
    return max((SequenceMatcher(None, q, p[i:i + len(q)], autojunk=False).ratio()
                for i in range(max(len(p) - len(q), 0) + 1)), default=0.0)


def rule_check(r: QARecord) -> tuple[str, str] | None:
    """Return (check name, detail) for the first rule the pair fails, or None."""
    if len(tokens(r.question)) < 4 or not r.question.strip().endswith("?"):
        return "malformed", "not a complete question"
    if not tokens(r.answer) or len(tokens(r.answer)) > 90:
        return "malformed", "answer is empty or too long"
    if NEEDS_PASSAGE.search(r.question):
        return "not_standalone", "the question refers to the passage"
    # Checked sentence by sentence: a quote may join two real sentences from different places.
    if (score := min(quote_similarity(s, r.passage) for s in split_sentences(r.evidence) or [""])) < 0.85:
        return "evidence_not_found", f"best match {score:.2f}"
    if missing := numbers(r.answer) - numbers(r.passage):
        return "number_not_in_source", ", ".join(sorted(missing))
    return None


def judge(r: QARecord, llm: LLM) -> Judgement:
    return llm.ask(JUDGE_PROMPT.format(passage=r.passage, question=r.question, answer=r.answer), Judgement)


def quality_check(r: QARecord, llm: LLM) -> tuple[str, str] | None:
    if failure := rule_check(r):
        return failure
    verdict = judge(r, llm)
    return None if verdict.supported else ("judge_unsupported", verdict.reason)


def is_duplicate(question: str, kept: Iterable[str], threshold: float = 0.7) -> str | None:
    """Return the kept question this one repeats (Jaccard overlap of content words)."""
    a = content_words(question)
    for other in kept:
        b = content_words(other)
        if a | b and len(a & b) / len(a | b) >= threshold:
            return other
    return None
