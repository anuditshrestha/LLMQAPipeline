"""Measure retrieval with the question-answer pairs that llmqa generated.

Each pair keeps the quote that proves its answer. A retrieved passage is right if it comes from the same
document and contains that quote. The pairs' own passages were split differently, so ids cannot be compared.
"""
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import psycopg

from llmqa.checks import quote_similarity
from llmqa.chunker import split_sentences
from llmqa.evaluate import rate
from llmqa.models import QARecord

from .retrieval import retrieve

KS = (1, 3, 5)
SAME_QUOTE = 0.85   # the threshold llmqa used to accept the quote in the first place


@dataclass(frozen=True)
class Case:
    question: str
    source: str
    quote: str
    right: frozenset[int]   # ids of the passages that contain the quote


def name_of(source: str) -> str:
    """The same name for a URL and its downloaded file: ".../report.pdf" and ".../report/" give "report"."""
    path = Path(urlparse(source).path if "://" in source else source)
    return path.stem if path.suffix.lower() in {".pdf", ".docx", ".md", ".txt", ".html", ".htm"} else path.name


def right_passages(quote: str, passages: dict[int, str]) -> frozenset[int]:
    """Passages holding the whole quote. If it is spread over several, any that holds one of its sentences."""
    sentences = split_sentences(quote)
    holds = {i: [quote_similarity(s, text) >= SAME_QUOTE for s in sentences] for i, text in passages.items()}
    whole = frozenset(i for i, found in holds.items() if found and all(found))
    return whole or frozenset(i for i, found in holds.items() if any(found))


def build_cases(con: psycopg.Connection, records: list[QARecord]) -> tuple[list[Case], list[QARecord]]:
    """Accepted pairs matched to stored passages, and the accepted pairs that match none."""
    stored: dict[str, dict[int, str]] = {}
    for chunk_id, path, text in con.execute(
            "SELECT c.id, d.path, c.content FROM chunks c JOIN documents d ON d.id = c.document_id"):
        stored.setdefault(name_of(path), {})[chunk_id] = text
    cases, unmatched = [], []
    for r in records:
        if r.accepted:
            right = right_passages(r.evidence, stored.get(name_of(r.source), {}))
            if right:
                cases.append(Case(r.question, name_of(r.source), r.evidence, right))
            else:
                unmatched.append(r)
    return cases, unmatched


def first_right(found: list[int], right: frozenset[int]) -> int | None:
    """Position of the first right passage, counting from 1."""
    return next((i for i, chunk_id in enumerate(found, 1) if chunk_id in right), None)


def score(ranks: list[int | None]) -> dict:
    """recall@k: how often a right passage is in the top k. MRR@k: the average of 1/rank, or 0 if not in the top k."""
    return {f"recall@{k}": rate(sum(r is not None and r <= k for r in ranks), len(ranks)) for k in KS} | {
        f"mrr@{k}": round(sum(1 / r for r in ranks if r and r <= k) / len(ranks), 3) if ranks else None for k in KS}


def evaluate(con: psycopg.Connection, records: list[QARecord]) -> dict:
    cases, unmatched = build_cases(con, records)
    ranks = [first_right([p.chunk_id for p in retrieve(con, c.question, max(KS))], c.right) for c in cases]
    sources = sorted({c.source for c in cases})
    return {
        "passages_searched": con.execute("SELECT count(*) FROM chunks").fetchone()[0],
        "questions": len(cases),
        "unmatched": [r.id for r in unmatched],
        "overall": score(ranks),
        "by_document": {s: score([r for r, c in zip(ranks, cases) if c.source == s]) for s in sources},
        "misses": [{"question": c.question, "source": c.source, "quote": c.quote}
                   for r, c in zip(ranks, cases) if r is None]}
