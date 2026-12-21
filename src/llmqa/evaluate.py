"""Measure the quality filter: against human labels, and against planted errors."""
import random
import re
from math import sqrt

from .checks import LLM, judge, rule_check
from .models import QARecord


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion; stays sensible for small samples."""
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    mid, half = p + z * z / (2 * n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (mid - half) / (1 + z * z / n)), min(1.0, (mid + half) / (1 + z * z / n))


def rate(hits: int, n: int) -> dict:
    low, high = wilson(hits, n)
    return {"hits": hits, "n": n, "rate": round(hits / n, 3) if n else None,
            "ci95": [round(low, 3), round(high, 3)]}


def labelling_sample(records: list[QARecord], n: int = 50, seed: int = 0) -> list[QARecord]:
    """Half accepted, half rejected, shuffled. Duplicates are left out: they are not quality failures."""
    rng = random.Random(seed)
    good = [r for r in records if r.accepted]
    bad = [r for r in records if not r.accepted and r.rejected_by != "duplicate"]
    n_bad = min(len(bad), n // 2)
    sample = rng.sample(good, min(len(good), n - n_bad)) + rng.sample(bad, n_bad)
    rng.shuffle(sample)
    return sample


def human_agreement(records: list[QARecord], labels: dict[str, bool]) -> dict:
    """Compare filter decisions with human labels (True = good pair)."""
    pool = [r for r in records if r.rejected_by != "duplicate"]
    seen = [r for r in pool if r.id in labels]
    acc, rej = [r for r in seen if r.accepted], [r for r in seen if not r.accepted]
    good_accepted, bad_rejected = sum(labels[r.id] for r in acc), sum(not labels[r.id] for r in rej)
    result = {"labelled": len(seen), "accepted_pairs_that_are_good": rate(good_accepted, len(acc)),
              "rejected_pairs_that_are_bad": rate(bad_rejected, len(rej))}
    if acc and rej:
        # The sample is half rejected by design, so weight each half by its real share.
        share = sum(r.accepted for r in pool) / len(pool)
        result["agreement_weighted"] = round(
            share * good_accepted / len(acc) + (1 - share) * bad_rejected / len(rej), 3)
    return result


def change_number(text: str, rng: random.Random) -> str | None:
    found = list(re.finditer(r"\d+", text))
    if not found:
        return None
    m = rng.choice(found)
    return text[:m.start()] + str(int(m.group()) + rng.randint(1, 9)) + text[m.end():]


def planted_errors(records: list[QARecord], n: int = 30, seed: int = 0) -> dict[str, list[QARecord]]:
    """Break good pairs in known ways, so the right decision (reject) is known without labelling."""
    rng = random.Random(seed)
    good = [r for r in records if r.accepted]
    rng.shuffle(good)
    swapped, renumbered = [], []
    for r in good:
        # An answer from the same document but another passage: on topic, but wrong here.
        others = [o for o in good if o.source == r.source and o.chunk_id != r.chunk_id]
        if others and len(swapped) < n:
            swapped.append(r.model_copy(update={"answer": rng.choice(others).answer}))
        if len(renumbered) < n and (changed := change_number(r.answer, rng)):
            renumbered.append(r.model_copy(update={"answer": changed}))
    return {"answer_swapped": swapped, "number_changed": renumbered}


def planted_error_test(records: list[QARecord], llm: LLM, n: int = 30) -> dict:
    result = {}
    for kind, broken in planted_errors(records, n).items():
        by_rules = [rule_check(r) is not None for r in broken]
        by_judge = [not judge(r, llm).supported for r in broken]
        result[kind] = {"caught_by_rules": rate(sum(by_rules), len(broken)),
                        "caught_by_judge": rate(sum(by_judge), len(broken)),
                        "caught_by_either": rate(sum(a or b for a, b in zip(by_rules, by_judge)), len(broken))}
    return result
