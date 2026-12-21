"""Run the stages in order and write the dataset."""
import hashlib
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from .checks import LLM, is_duplicate, quality_check
from .chunker import chunk
from .llm import LLMError
from .loaders import load
from .models import Chunk, QABatch, QARecord

GENERATE_PROMPT = """Write up to 3 question-answer pairs from the passage, for training a question-answering model.

Rules:
- Each question must make sense on its own. Name the subject; never say "the passage" or "the text".
- Each answer must be one or two full sentences and use only facts stated in the passage.
- evidence must be one sentence copied word for word from the passage that proves the answer.
- Ask about different facts. Write fewer pairs if the passage has little to ask about.

Passage:
<<<
{passage}
>>>"""


def generate(c: Chunk, llm: LLM) -> list[QARecord]:
    batch = llm.ask(GENERATE_PROMPT.format(passage=c.text), QABatch, temperature=0.3)
    return [QARecord(id=f"{c.id}-{i}", chunk_id=c.id, source=c.source, passage=c.text, **p.model_dump())
            for i, p in enumerate(batch.pairs)]


def pick_evenly(chunks: list[Chunk], limit: int) -> list[Chunk]:
    """Spread a limited run across the whole document instead of taking its first pages."""
    if limit <= 0 or limit >= len(chunks):
        return chunks
    return [chunks[i * len(chunks) // limit] for i in range(limit)]


def run(sources: list[str], llm: LLM, limit_per_source: int = 0,
        progress: Callable[[str], None] = lambda _: None) -> tuple[list[QARecord], dict]:
    records: list[QARecord] = []
    kept: list[str] = []
    n_chunks = failed_chunks = 0
    for source in sources:
        chunks = pick_evenly(chunk(load(source)), limit_per_source)
        n_chunks += len(chunks)
        for i, c in enumerate(chunks, 1):
            try:
                drafts = generate(c, llm)
                for r in drafts:
                    failure = quality_check(r, llm)
                    if not failure and (twin := is_duplicate(r.question, kept)):
                        failure = "duplicate", twin
                    if failure:
                        r.rejected_by, r.detail = failure
                    else:
                        r.accepted = True
                        kept.append(r.question)
            except LLMError as e:
                if "Cannot reach" in str(e):
                    raise
                failed_chunks += 1
                progress(f"skipped a passage: {e}")
                continue
            records += drafts
            progress(f"{source}: passage {i}/{len(chunks)}, {len(kept)} pairs accepted so far")
    stats = {"sources": sources, "passages": n_chunks, "failed_passages": failed_chunks,
             "generated": len(records), "accepted": len(kept),
             "rejected_by": dict(Counter(r.rejected_by for r in records if r.rejected_by).most_common())}
    return records, stats


def split_of(chunk_id: str, val_percent: int = 10) -> str:
    """Split by passage, so pairs from one passage never land in both splits."""
    return "val" if int(hashlib.sha256(chunk_id.encode()).hexdigest(), 16) % 100 < val_percent else "train"


def export(records: list[QARecord], stats: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[dict]] = {"train": [], "val": []}
    for r in records:
        if r.accepted:
            rows[split_of(r.chunk_id)].append({
                "messages": [{"role": "user", "content": r.question}, {"role": "assistant", "content": r.answer}],
                "metadata": {"id": r.id, "source": r.source, "evidence": r.evidence}})
    for name, items in rows.items():
        write_jsonl(out / f"{name}.jsonl", items)
    write_jsonl(out / "all_records.jsonl", [r.model_dump() for r in records])
    stats = stats | {"train": len(rows["train"]), "val": len(rows["val"])}
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")


def write_jsonl(path: Path, items: list[dict]) -> None:
    path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")


def read_records(out: Path) -> list[QARecord]:
    lines = (out / "all_records.jsonl").read_text(encoding="utf-8").splitlines()
    return [QARecord.model_validate_json(line) for line in lines if line]
