"""Data passed between pipeline stages."""
from pydantic import BaseModel, Field


class Document(BaseModel):
    source: str
    text: str


class Chunk(BaseModel):
    id: str
    source: str
    text: str


class QADraft(BaseModel):
    """What the LLM must return for each pair. `evidence` is a quote from the passage."""
    question: str
    answer: str
    evidence: str


class QABatch(BaseModel):
    pairs: list[QADraft] = Field(max_length=3)


class Judgement(BaseModel):
    # `reason` comes first so the model writes its reasoning before its verdict.
    reason: str
    supported: bool


class QARecord(BaseModel):
    id: str
    chunk_id: str
    source: str
    passage: str
    question: str
    answer: str
    evidence: str
    accepted: bool = False
    rejected_by: str | None = None
    detail: str = ""
