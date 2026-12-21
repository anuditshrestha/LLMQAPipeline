"""Split text into passages on sentence boundaries.

Passages do not overlap, so no text is shared between the train and validation splits.
"""
import hashlib
import re

from .models import Chunk, Document

SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for block in text.split("\n\n") for s in SENTENCE_END.split(block) if s.strip()]


def is_prose(text: str) -> bool:
    """Skip tables of contents, reference lists and other text with few real sentences."""
    words = text.split()
    letters = sum(c.isalpha() or c.isspace() for c in text) / max(len(text), 1)
    enders = len(re.findall(r"[a-z)][.!?](?:\s|$)", text))
    return len(words) >= 40 and letters > 0.88 and "...." not in text and enders >= 2


def chunk(document: Document, max_words: int = 220) -> list[Chunk]:
    groups: list[list[str]] = [[]]
    size = 0
    for sentence in split_sentences(document.text):
        n = len(sentence.split())
        if groups[-1] and size + n > max_words:
            groups.append([])
            size = 0
        groups[-1].append(sentence)
        size += n
    texts = [" ".join(g) for g in groups if g]
    return [Chunk(id=hashlib.sha256(f"{document.source}\0{t}".encode()).hexdigest()[:12],
                  source=document.source, text=t) for t in texts if is_prose(t)]
