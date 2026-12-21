"""Everything that depends on the embedding model. To swap models, change this file.

A model with a different vector size also needs a migration, because the column is vector(384).
"""
from functools import cache

import numpy as np
from fastembed import TextEmbedding
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from tokenizers import Tokenizer

from .config import ROOT

MODEL = "BAAI/bge-small-en-v1.5"
MAX_TOKENS = 510   # the model reads 512, and adds a start and an end token itself
# BGE was trained with this in front of questions, but not passages. fastembed does not add it.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BATCH = 16         # small, to keep memory low on an 8 GB machine


@cache
def model() -> TextEmbedding:
    """Downloaded once into .cache. CPU only, so it behaves the same on the Mac and on Ubuntu."""
    return TextEmbedding(MODEL, cache_dir=str(ROOT / ".cache" / "fastembed"), providers=["CPUExecutionProvider"])


@cache
def tokenizer() -> Tokenizer:
    """Downloaded once, then read from the Hugging Face cache on disk."""
    try:
        path = hf_hub_download(MODEL, "tokenizer.json", local_files_only=True)   # no network once downloaded
    except LocalEntryNotFoundError:
        path = hf_hub_download(MODEL, "tokenizer.json")
    t = Tokenizer.from_file(path)
    t.no_truncation()   # otherwise long texts would be counted as 512
    t.no_padding()
    return t


def count_tokens(text: str) -> int:
    return len(tokenizer().encode(text, add_special_tokens=False).ids)


def embed_passages(texts: list[str]) -> list[np.ndarray]:
    """One vector of length 1 per text, in the same order."""
    return list(model().embed(texts, batch_size=BATCH))


def embed_query(question: str) -> np.ndarray:
    return next(iter(model().embed([QUERY_PREFIX + question])))
