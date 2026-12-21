"""Keep the database in step with a folder of documents."""
import hashlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from . import embedding
from .chunking import Chunk, chunk
from .config import chunk_settings
from .extract import READERS, extract


@dataclass
class Summary:
    saved: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    chunks: int = 0   # passages embedded in this run


def find_files(folder: Path) -> Iterator[Path]:
    """Supported files, in a stable order. Skips hidden files and Word's ~$ lock files."""
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder")
    for path in sorted(folder.rglob("*")):
        hidden = any(part.startswith((".", "~$")) for part in path.relative_to(folder).parts)
        if path.is_file() and not hidden and path.suffix.lower() in READERS:
            yield path


def file_hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def split_file(path: Path) -> list[Chunk]:
    size, overlap = chunk_settings()
    return chunk(extract(path), embedding.count_tokens, size, overlap)


def is_current(con: psycopg.Connection, path: Path, sha256: str) -> bool:
    """True if this exact file is stored with today's model and passage settings."""
    return con.execute(
        "SELECT 1 FROM documents d WHERE path = %s AND sha256 = %s AND chunk_tokens = %s AND chunk_overlap = %s "
        "AND NOT EXISTS (SELECT 1 FROM chunks WHERE document_id = d.id AND embedding_model <> %s)",
        (str(path), sha256, *chunk_settings(), embedding.MODEL)).fetchone() is not None


def save_file(con: psycopg.Connection, path: Path, sha256: str) -> int:
    """Replace a file's passages. The slow work comes first, so a failure leaves the old version in place."""
    chunks = split_file(path)
    vectors = embedding.embed_passages([c.text for c in chunks])
    with con.transaction():
        con.execute("DELETE FROM documents WHERE path = %s", (str(path),))   # its chunks go too
        document_id = con.execute(
            "INSERT INTO documents (path, sha256, file_type, chunk_tokens, chunk_overlap) "
            "VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (str(path), sha256, path.suffix.lower().lstrip("."), *chunk_settings())).fetchone()[0]
        con.cursor().executemany(
            "INSERT INTO chunks (document_id, chunk_index, page, content, token_count, embedding, embedding_model) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            [(document_id, c.index, c.page, c.text, c.tokens, v, embedding.MODEL)
             for c, v in zip(chunks, vectors, strict=True)])
    return len(chunks)


def remove_deleted(con: psycopg.Connection, folder: Path) -> list[str]:
    """Forget files that were in this folder and no longer exist, so answers never cite them."""
    gone = [path for (path,) in con.execute("SELECT path FROM documents ORDER BY path").fetchall()
            if Path(path).is_relative_to(folder) and not Path(path).exists()]
    con.execute("DELETE FROM documents WHERE path = ANY(%s)", (gone,))
    return gone


def ingest(con: psycopg.Connection, folder: Path, force: bool = False,
           progress: Callable[[str], None] = lambda _: None) -> Summary:
    """Add new files, replace changed ones and skip the rest. `con` should be in autocommit mode."""
    folder = folder.resolve()
    summary = Summary()
    for path in find_files(folder):
        name = str(path)
        try:
            sha256 = file_hash(path)
            if not force and is_current(con, path, sha256):
                summary.unchanged.append(name)
                progress(f"unchanged  {path.name}")
                continue
            n = save_file(con, path, sha256)
        except (ValueError, OSError) as e:
            summary.failed[name] = str(e)
            progress(f"FAILED     {path.name}: {e}")
            continue
        summary.saved.append(name)
        summary.chunks += n
        progress(f"saved      {path.name}: {n} passages")
    summary.removed = remove_deleted(con, folder)
    for name in summary.removed:
        progress(f"removed    {Path(name).name}: the file no longer exists")
    return summary
