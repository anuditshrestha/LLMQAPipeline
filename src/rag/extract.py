"""Turn a file into cleaned blocks of text: headings and paragraphs, with page numbers for PDFs."""
import re
from dataclasses import dataclass
from pathlib import Path

import docx
from docx.table import Table
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from llmqa.loaders import clean, drop_running_headers, html_text

DOT_LEADERS = re.compile(r"(?:\.\s?){4,}")   # "Introduction ........ 4" in a table of contents


@dataclass(frozen=True)
class Block:
    text: str
    page: int | None = None
    heading: bool = False


def extract(path: Path) -> list[Block]:
    """Read one file. Raises ValueError if it is damaged or holds no text."""
    try:
        blocks = READERS[path.suffix.lower()](path)
    except KeyError as e:
        raise ValueError(f"unsupported file type: {path.suffix or 'none'}") from e
    if not blocks:
        raise ValueError("no text found (a scanned PDF needs OCR first)")
    return blocks


def paragraphs(text: str, page: int | None = None) -> list[Block]:
    return [Block(p, page) for p in clean(text).split("\n\n") if p.strip()]


def read_pdf(path: Path) -> list[Block]:
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("the PDF needs a password")
        pages = [page.extract_text() or "" for page in reader.pages]
    except PyPdfError as e:
        raise ValueError(f"damaged or unreadable PDF: {e}") from e
    return [block for number, text in enumerate(drop_running_headers(pages), 1)
            for block in paragraphs(DOT_LEADERS.sub(" ", text), number)]


def read_text(path: Path) -> list[Block]:
    return paragraphs(path.read_text(encoding="utf-8-sig", errors="replace"))


def read_html(path: Path) -> list[Block]:
    return paragraphs(html_text(path.read_bytes()))


def read_markdown(path: Path) -> list[Block]:
    """Blank lines separate blocks. A fenced code block stays whole, and # inside one is not a heading."""
    blocks: list[Block] = []
    lines: list[str] = []
    fenced = False

    def flush() -> None:
        if text := "\n".join(lines).strip():
            blocks.append(Block(text))
        lines.clear()

    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            lines.append(line.rstrip())
        elif not fenced and (title := re.match(r"#{1,6}\s+(.+?)\s*#*\s*$", line)):
            flush()
            blocks.append(Block(title[1], heading=True))
        elif not fenced and not line.strip():
            flush()
        else:
            lines.append(line.rstrip())
    flush()
    return blocks


def read_docx(path: Path) -> list[Block]:
    try:
        document = docx.Document(str(path))
    except Exception as e:   # python-docx raises several unrelated types for a bad file
        raise ValueError(f"damaged or unreadable DOCX: {e}") from e
    blocks = []
    for item in document.iter_inner_content():   # paragraphs and tables, in reading order
        if isinstance(item, Table):
            rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in item.rows]
            text, heading = "\n".join(r for r in rows if r.strip(" |")), False
        else:
            text = " ".join(item.text.split())
            heading = bool(item.style and item.style.name.startswith(("Heading", "Title")))
        if text:
            blocks.append(Block(text, heading=heading))
    return blocks


READERS = {".pdf": read_pdf, ".docx": read_docx, ".md": read_markdown, ".txt": read_text,
           ".html": read_html, ".htm": read_html}
