"""Load PDF, HTML, text and Markdown from disk or a URL into plain text."""
import io
import re
from collections import Counter
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from .models import Document

MAX_BYTES = 25_000_000


def load(source: str) -> Document:
    if source.startswith(("http://", "https://")):
        response = httpx.get(source, follow_redirects=True, timeout=60,
                             headers={"User-Agent": "Mozilla/5.0 (compatible; llmqa/0.1)"})
        response.raise_for_status()
        data, kind = response.content, response.headers.get("content-type", "")
    else:
        path = Path(source)
        data, kind = path.read_bytes(), path.suffix.lower()
    if len(data) > MAX_BYTES:
        raise ValueError(f"{source} is larger than {MAX_BYTES:,} bytes")

    if data[:5] == b"%PDF-":
        try:
            text = pdf_text(data)
        except PyPdfError as e:
            raise ValueError(f"{source} is a damaged or unreadable PDF: {e}") from e
    elif "html" in kind or kind == ".htm":
        text = html_text(data)
    else:
        text = data.decode("utf-8", errors="replace")
    text = clean(text)
    if not text:
        raise ValueError(f"No text found in {source} (a scanned PDF needs OCR first)")
    return Document(source=source, text=text)


def pdf_text(data: bytes) -> str:
    return "\n".join(drop_running_headers([p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages]))


def drop_running_headers(pages: list[str], edge: int = 3, min_pages: int = 3) -> list[str]:
    """Remove headers and footers: lines at a page's edge that recur on several pages."""
    def key(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip())   # "Page 4" and "Page 5" are the same footer

    split = [[line for line in page.splitlines() if line.strip()] for page in pages]
    counts = Counter(k for lines in split for k in {key(x) for x in lines[:edge] + lines[-edge:]})
    kept = []
    for lines in split:
        last = len(lines) - edge
        kept.append("\n".join(x for i, x in enumerate(lines)
                              if not ((i < edge or i >= last) and counts[key(x)] >= min_pages)))
    return kept


def html_text(data: bytes) -> str:
    soup = BeautifulSoup(data, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    # Paragraphs and list items carry the prose; menus and captions mostly do not.
    blocks = [b.get_text(" ", strip=True) for b in root.find_all(["p", "li"])]
    return "\n\n".join(b for b in blocks if b) or root.get_text(" ", strip=True)


def clean(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\r\n", "\n").replace("\u00a0", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # re-join words hyphenated at a line end
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)      # a single newline is only a line wrap
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\s*\n\s*\n\s*", "\n\n", text).strip()
