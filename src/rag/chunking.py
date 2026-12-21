"""Pack whole sentences into overlapping passages, preferring to cut where a paragraph or section ends."""
import re
from collections.abc import Callable
from dataclasses import dataclass

from .extract import Block

SENTENCE_END = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]”’]))\s+(?=[\"'(\[“‘]?[A-Z0-9])")
# A full stop after one of these rarely ends a sentence: "Dr. Smith", "Fig. 2", "J. Smith", "U.S. law".
ABBREVIATION = re.compile(r"(?:\b(?:[A-Z]|[A-Z]\.[A-Z]|e\.g|i\.e|Dr|Mr|Mrs|Ms|Prof|Fig|Sec|No|vs|al))\.$")
ENDS_SENTENCE = re.compile(r"[.!?:][\"')\]”’]*$")

Count = Callable[[str], int]


@dataclass(frozen=True)
class Chunk:
    index: int
    page: int | None   # the page the passage starts on
    text: str
    tokens: int


@dataclass
class Unit:
    """The smallest piece that is never cut: normally one sentence."""
    text: str
    page: int | None
    tokens: int
    heading: bool = False
    starts_block: bool = False


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for part in SENTENCE_END.split(text):
        if sentences and ABBREVIATION.search(sentences[-1]):
            sentences[-1] += " " + part
        elif part.strip():
            sentences.append(part.strip())
    return sentences


def halve(text: str, count: Count, size: int) -> list[str]:
    """Last resort for a sentence, table or code block larger than a whole passage."""
    if count(text) <= size or len(text) < 2:
        return [text]
    middle = len(text) // 2
    gaps = [m.start() for m in re.finditer(r"\s", text)][1:-1]
    cut = min(gaps, key=lambda g: abs(g - middle)) if gaps else middle
    halves = [text[:cut].strip(), text[cut:].strip()]
    if not all(halves):
        halves = [text[:middle], text[middle:]]
    return [piece for half in halves for piece in halve(half, count, size)]


def to_units(blocks: list[Block], count: Count, size: int) -> list[Unit]:
    # First re-join a sentence that runs over a page break.
    sentences: list[tuple[str, int | None, bool, bool]] = []
    for block in blocks:
        for i, text in enumerate([block.text] if block.heading else split_sentences(block.text)):
            if sentences and i == 0 and not block.heading:
                last, page, was_heading, starts = sentences[-1]
                if page != block.page and not was_heading and text[0].islower() and not ENDS_SENTENCE.search(last):
                    # "exam-" + "ple" is one word; loaders.clean does the same within a page.
                    joined = last[:-1] + text if re.search(r"\w-$", last) else f"{last} {text}"
                    sentences[-1] = joined, page, was_heading, starts
                    continue
            sentences.append((text, block.page, block.heading, i == 0))
    return [Unit(piece, page, count(piece), heading, starts and i == 0)
            for text, page, heading, starts in sentences
            for i, piece in enumerate(halve(text, count, size))]


def find_end(units: list[Unit], start: int, covered: int, size: int) -> int:
    """Where a passage from `start` should stop. Always goes past `covered`, so every passage adds text."""
    end, total = start, 0
    paragraph_end = None
    while end < len(units) and (end <= covered or total + units[end].tokens <= size):
        if end > covered and units[end].starts_block:
            if units[end].heading and total >= size / 2:
                return end               # a new section, and this passage is already a fair size
            if total >= size * 0.75:
                paragraph_end = end      # nearly full: a tidy place to stop
        total += units[end].tokens
        end += 1
    if end == len(units):
        return end
    if not units[end].starts_block and paragraph_end:
        end = paragraph_end
    while end - 1 > covered and units[end - 1].heading:
        end -= 1                         # a heading belongs with the text below it
    return end


def chunk(blocks: list[Block], count: Count, size: int = 350, overlap: int = 50) -> list[Chunk]:
    """`count` gives the number of tokens in a text, as the embedding model sees it."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    units = to_units(blocks, count, size)
    chunks: list[Chunk] = []
    start = covered = 0
    while covered < len(units):
        end = find_end(units, start, covered, size)
        text = units[start].text
        for unit in units[start + 1:end]:
            text += ("\n\n" if unit.starts_block else " ") + unit.text
        chunks.append(Chunk(len(chunks), units[start].page, text, count(text)))
        start = covered = end
        if end < len(units) and not units[end].heading:   # a new section needs no overlap
            shared = 0
            # Repeat whole sentences only, and leave room for the next new one.
            while start > 0 and shared + units[start - 1].tokens <= min(overlap, size - units[end].tokens):
                start -= 1
                shared += units[start].tokens
    return chunks
