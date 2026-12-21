from pathlib import Path

import pytest

from rag.chunking import chunk, split_sentences
from rag.extract import Block, extract

SAMPLE = Path(__file__).with_name("sample.md")


def words(text: str) -> int:   # a stand-in tokenizer, so these tests need no download
    return len(text.split())


def numbered(n: int, start: int = 0) -> str:
    return " ".join(f"Sentence number {i} is here." for i in range(start, start + n))   # 5 words each


def test_sentences_keep_quotes_and_abbreviations_whole():
    assert split_sentences('He said "stop." Then Dr. Lind left. See Fig. 2 for U.S. ports.') == [
        'He said "stop."', "Then Dr. Lind left.", "See Fig. 2 for U.S. ports."]


def test_size_overlap_and_no_lost_or_cut_sentences():
    chunks = chunk([Block(numbered(40))], words, size=50, overlap=10)
    assert all(c.tokens <= 50 for c in chunks)
    assert all(c.text.startswith("Sentence") and c.text.endswith("here.") for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert split_sentences(a.text)[-2:] == split_sentences(b.text)[:2]   # 10 words shared
    assert {s for c in chunks for s in split_sentences(c.text)} == set(split_sentences(numbered(40)))


def test_a_nearly_full_passage_stops_at_the_paragraph_end():
    chunks = chunk([Block(numbered(8)), Block(numbered(8, 8))], words, size=50, overlap=0)
    assert [c.text for c in chunks] == [numbered(8), numbered(8, 8)]


def test_sections_start_new_passages_with_their_heading():
    chunks = chunk(extract(SAMPLE), words, size=30, overlap=5)
    assert any(c.text.startswith("Lighthouse\n\nThe lighthouse is 31") for c in chunks)
    assert any(c.text.startswith("Ferries\n\nFerries leave") for c in chunks)
    assert not any(c.text.endswith(("Lighthouse", "Ferries")) for c in chunks)


def test_sentence_across_a_page_break_is_joined_and_keeps_its_first_page():
    pages = [Block("One is done. The pier was", 1), Block("rebuilt in 1950. Then it closed.", 2)]
    chunks = chunk(pages, words, size=8, overlap=0)
    assert [(c.page, c.text) for c in chunks] == [
        (1, "One is done."), (1, "The pier was rebuilt in 1950."), (2, "Then it closed.")]


def test_word_hyphenated_across_a_page_break_is_repaired():
    chunks = chunk([Block("This is an exam-", 1), Block("ple of it.", 2)], words, size=20, overlap=0)
    assert chunks[0].text == "This is an example of it."


@pytest.mark.parametrize("text", ["word " * 500, "x" * 500])
def test_an_oversized_sentence_is_split_without_losing_text(text):
    chunks = chunk([Block(text.strip())], lambda t: len(t) // 5 + 1, size=40, overlap=5)
    assert all(c.tokens <= 40 for c in chunks)
    assert "".join("".join(c.text.split()) for c in chunks) == "".join(text.split())


@pytest.mark.parametrize("size", [6, 11, 23, 50])
@pytest.mark.parametrize("overlap", [0, 5])
def test_every_passage_adds_text_and_fits(size, overlap):
    blocks = [Block("Title words", heading=True), Block(numbered(7)), Block("Next", heading=True),
              Block(numbered(3, 7) + " " + " ".join(f"w{i}" for i in range(30)) + "."), Block(numbered(5, 10))]
    chunks = chunk(blocks, words, size, overlap)
    assert all(c.tokens <= size for c in chunks)
    assert all(b.text not in a.text for a, b in zip(chunks, chunks[1:]))
    everything = " ".join(c.text for c in chunks)
    assert all(f"number {i} is" in everything for i in range(15))


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk([Block("Hello there.")], words, size=10, overlap=10)
