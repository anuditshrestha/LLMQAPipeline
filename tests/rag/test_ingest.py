import docx
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from rag.config import chunk_settings
from rag.extract import Block, extract
from rag.ingest import file_hash, find_files


def make_pdf(path, pages: list[list[str]]) -> None:
    writer = PdfWriter()
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    for lines in pages:
        page = writer.add_blank_page(612, 792)
        stream = DecodedStreamObject()
        stream.set_data(("BT /F1 12 Tf 14 TL 72 720 Td " + " ".join(f"({x}) Tj T*" for x in lines) + " ET").encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    writer.write(path)


def test_pdf_keeps_page_numbers_and_drops_repeated_headers(tmp_path):
    path = tmp_path / "a.pdf"
    make_pdf(path, [["Annual Report", f"Fact {w} is on this page.", "It has a second line.", "And a third line.",
                     "And a fourth line.", f"Page {i}"] for i, w in enumerate(["red", "green", "blue"], 1)])
    blocks = extract(path)
    assert [b.page for b in blocks] == [1, 2, 3]
    assert "Fact green" in blocks[1].text
    assert not any("Annual" in b.text or "Page" in b.text for b in blocks)


def test_docx_keeps_headings_and_table_order(tmp_path):
    path = tmp_path / "a.docx"
    d = docx.Document()
    d.add_heading("Costs", 1)
    d.add_paragraph("Before the table.")
    cells = d.add_table(1, 2).rows[0].cells
    cells[0].text, cells[1].text = "Fuel", "40"
    d.add_paragraph("After the table.")
    d.save(path)
    assert extract(path) == [Block("Costs", heading=True), Block("Before the table."), Block("Fuel | 40"),
                             Block("After the table.")]


def test_markdown_code_is_not_a_heading(tmp_path):
    path = tmp_path / "a.md"
    path.write_text("# Title\nText.\n\n```\n# comment\n\ncode\n```\n")
    assert extract(path) == [Block("Title", heading=True), Block("Text."), Block("```\n# comment\n\ncode\n```")]


@pytest.mark.parametrize("name", ["bad.pdf", "bad.docx", "empty.txt"])
def test_unusable_files_give_a_clear_error(tmp_path, name):
    path = tmp_path / name
    path.write_text("" if name == "empty.txt" else "not really this format")
    with pytest.raises(ValueError):
        extract(path)


def test_find_files_skips_hidden_locked_and_unsupported(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ["b.txt", "sub/a.MD", ".hidden.txt", "~$b.docx", "photo.png"]:
        (tmp_path / name).write_text("x")
    assert [p.name for p in find_files(tmp_path)] == ["b.txt", "a.MD"]


def test_hash_changes_with_the_content(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("one")
    first = file_hash(path)
    assert file_hash(path) == first
    path.write_text("two")
    assert file_hash(path) != first


def test_passages_may_not_exceed_the_models_limit(monkeypatch):
    monkeypatch.setenv("CHUNK_TOKENS", "600")
    with pytest.raises(ValueError):
        chunk_settings()
