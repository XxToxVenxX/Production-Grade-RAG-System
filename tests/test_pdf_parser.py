import pytest

from src.ingest.pdf_parser import (
    PdfParsingError,
    discover_pdf_files,
    normalize_page_text,
    parse_pdf_pages,
)
from tests.pdf_fixtures import create_text_pdf


def test_normalize_page_text_joins_hyphenated_line_breaks_and_collapses_spaces():
    raw_text = "pre-\nexisting   disease\n\n\n\nwaiting period  "
    assert normalize_page_text(raw_text) == "preexisting disease\n\nwaiting period"


def test_parse_pdf_pages_keeps_file_name_and_page_number(tmp_path):
    pdf_path = create_text_pdf(
        tmp_path / "health_policy.pdf",
        ["Waiting period for cataract is 24 months.", "Maternity cover is excluded."],
    )
    parsed_pages = parse_pdf_pages(pdf_path)
    assert [page.page_number for page in parsed_pages] == [1, 2]
    assert all(page.source_file_name == "health_policy.pdf" for page in parsed_pages)
    assert "cataract" in parsed_pages[0].text
    assert "Maternity" in parsed_pages[1].text


def test_parse_pdf_pages_skips_blank_pages_but_keeps_true_page_numbers(tmp_path):
    pdf_path = create_text_pdf(tmp_path / "gaps.pdf", ["First page text", "", "Third page text"])
    parsed_pages = parse_pdf_pages(pdf_path)
    assert [page.page_number for page in parsed_pages] == [1, 3]


def test_parse_pdf_pages_raises_for_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_pdf_pages(tmp_path / "missing.pdf")


def test_parse_pdf_pages_raises_parsing_error_for_corrupt_file(tmp_path):
    corrupt_pdf_path = tmp_path / "corrupt.pdf"
    corrupt_pdf_path.write_bytes(b"this is not a pdf")
    with pytest.raises(PdfParsingError):
        parse_pdf_pages(corrupt_pdf_path)


def test_discover_pdf_files_finds_nested_pdfs_case_insensitively(tmp_path):
    nested_directory = tmp_path / "irdai"
    nested_directory.mkdir()
    create_text_pdf(tmp_path / "b.pdf", ["b"])
    create_text_pdf(nested_directory / "a.PDF", ["a"])
    (tmp_path / "notes.txt").write_text("ignore me")
    discovered_names = [file_path.name for file_path in discover_pdf_files(tmp_path)]
    assert sorted(discovered_names) == ["a.PDF", "b.pdf"]


def test_discover_pdf_files_raises_for_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_pdf_files(tmp_path / "does_not_exist")
