import logging
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config.settings import SUPPORTED_DOCUMENT_EXTENSIONS

logger = logging.getLogger(__name__)


class PdfParsingError(Exception):
    pass


@dataclass(frozen=True)
class PageText:
    source_file_name: str
    page_number: int
    text: str


def normalize_page_text(raw_text: str) -> str:
    text_without_hyphen_breaks = re.sub(r"(\w)-\n(\w)", r"\1\2", raw_text)
    collapsed_spaces = re.sub(r"[ \t ]+", " ", text_without_hyphen_breaks)
    collapsed_blank_lines = re.sub(r"\n\s*\n+", "\n\n", collapsed_spaces)
    return collapsed_blank_lines.strip()


def discover_pdf_files(documents_directory: Path) -> list[Path]:
    if not documents_directory.exists():
        raise FileNotFoundError(f"Documents directory does not exist: {documents_directory}")
    if not documents_directory.is_dir():
        raise NotADirectoryError(f"Expected a directory but got a file: {documents_directory}")
    return sorted(
        file_path
        for file_path in documents_directory.rglob("*")
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_DOCUMENT_EXTENSIONS
    )


def open_pdf_reader(pdf_path: Path) -> PdfReader:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")
    try:
        pdf_reader = PdfReader(str(pdf_path))
    except (PdfReadError, OSError, ValueError) as reading_error:
        raise PdfParsingError(f"Could not open PDF {pdf_path.name}: {reading_error}") from reading_error
    if pdf_reader.is_encrypted:
        raise PdfParsingError(f"PDF is encrypted and cannot be parsed: {pdf_path.name}")
    return pdf_reader


def extract_single_page_text(pdf_reader: PdfReader, page_index: int, source_file_name: str) -> str:
    try:
        raw_page_text = pdf_reader.pages[page_index].extract_text() or ""
    except Exception as extraction_error:
        logger.warning(
            "Skipping page %s of %s because text extraction failed: %s",
            page_index + 1,
            source_file_name,
            extraction_error,
        )
        return ""
    return normalize_page_text(raw_page_text)


def parse_pdf_pages(pdf_path: Path) -> list[PageText]:
    pdf_reader = open_pdf_reader(pdf_path)
    parsed_pages = []
    for page_index in range(len(pdf_reader.pages)):
        page_text = extract_single_page_text(pdf_reader, page_index, pdf_path.name)
        if not page_text:
            logger.info("Page %s of %s has no extractable text", page_index + 1, pdf_path.name)
            continue
        parsed_pages.append(
            PageText(source_file_name=pdf_path.name, page_number=page_index + 1, text=page_text)
        )
    if not parsed_pages:
        logger.warning("No extractable text found in %s; it may be a scanned PDF", pdf_path.name)
    return parsed_pages
