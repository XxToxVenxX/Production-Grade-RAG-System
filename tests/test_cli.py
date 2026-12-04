import pytest

from src.cli import build_argument_parser, format_ingestion_report, read_questions_file
from src.ingest.pipeline import IngestionReport


def test_query_requires_question_or_questions_file():
    with pytest.raises(SystemExit):
        build_argument_parser().parse_args(["query"])


def test_query_parses_top_k():
    parsed_arguments = build_argument_parser().parse_args(["query", "--question", "Is cataract covered?", "--top-k", "3"])
    assert parsed_arguments.top_k == 3


def test_read_questions_file_skips_blank_lines(tmp_path):
    questions_file_path = tmp_path / "questions.txt"
    questions_file_path.write_text("First?\n\n  Second?  \n")
    assert read_questions_file(questions_file_path) == ["First?", "Second?"]


def test_read_questions_file_raises_for_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_questions_file(tmp_path / "missing.txt")


def test_format_ingestion_report_lists_failures():
    ingestion_report = IngestionReport(ingested_file_names=["a.pdf"], failed_files={"b.pdf": "corrupt"})
    assert "Failed b.pdf: corrupt" in format_ingestion_report(ingestion_report)
