import pytest

from src.ingest.chunker import (
    ChunkingConfigurationError,
    TokenWindow,
    chunk_document_pages,
    plan_token_windows,
)
from src.ingest.pdf_parser import PageText
from tests.fake_components import WhitespaceTokenizer


def build_page(page_number: int, word_count: int, file_name: str = "policy.pdf") -> PageText:
    page_words = [f"p{page_number}w{word_index}" for word_index in range(word_count)]
    return PageText(source_file_name=file_name, page_number=page_number, text=" ".join(page_words))


def test_plan_token_windows_overlaps_by_requested_amount():
    planned_windows = plan_token_windows(250, chunk_size_in_tokens=100, chunk_overlap_in_tokens=20)
    assert planned_windows[0] == TokenWindow(0, 100)
    assert planned_windows[1] == TokenWindow(80, 180)
    assert planned_windows[-1].end_position == 250


def test_plan_token_windows_merges_tiny_trailing_window_into_previous():
    planned_windows = plan_token_windows(
        185, chunk_size_in_tokens=100, chunk_overlap_in_tokens=20, minimum_trailing_chunk_size_in_tokens=10
    )
    assert planned_windows == [TokenWindow(0, 100), TokenWindow(80, 185)]


def test_plan_token_windows_returns_single_window_for_short_text():
    assert plan_token_windows(30, chunk_size_in_tokens=100, chunk_overlap_in_tokens=20) == [TokenWindow(0, 30)]


def test_plan_token_windows_returns_nothing_for_empty_text():
    assert plan_token_windows(0, chunk_size_in_tokens=100, chunk_overlap_in_tokens=20) == []


@pytest.mark.parametrize("chunk_size, chunk_overlap", [(0, 0), (100, -1), (100, 100), (100, 150)])
def test_plan_token_windows_rejects_invalid_parameters(chunk_size, chunk_overlap):
    with pytest.raises(ChunkingConfigurationError):
        plan_token_windows(500, chunk_size_in_tokens=chunk_size, chunk_overlap_in_tokens=chunk_overlap)


def test_chunk_document_pages_tracks_page_span_of_each_chunk():
    document_pages = [build_page(1, 60), build_page(2, 60), build_page(3, 60)]
    document_chunks = chunk_document_pages(
        document_pages, WhitespaceTokenizer(), chunk_size_in_tokens=100, chunk_overlap_in_tokens=20
    )
    assert (document_chunks[0].start_page_number, document_chunks[0].end_page_number) == (1, 2)
    assert (document_chunks[1].start_page_number, document_chunks[1].end_page_number) == (2, 3)
    assert all(chunk.source_file_name == "policy.pdf" for chunk in document_chunks)


def test_chunk_document_pages_produces_overlapping_text():
    document_chunks = chunk_document_pages(
        [build_page(1, 180)], WhitespaceTokenizer(), chunk_size_in_tokens=100, chunk_overlap_in_tokens=20
    )
    first_chunk_tail = document_chunks[0].text.split()[-20:]
    second_chunk_head = document_chunks[1].text.split()[:20]
    assert first_chunk_tail == second_chunk_head


def test_chunk_document_pages_respects_chunk_size():
    document_chunks = chunk_document_pages(
        [build_page(1, 1000)], WhitespaceTokenizer(), chunk_size_in_tokens=100, chunk_overlap_in_tokens=20
    )
    assert all(chunk.token_count <= 100 + 20 for chunk in document_chunks)
    assert [chunk.chunk_index for chunk in document_chunks] == list(range(len(document_chunks)))


def test_chunk_ids_are_unique_and_stable():
    document_pages = [build_page(1, 300)]
    first_run_ids = [chunk.chunk_id for chunk in chunk_document_pages(document_pages, WhitespaceTokenizer(), 100, 20)]
    second_run_ids = [chunk.chunk_id for chunk in chunk_document_pages(document_pages, WhitespaceTokenizer(), 100, 20)]
    assert first_run_ids == second_run_ids
    assert len(set(first_run_ids)) == len(first_run_ids)


def test_chunk_document_pages_rejects_pages_from_multiple_documents():
    with pytest.raises(ValueError):
        chunk_document_pages(
            [build_page(1, 10, "a.pdf"), build_page(2, 10, "b.pdf")], WhitespaceTokenizer()
        )


def test_chunk_document_pages_returns_empty_list_for_no_pages():
    assert chunk_document_pages([], WhitespaceTokenizer()) == []
