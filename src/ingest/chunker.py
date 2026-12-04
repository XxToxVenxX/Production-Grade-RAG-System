import hashlib
from dataclasses import dataclass

from config.settings import (
    CHUNK_OVERLAP_IN_TOKENS,
    CHUNK_SIZE_IN_TOKENS,
    MINIMUM_TRAILING_CHUNK_SIZE_IN_TOKENS,
)
from src.ingest.pdf_parser import PageText
from src.ingest.tokenizer import Tokenizer


class ChunkingConfigurationError(ValueError):
    pass


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    source_file_name: str
    chunk_index: int
    start_page_number: int
    end_page_number: int
    token_count: int
    text: str

    def to_metadata(self) -> dict:
        return {
            "source_file_name": self.source_file_name,
            "chunk_index": self.chunk_index,
            "start_page_number": self.start_page_number,
            "end_page_number": self.end_page_number,
            "token_count": self.token_count,
        }


@dataclass(frozen=True)
class TokenWindow:
    start_position: int
    end_position: int


def validate_chunking_parameters(chunk_size_in_tokens: int, chunk_overlap_in_tokens: int) -> None:
    if chunk_size_in_tokens <= 0:
        raise ChunkingConfigurationError("Chunk size must be a positive number of tokens")
    if chunk_overlap_in_tokens < 0:
        raise ChunkingConfigurationError("Chunk overlap cannot be negative")
    if chunk_overlap_in_tokens >= chunk_size_in_tokens:
        raise ChunkingConfigurationError("Chunk overlap must be smaller than chunk size")


def build_chunk_id(source_file_name: str, chunk_index: int, chunk_text: str) -> str:
    content_fingerprint = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:12]
    return f"{source_file_name}::chunk-{chunk_index:05d}::{content_fingerprint}"


def tokenize_pages_with_page_numbers(
    document_pages: list[PageText], tokenizer: Tokenizer
) -> tuple[list[int], list[int]]:
    document_token_ids: list[int] = []
    token_page_numbers: list[int] = []
    for page in document_pages:
        page_token_ids = tokenizer.encode(page.text + "\n\n")
        document_token_ids.extend(page_token_ids)
        token_page_numbers.extend([page.page_number] * len(page_token_ids))
    return document_token_ids, token_page_numbers


def plan_token_windows(
    total_token_count: int,
    chunk_size_in_tokens: int,
    chunk_overlap_in_tokens: int,
    minimum_trailing_chunk_size_in_tokens: int = MINIMUM_TRAILING_CHUNK_SIZE_IN_TOKENS,
) -> list[TokenWindow]:
    validate_chunking_parameters(chunk_size_in_tokens, chunk_overlap_in_tokens)
    if total_token_count <= 0:
        return []
    step_size_in_tokens = chunk_size_in_tokens - chunk_overlap_in_tokens
    planned_windows = []
    window_start_position = 0
    while True:
        window_end_position = min(window_start_position + chunk_size_in_tokens, total_token_count)
        planned_windows.append(TokenWindow(window_start_position, window_end_position))
        if window_end_position >= total_token_count:
            break
        window_start_position += step_size_in_tokens
    if len(planned_windows) > 1:
        trailing_window = planned_windows[-1]
        new_tokens_in_trailing_window = trailing_window.end_position - planned_windows[-2].end_position
        if new_tokens_in_trailing_window < minimum_trailing_chunk_size_in_tokens:
            planned_windows.pop()
            previous_window = planned_windows.pop()
            planned_windows.append(TokenWindow(previous_window.start_position, total_token_count))
    return planned_windows


def chunk_document_pages(
    document_pages: list[PageText],
    tokenizer: Tokenizer,
    chunk_size_in_tokens: int = CHUNK_SIZE_IN_TOKENS,
    chunk_overlap_in_tokens: int = CHUNK_OVERLAP_IN_TOKENS,
) -> list[TextChunk]:
    if not document_pages:
        return []
    source_file_names = {page.source_file_name for page in document_pages}
    if len(source_file_names) != 1:
        raise ValueError(f"Expected pages from one document but got {sorted(source_file_names)}")
    source_file_name = source_file_names.pop()
    document_token_ids, token_page_numbers = tokenize_pages_with_page_numbers(document_pages, tokenizer)
    token_windows = plan_token_windows(
        len(document_token_ids), chunk_size_in_tokens, chunk_overlap_in_tokens
    )
    document_chunks = []
    for chunk_index, token_window in enumerate(token_windows):
        window_token_ids = document_token_ids[token_window.start_position : token_window.end_position]
        window_page_numbers = token_page_numbers[token_window.start_position : token_window.end_position]
        chunk_text = tokenizer.decode(window_token_ids).strip()
        if not chunk_text:
            continue
        document_chunks.append(
            TextChunk(
                chunk_id=build_chunk_id(source_file_name, chunk_index, chunk_text),
                source_file_name=source_file_name,
                chunk_index=chunk_index,
                start_page_number=min(window_page_numbers),
                end_page_number=max(window_page_numbers),
                token_count=len(window_token_ids),
                text=chunk_text,
            )
        )
    return document_chunks
