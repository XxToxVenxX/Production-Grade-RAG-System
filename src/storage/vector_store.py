from dataclasses import dataclass
from typing import Protocol

from src.ingest.chunker import TextChunk


class VectorStoreError(Exception):
    pass


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    source_file_name: str
    start_page_number: int
    end_page_number: int
    token_count: int
    similarity_score: float


class VectorStore(Protocol):
    def upsert_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> None: ...

    def search(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]: ...

    def count_chunks(self) -> int: ...

    def delete_chunks_for_source(self, source_file_name: str) -> None: ...
