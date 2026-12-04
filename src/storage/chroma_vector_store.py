from pathlib import Path

import chromadb
from chromadb.config import Settings

from config.settings import (
    CHROMA_ANONYMIZED_TELEMETRY,
    CHROMA_COLLECTION_NAME,
    CHROMA_DISTANCE_METRIC,
)
from src.ingest.chunker import TextChunk
from src.storage.vector_store import RetrievedChunk, VectorStoreError


def create_chroma_client(persist_directory: Path | None):
    client_settings = Settings(anonymized_telemetry=CHROMA_ANONYMIZED_TELEMETRY)
    try:
        if persist_directory is None:
            return chromadb.EphemeralClient(settings=client_settings)
        persist_directory.mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(path=str(persist_directory), settings=client_settings)
    except Exception as client_error:
        raise VectorStoreError(f"Could not start Chroma client: {client_error}") from client_error


def convert_distance_to_similarity(cosine_distance: float) -> float:
    return 1.0 - cosine_distance


def build_retrieved_chunk(chunk_id: str, chunk_text: str, chunk_metadata: dict, cosine_distance: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=chunk_text,
        source_file_name=str(chunk_metadata["source_file_name"]),
        start_page_number=int(chunk_metadata["start_page_number"]),
        end_page_number=int(chunk_metadata["end_page_number"]),
        token_count=int(chunk_metadata["token_count"]),
        similarity_score=convert_distance_to_similarity(cosine_distance),
    )


class ChromaVectorStore:
    def __init__(self, persist_directory: Path | None = None, collection_name: str = CHROMA_COLLECTION_NAME):
        self._client = create_chroma_client(persist_directory)
        try:
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": CHROMA_DISTANCE_METRIC},
                embedding_function=None,
            )
        except Exception as collection_error:
            raise VectorStoreError(f"Could not open collection {collection_name}: {collection_error}") from collection_error

    def upsert_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise VectorStoreError(f"Got {len(chunks)} chunks but {len(embeddings)} embeddings")
        if not chunks:
            return
        try:
            self._collection.upsert(
                ids=[chunk.chunk_id for chunk in chunks],
                documents=[chunk.text for chunk in chunks],
                metadatas=[chunk.to_metadata() for chunk in chunks],
                embeddings=embeddings,
            )
        except Exception as upsert_error:
            raise VectorStoreError(f"Upserting {len(chunks)} chunks failed: {upsert_error}") from upsert_error

    def search(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise VectorStoreError("top_k must be positive")
        stored_chunk_count = self.count_chunks()
        if stored_chunk_count == 0:
            return []
        try:
            query_response = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, stored_chunk_count),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as query_error:
            raise VectorStoreError(f"Vector search failed: {query_error}") from query_error
        return [
            build_retrieved_chunk(chunk_id, chunk_text, chunk_metadata, cosine_distance)
            for chunk_id, chunk_text, chunk_metadata, cosine_distance in zip(
                query_response["ids"][0],
                query_response["documents"][0],
                query_response["metadatas"][0],
                query_response["distances"][0],
            )
        ]

    def count_chunks(self) -> int:
        try:
            return self._collection.count()
        except Exception as count_error:
            raise VectorStoreError(f"Could not count chunks: {count_error}") from count_error

    def delete_chunks_for_source(self, source_file_name: str) -> None:
        try:
            self._collection.delete(where={"source_file_name": source_file_name})
        except Exception as delete_error:
            raise VectorStoreError(f"Could not delete chunks for {source_file_name}: {delete_error}") from delete_error
