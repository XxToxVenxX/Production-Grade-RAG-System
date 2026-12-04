from typing import Protocol

from config.settings import EMBEDDING_BATCH_SIZE


class EmbeddingError(Exception):
    pass


class Embedder(Protocol):
    def embed_documents(self, document_texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query_text: str) -> list[float]: ...


def split_into_batches(items: list, batch_size: int) -> list[list]:
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")
    return [items[start_index : start_index + batch_size] for start_index in range(0, len(items), batch_size)]


def embed_documents_in_batches(
    embedder: Embedder, document_texts: list[str], batch_size: int = EMBEDDING_BATCH_SIZE
) -> list[list[float]]:
    all_vectors: list[list[float]] = []
    for text_batch in split_into_batches(document_texts, batch_size):
        batch_vectors = embedder.embed_documents(text_batch)
        if len(batch_vectors) != len(text_batch):
            raise EmbeddingError(
                f"Embedder returned {len(batch_vectors)} vectors for {len(text_batch)} texts"
            )
        all_vectors.extend(batch_vectors)
    return all_vectors
