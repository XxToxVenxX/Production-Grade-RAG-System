from typing import Protocol

from config.settings import EMBEDDING_BATCH_SIZE


class EmbeddingError(Exception):
    pass


class Embedder(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class ChromaDefaultEmbedder:
    def __init__(self):
        try:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

            self._embedding_function = DefaultEmbeddingFunction()
        except Exception as loading_error:
            raise EmbeddingError(f"Could not load the default embedding model: {loading_error}") from loading_error

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        try:
            return [list(map(float, vector)) for vector in self._embedding_function(texts)]
        except Exception as embedding_error:
            raise EmbeddingError(f"Embedding {len(texts)} texts failed: {embedding_error}") from embedding_error


def split_into_batches(items: list, batch_size: int) -> list[list]:
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")
    return [items[start_index : start_index + batch_size] for start_index in range(0, len(items), batch_size)]


def embed_texts_in_batches(
    embedder: Embedder, texts: list[str], batch_size: int = EMBEDDING_BATCH_SIZE
) -> list[list[float]]:
    all_vectors: list[list[float]] = []
    for text_batch in split_into_batches(texts, batch_size):
        batch_vectors = embedder.embed_texts(text_batch)
        if len(batch_vectors) != len(text_batch):
            raise EmbeddingError(
                f"Embedder returned {len(batch_vectors)} vectors for {len(text_batch)} texts"
            )
        all_vectors.extend(batch_vectors)
    return all_vectors
