import uuid

import pytest

from src.ingest.chunker import TextChunk
from src.storage.chroma_vector_store import ChromaVectorStore
from src.storage.vector_store import VectorStoreError
from tests.fake_components import BagOfWordsEmbedder


def build_chunk(chunk_index: int, text: str, file_name: str = "policy.pdf") -> TextChunk:
    return TextChunk(
        chunk_id=f"{file_name}::{chunk_index}",
        source_file_name=file_name,
        chunk_index=chunk_index,
        start_page_number=chunk_index + 1,
        end_page_number=chunk_index + 2,
        token_count=len(text.split()),
        text=text,
    )


@pytest.fixture
def isolated_vector_store():
    return ChromaVectorStore(persist_directory=None, collection_name=f"test_{uuid.uuid4().hex}")


def test_search_returns_most_similar_chunk_with_metadata(isolated_vector_store):
    embedder = BagOfWordsEmbedder()
    stored_chunks = [
        build_chunk(0, "cataract surgery waiting period is two years"),
        build_chunk(1, "motor insurance covers third party liability"),
    ]
    isolated_vector_store.upsert_chunks(stored_chunks, embedder.embed_documents([chunk.text for chunk in stored_chunks]))
    search_results = isolated_vector_store.search(embedder.embed_documents(["cataract waiting period"])[0], top_k=1)
    assert len(search_results) == 1
    assert search_results[0].chunk_id == "policy.pdf::0"
    assert search_results[0].start_page_number == 1
    assert search_results[0].end_page_number == 2
    assert 0.0 < search_results[0].similarity_score <= 1.0


def test_search_on_empty_store_returns_no_results(isolated_vector_store):
    assert isolated_vector_store.search([0.1] * 64, top_k=5) == []


def test_search_caps_top_k_at_stored_count(isolated_vector_store):
    embedder = BagOfWordsEmbedder()
    stored_chunks = [build_chunk(0, "only one chunk here")]
    isolated_vector_store.upsert_chunks(stored_chunks, embedder.embed_documents([stored_chunks[0].text]))
    assert len(isolated_vector_store.search(embedder.embed_documents(["chunk"])[0], top_k=10)) == 1


def test_upsert_is_idempotent_for_same_chunk_ids(isolated_vector_store):
    embedder = BagOfWordsEmbedder()
    stored_chunks = [build_chunk(0, "same text")]
    stored_embeddings = embedder.embed_documents(["same text"])
    isolated_vector_store.upsert_chunks(stored_chunks, stored_embeddings)
    isolated_vector_store.upsert_chunks(stored_chunks, stored_embeddings)
    assert isolated_vector_store.count_chunks() == 1


def test_delete_chunks_for_source_removes_only_that_file(isolated_vector_store):
    embedder = BagOfWordsEmbedder()
    stored_chunks = [build_chunk(0, "alpha text", "a.pdf"), build_chunk(0, "beta text", "b.pdf")]
    isolated_vector_store.upsert_chunks(stored_chunks, embedder.embed_documents([chunk.text for chunk in stored_chunks]))
    isolated_vector_store.delete_chunks_for_source("a.pdf")
    assert isolated_vector_store.count_chunks() == 1


def test_upsert_rejects_mismatched_lengths(isolated_vector_store):
    with pytest.raises(VectorStoreError):
        isolated_vector_store.upsert_chunks([build_chunk(0, "text")], [])


def test_search_rejects_non_positive_top_k(isolated_vector_store):
    with pytest.raises(VectorStoreError):
        isolated_vector_store.search([0.1] * 64, top_k=0)
