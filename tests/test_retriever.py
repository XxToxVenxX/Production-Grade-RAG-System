import json
import uuid

import pytest

from src.ingest.pipeline import ingest_documents_directory
from src.retrieve.retriever import RetrievalError, VectorRetriever
from src.storage.chroma_vector_store import ChromaVectorStore
from tests.fake_components import BagOfWordsEmbedder, WhitespaceTokenizer
from tests.pdf_fixtures import create_text_pdf


@pytest.fixture
def populated_components(tmp_path):
    documents_directory = tmp_path / "raw"
    documents_directory.mkdir()
    create_text_pdf(documents_directory / "health.pdf", ["Cataract surgery has a waiting period of 24 months.", "Maternity benefits are excluded."])
    create_text_pdf(documents_directory / "motor.pdf", ["Third party liability is mandatory for motor vehicles."])
    (documents_directory / "corrupt.pdf").write_bytes(b"not a pdf")
    tokenizer = WhitespaceTokenizer()
    embedder = BagOfWordsEmbedder()
    vector_store = ChromaVectorStore(persist_directory=None, collection_name=f"test_{uuid.uuid4().hex}")
    ingestion_report = ingest_documents_directory(documents_directory, tokenizer, embedder, vector_store)
    return tokenizer, embedder, vector_store, ingestion_report


def test_ingestion_report_lists_ingested_and_failed_files(populated_components):
    _, _, vector_store, ingestion_report = populated_components
    assert sorted(ingestion_report.ingested_file_names) == ["health.pdf", "motor.pdf"]
    assert "corrupt.pdf" in ingestion_report.failed_files
    assert ingestion_report.total_page_count == 3
    assert vector_store.count_chunks() == ingestion_report.total_chunk_count


def test_reingesting_same_directory_does_not_duplicate_chunks(populated_components, tmp_path):
    tokenizer, embedder, vector_store, first_report = populated_components
    ingest_documents_directory(tmp_path / "raw", tokenizer, embedder, vector_store)
    assert vector_store.count_chunks() == first_report.total_chunk_count


def test_retrieve_returns_relevant_chunk_and_writes_log(populated_components, tmp_path):
    tokenizer, embedder, vector_store, _ = populated_components
    log_file_path = tmp_path / "logs" / "retrieval.jsonl"
    retriever = VectorRetriever(embedder, vector_store, tokenizer, retrieval_log_file_path=log_file_path)
    retrieval_result = retriever.retrieve("third party liability motor", top_k=1)
    assert retrieval_result.retrieved_chunks[0].source_file_name == "motor.pdf"
    assert retrieval_result.question_token_count == 4
    assert retrieval_result.latency_in_milliseconds >= 0
    logged_record = json.loads(log_file_path.read_text().strip().splitlines()[-1])
    assert logged_record["retrieved_chunks"][0]["source_file_name"] == "motor.pdf"
    assert logged_record["retrieved_token_count"] == retrieval_result.retrieved_token_count


@pytest.mark.parametrize("bad_question, bad_top_k", [("", 5), ("   ", 5), ("valid", 0), ("valid", 1000)])
def test_retrieve_rejects_invalid_input(populated_components, bad_question, bad_top_k):
    tokenizer, embedder, vector_store, _ = populated_components
    retriever = VectorRetriever(embedder, vector_store, tokenizer, retrieval_log_file_path=None)
    with pytest.raises(RetrievalError):
        retriever.retrieve(bad_question, top_k=bad_top_k)
