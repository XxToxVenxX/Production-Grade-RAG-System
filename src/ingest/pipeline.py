import logging
from dataclasses import dataclass, field
from pathlib import Path

from src.ingest.chunker import TextChunk, chunk_document_pages
from src.ingest.embedder import Embedder, EmbeddingError, embed_documents_in_batches
from src.ingest.pdf_parser import PdfParsingError, discover_pdf_files, parse_pdf_pages
from src.ingest.tokenizer import Tokenizer
from src.storage.vector_store import VectorStore, VectorStoreError

logger = logging.getLogger(__name__)


@dataclass
class IngestionReport:
    ingested_file_names: list[str] = field(default_factory=list)
    skipped_file_names: list[str] = field(default_factory=list)
    failed_files: dict[str, str] = field(default_factory=dict)
    total_page_count: int = 0
    total_chunk_count: int = 0


def store_document_chunks(
    document_chunks: list[TextChunk], source_file_name: str, embedder: Embedder, vector_store: VectorStore
) -> None:
    chunk_embeddings = embed_documents_in_batches(embedder, [chunk.text for chunk in document_chunks])
    vector_store.delete_chunks_for_source(source_file_name)
    vector_store.upsert_chunks(document_chunks, chunk_embeddings)


def ingest_single_pdf(
    pdf_path: Path,
    tokenizer: Tokenizer,
    embedder: Embedder,
    vector_store: VectorStore,
    ingestion_report: IngestionReport,
) -> None:
    document_pages = parse_pdf_pages(pdf_path)
    if not document_pages:
        ingestion_report.skipped_file_names.append(pdf_path.name)
        return
    document_chunks = chunk_document_pages(document_pages, tokenizer)
    store_document_chunks(document_chunks, pdf_path.name, embedder, vector_store)
    ingestion_report.ingested_file_names.append(pdf_path.name)
    ingestion_report.total_page_count += len(document_pages)
    ingestion_report.total_chunk_count += len(document_chunks)
    logger.info("Ingested %s: %s pages, %s chunks", pdf_path.name, len(document_pages), len(document_chunks))


def ingest_documents_directory(
    documents_directory: Path, tokenizer: Tokenizer, embedder: Embedder, vector_store: VectorStore
) -> IngestionReport:
    ingestion_report = IngestionReport()
    for pdf_path in discover_pdf_files(documents_directory):
        try:
            ingest_single_pdf(pdf_path, tokenizer, embedder, vector_store, ingestion_report)
        except (PdfParsingError, EmbeddingError, VectorStoreError, ValueError) as ingestion_error:
            logger.error("Failed to ingest %s: %s", pdf_path.name, ingestion_error)
            ingestion_report.failed_files[pdf_path.name] = str(ingestion_error)
    return ingestion_report
