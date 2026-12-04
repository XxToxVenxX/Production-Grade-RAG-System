import argparse
import logging
import sys
from pathlib import Path

from config.settings import DEFAULT_TOP_K, RAW_DOCUMENTS_DIRECTORY, VECTOR_STORE_PERSIST_DIRECTORY
from src.ingest.embedder import EmbeddingError
from src.ingest.gemini_embedder import GeminiEmbedder
from src.ingest.pipeline import IngestionReport, ingest_documents_directory
from src.ingest.tokenizer import TiktokenTokenizer, TokenizerLoadError
from src.observability.retrieval_logger import configure_application_logging
from src.retrieve.retriever import RetrievalError, RetrievalResult, VectorRetriever
from src.storage.chroma_vector_store import ChromaVectorStore
from src.storage.vector_store import VectorStoreError

logger = logging.getLogger(__name__)


def build_argument_parser() -> argparse.ArgumentParser:
    argument_parser = argparse.ArgumentParser(description="Production-grade RAG system")
    subcommand_parsers = argument_parser.add_subparsers(dest="command", required=True)
    ingest_parser = subcommand_parsers.add_parser("ingest", help="Parse, chunk, embed and store PDFs")
    ingest_parser.add_argument("--documents-directory", type=Path, default=RAW_DOCUMENTS_DIRECTORY)
    query_parser = subcommand_parsers.add_parser("query", help="Retrieve top-k chunks for questions")
    query_source = query_parser.add_mutually_exclusive_group(required=True)
    query_source.add_argument("--question", type=str)
    query_source.add_argument("--questions-file", type=Path, help="One question per line")
    query_parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    return argument_parser


def read_questions_file(questions_file_path: Path) -> list[str]:
    if not questions_file_path.exists():
        raise FileNotFoundError(f"Questions file does not exist: {questions_file_path}")
    return [line.strip() for line in questions_file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def format_ingestion_report(ingestion_report: IngestionReport) -> str:
    report_lines = [
        f"Ingested files: {len(ingestion_report.ingested_file_names)}",
        f"Pages: {ingestion_report.total_page_count}",
        f"Chunks: {ingestion_report.total_chunk_count}",
        f"Skipped (no text, possibly scanned): {ingestion_report.skipped_file_names}",
    ]
    report_lines.extend(f"Failed {file_name}: {reason}" for file_name, reason in ingestion_report.failed_files.items())
    return "\n".join(report_lines)


def format_retrieval_result(retrieval_result: RetrievalResult) -> str:
    result_lines = [
        f"\nQ: {retrieval_result.question}",
        f"latency={retrieval_result.latency_in_milliseconds:.1f}ms question_tokens={retrieval_result.question_token_count} retrieved_tokens={retrieval_result.retrieved_token_count}",
    ]
    for rank, retrieved_chunk in enumerate(retrieval_result.retrieved_chunks, start=1):
        result_lines.append(
            f"  {rank}. [{retrieved_chunk.similarity_score:.3f}] {retrieved_chunk.source_file_name} "
            f"pp.{retrieved_chunk.start_page_number}-{retrieved_chunk.end_page_number}: "
            f"{retrieved_chunk.text[:160]!r}"
        )
    return "\n".join(result_lines)


def run_ingest_command(documents_directory: Path) -> None:
    ingestion_report = ingest_documents_directory(
        documents_directory,
        TiktokenTokenizer(),
        GeminiEmbedder(),
        ChromaVectorStore(persist_directory=VECTOR_STORE_PERSIST_DIRECTORY),
    )
    print(format_ingestion_report(ingestion_report))


def run_query_command(questions: list[str], top_k: int) -> None:
    retriever = VectorRetriever(
        GeminiEmbedder(), ChromaVectorStore(persist_directory=VECTOR_STORE_PERSIST_DIRECTORY), TiktokenTokenizer()
    )
    for question in questions:
        print(format_retrieval_result(retriever.retrieve(question, top_k=top_k)))


def main(command_line_arguments: list[str] | None = None) -> int:
    configure_application_logging()
    parsed_arguments = build_argument_parser().parse_args(command_line_arguments)
    try:
        if parsed_arguments.command == "ingest":
            run_ingest_command(parsed_arguments.documents_directory)
        else:
            questions = (
                [parsed_arguments.question]
                if parsed_arguments.question
                else read_questions_file(parsed_arguments.questions_file)
            )
            run_query_command(questions, parsed_arguments.top_k)
    except (
        FileNotFoundError,
        NotADirectoryError,
        TokenizerLoadError,
        EmbeddingError,
        VectorStoreError,
        RetrievalError,
    ) as command_error:
        logger.error("%s", command_error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
