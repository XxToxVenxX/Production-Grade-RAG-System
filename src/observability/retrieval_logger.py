import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from config.settings import LOG_FORMAT, LOG_LEVEL, RETRIEVED_CHUNK_PREVIEW_CHARACTER_COUNT
from src.storage.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)


def configure_application_logging(log_level: str = LOG_LEVEL) -> None:
    logging.basicConfig(level=log_level, format=LOG_FORMAT)


def summarize_retrieved_chunk(retrieved_chunk: RetrievedChunk) -> dict:
    return {
        "chunk_id": retrieved_chunk.chunk_id,
        "source_file_name": retrieved_chunk.source_file_name,
        "start_page_number": retrieved_chunk.start_page_number,
        "end_page_number": retrieved_chunk.end_page_number,
        "token_count": retrieved_chunk.token_count,
        "similarity_score": round(retrieved_chunk.similarity_score, 4),
        "text_preview": retrieved_chunk.text[:RETRIEVED_CHUNK_PREVIEW_CHARACTER_COUNT],
    }


def build_retrieval_log_record(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    latency_in_milliseconds: float,
    question_token_count: int,
    top_k: int,
) -> dict:
    return {
        "event_type": "retrieval",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "top_k": top_k,
        "latency_in_milliseconds": round(latency_in_milliseconds, 2),
        "question_token_count": question_token_count,
        "retrieved_token_count": sum(chunk.token_count for chunk in retrieved_chunks),
        "retrieved_chunk_count": len(retrieved_chunks),
        "retrieved_chunks": [summarize_retrieved_chunk(chunk) for chunk in retrieved_chunks],
    }


def append_json_line(log_file_path: Path, log_record: dict) -> None:
    try:
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        with log_file_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(log_record, ensure_ascii=False) + "\n")
    except OSError as writing_error:
        logger.error("Could not write retrieval log to %s: %s", log_file_path, writing_error)
