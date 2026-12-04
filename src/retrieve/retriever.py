import logging
import time
from dataclasses import dataclass
from pathlib import Path

from config.settings import DEFAULT_TOP_K, MAXIMUM_TOP_K, RETRIEVAL_LOG_FILE_PATH
from src.ingest.embedder import Embedder, EmbeddingError
from src.ingest.tokenizer import Tokenizer, count_tokens
from src.observability.retrieval_logger import append_json_line, build_retrieval_log_record
from src.storage.vector_store import RetrievedChunk, VectorStore

logger = logging.getLogger(__name__)


class RetrievalError(Exception):
    pass


@dataclass(frozen=True)
class RetrievalResult:
    question: str
    retrieved_chunks: list[RetrievedChunk]
    latency_in_milliseconds: float
    question_token_count: int
    retrieved_token_count: int


def validate_question_and_top_k(question: str, top_k: int) -> str:
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise RetrievalError("Question must not be empty")
    if not 1 <= top_k <= MAXIMUM_TOP_K:
        raise RetrievalError(f"top_k must be between 1 and {MAXIMUM_TOP_K}, got {top_k}")
    return cleaned_question


class VectorRetriever:
    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        tokenizer: Tokenizer,
        retrieval_log_file_path: Path | None = RETRIEVAL_LOG_FILE_PATH,
    ):
        self._embedder = embedder
        self._vector_store = vector_store
        self._tokenizer = tokenizer
        self._retrieval_log_file_path = retrieval_log_file_path

    def retrieve(self, question: str, top_k: int = DEFAULT_TOP_K) -> RetrievalResult:
        cleaned_question = validate_question_and_top_k(question, top_k)
        retrieval_start_time = time.perf_counter()
        try:
            question_embedding = self._embedder.embed_texts([cleaned_question])[0]
        except (EmbeddingError, IndexError) as embedding_error:
            raise RetrievalError(f"Could not embed question: {embedding_error}") from embedding_error
        retrieved_chunks = self._vector_store.search(question_embedding, top_k)
        latency_in_milliseconds = (time.perf_counter() - retrieval_start_time) * 1000
        retrieval_result = RetrievalResult(
            question=cleaned_question,
            retrieved_chunks=retrieved_chunks,
            latency_in_milliseconds=latency_in_milliseconds,
            question_token_count=count_tokens(self._tokenizer, cleaned_question),
            retrieved_token_count=sum(chunk.token_count for chunk in retrieved_chunks),
        )
        self._log_retrieval(retrieval_result, top_k)
        return retrieval_result

    def _log_retrieval(self, retrieval_result: RetrievalResult, top_k: int) -> None:
        logger.info(
            "Retrieved %s chunks in %.1f ms for question with %s tokens",
            len(retrieval_result.retrieved_chunks),
            retrieval_result.latency_in_milliseconds,
            retrieval_result.question_token_count,
        )
        if self._retrieval_log_file_path is None:
            return
        log_record = build_retrieval_log_record(
            retrieval_result.question,
            retrieval_result.retrieved_chunks,
            retrieval_result.latency_in_milliseconds,
            retrieval_result.question_token_count,
            top_k,
        )
        append_json_line(self._retrieval_log_file_path, log_record)
