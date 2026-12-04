import math
import os
import time
from collections.abc import Callable

from config.settings import (
    GEMINI_API_KEY_ENVIRONMENT_VARIABLE,
    GEMINI_DOCUMENT_PREFIX_TEMPLATE,
    GEMINI_EMBEDDING_DIMENSIONS,
    GEMINI_EMBEDDING_MODEL_NAME,
    GEMINI_MAXIMUM_RETRY_ATTEMPTS,
    GEMINI_QUERY_PREFIX_TEMPLATE,
)
from src.ingest.embedder import EmbeddingError
from src.ingest.retry_policy import RetriesExhaustedError, call_with_retry


class EmbeddingConfigurationError(EmbeddingError):
    pass


def read_api_key_from_environment(environment_variable_name: str = GEMINI_API_KEY_ENVIRONMENT_VARIABLE) -> str:
    api_key = os.environ.get(environment_variable_name, "").strip()
    if not api_key:
        raise EmbeddingConfigurationError(
            f"Set the {environment_variable_name} environment variable to your Gemini API key"
        )
    return api_key


def create_gemini_client(api_key: str):
    try:
        from google import genai

        return genai.Client(api_key=api_key)
    except Exception as client_error:
        raise EmbeddingConfigurationError(f"Could not create Gemini client: {client_error}") from client_error


def format_document_for_embedding(document_text: str, document_title: str = "none") -> str:
    return GEMINI_DOCUMENT_PREFIX_TEMPLATE.format(document_title=document_title, document_text=document_text)


def format_query_for_embedding(query_text: str) -> str:
    return GEMINI_QUERY_PREFIX_TEMPLATE.format(query_text=query_text)


def normalize_vector(vector_values: list[float]) -> list[float]:
    vector_length = math.sqrt(sum(value * value for value in vector_values))
    if vector_length == 0:
        raise EmbeddingError("Received a zero-length embedding vector")
    return [float(value) / vector_length for value in vector_values]


def build_embedding_contents(formatted_texts: list[str]) -> list:
    from google.genai import types

    return [types.Content(parts=[types.Part.from_text(text=formatted_text)]) for formatted_text in formatted_texts]


def build_embedding_config(output_dimensions: int):
    from google.genai import types

    return types.EmbedContentConfig(output_dimensionality=output_dimensions)


class GeminiEmbedder:
    def __init__(
        self,
        gemini_client=None,
        model_name: str = GEMINI_EMBEDDING_MODEL_NAME,
        output_dimensions: int = GEMINI_EMBEDDING_DIMENSIONS,
        maximum_retry_attempts: int = GEMINI_MAXIMUM_RETRY_ATTEMPTS,
        sleep_function: Callable[[float], None] = time.sleep,
    ):
        self._gemini_client = gemini_client or create_gemini_client(read_api_key_from_environment())
        self._model_name = model_name
        self._output_dimensions = output_dimensions
        self._maximum_retry_attempts = maximum_retry_attempts
        self._sleep_function = sleep_function

    def embed_documents(self, document_texts: list[str]) -> list[list[float]]:
        if not document_texts:
            return []
        return self._embed_formatted_texts([format_document_for_embedding(text) for text in document_texts])

    def embed_query(self, query_text: str) -> list[float]:
        return self._embed_formatted_texts([format_query_for_embedding(query_text)])[0]

    def _embed_formatted_texts(self, formatted_texts: list[str]) -> list[list[float]]:
        embedding_response = self._request_embeddings(formatted_texts)
        returned_embeddings = getattr(embedding_response, "embeddings", None) or []
        if len(returned_embeddings) != len(formatted_texts):
            raise EmbeddingError(
                f"Gemini returned {len(returned_embeddings)} embeddings for {len(formatted_texts)} texts"
            )
        return [normalize_vector(list(embedding.values)) for embedding in returned_embeddings]

    def _request_embeddings(self, formatted_texts: list[str]):
        try:
            return call_with_retry(
                lambda: self._gemini_client.models.embed_content(
                    model=self._model_name,
                    contents=build_embedding_contents(formatted_texts),
                    config=build_embedding_config(self._output_dimensions),
                ),
                operation_description=f"Gemini embedding of {len(formatted_texts)} texts",
                maximum_attempts=self._maximum_retry_attempts,
                sleep_function=self._sleep_function,
            )
        except RetriesExhaustedError as exhausted_error:
            raise EmbeddingError(str(exhausted_error)) from exhausted_error
        except Exception as request_error:
            raise EmbeddingError(f"Gemini embedding request failed: {request_error}") from request_error
