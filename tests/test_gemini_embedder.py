import math
from types import SimpleNamespace

import pytest

from config.settings import GEMINI_API_KEY_ENVIRONMENT_VARIABLE, GEMINI_EMBEDDING_MODEL_NAME
from src.ingest.embedder import EmbeddingError
from src.ingest.gemini_embedder import (
    EmbeddingConfigurationError,
    GeminiEmbedder,
    format_document_for_embedding,
    format_query_for_embedding,
    normalize_vector,
    read_api_key_from_environment,
)


class FakeApiError(Exception):
    def __init__(self, code: int):
        super().__init__(f"status {code}")
        self.code = code


class FakeModelsEndpoint:
    def __init__(self, failures_before_success=None, vector_values=(3.0, 4.0), drop_one_embedding=False):
        self.remaining_failures = list(failures_before_success or [])
        self.vector_values = list(vector_values)
        self.drop_one_embedding = drop_one_embedding
        self.received_requests = []

    def embed_content(self, model, contents, config):
        self.received_requests.append({"model": model, "contents": contents, "config": config})
        if self.remaining_failures:
            raise self.remaining_failures.pop(0)
        embedding_count = len(contents) - (1 if self.drop_one_embedding else 0)
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=self.vector_values) for _ in range(embedding_count)]
        )


def build_embedder(fake_models_endpoint: FakeModelsEndpoint, recorded_sleeps=None) -> GeminiEmbedder:
    return GeminiEmbedder(
        gemini_client=SimpleNamespace(models=fake_models_endpoint),
        maximum_retry_attempts=3,
        sleep_function=(recorded_sleeps.append if recorded_sleeps is not None else lambda _: None),
    )


def extract_sent_texts(received_request) -> list[str]:
    return [content.parts[0].text for content in received_request["contents"]]


def test_read_api_key_raises_clear_error_when_missing(monkeypatch):
    monkeypatch.delenv(GEMINI_API_KEY_ENVIRONMENT_VARIABLE, raising=False)
    with pytest.raises(EmbeddingConfigurationError, match=GEMINI_API_KEY_ENVIRONMENT_VARIABLE):
        read_api_key_from_environment()


def test_read_api_key_returns_trimmed_value(monkeypatch):
    monkeypatch.setenv(GEMINI_API_KEY_ENVIRONMENT_VARIABLE, "  secret-key  ")
    assert read_api_key_from_environment() == "secret-key"


def test_constructor_without_key_fails_fast(monkeypatch):
    monkeypatch.delenv(GEMINI_API_KEY_ENVIRONMENT_VARIABLE, raising=False)
    with pytest.raises(EmbeddingConfigurationError):
        GeminiEmbedder()


def test_document_and_query_use_different_task_prefixes():
    assert format_document_for_embedding("Cataract is covered").startswith("title: none | text: ")
    assert format_query_for_embedding("Is cataract covered?").startswith("task: search result | query: ")


def test_normalize_vector_returns_unit_length():
    assert normalize_vector([3.0, 4.0]) == [0.6, 0.8]


def test_normalize_vector_rejects_zero_vector():
    with pytest.raises(EmbeddingError):
        normalize_vector([0.0, 0.0])


def test_embed_documents_sends_one_content_per_text_and_normalizes():
    fake_models_endpoint = FakeModelsEndpoint()
    document_vectors = build_embedder(fake_models_endpoint).embed_documents(["first chunk", "second chunk"])
    sent_request = fake_models_endpoint.received_requests[0]
    assert sent_request["model"] == GEMINI_EMBEDDING_MODEL_NAME
    assert extract_sent_texts(sent_request) == [
        format_document_for_embedding("first chunk"),
        format_document_for_embedding("second chunk"),
    ]
    assert all(math.isclose(sum(value * value for value in vector), 1.0) for vector in document_vectors)


def test_embed_query_uses_query_prefix():
    fake_models_endpoint = FakeModelsEndpoint()
    build_embedder(fake_models_endpoint).embed_query("Is maternity covered?")
    assert extract_sent_texts(fake_models_endpoint.received_requests[0]) == [
        format_query_for_embedding("Is maternity covered?")
    ]


def test_embed_documents_with_no_texts_makes_no_request():
    fake_models_endpoint = FakeModelsEndpoint()
    assert build_embedder(fake_models_endpoint).embed_documents([]) == []
    assert fake_models_endpoint.received_requests == []


def test_rate_limited_request_is_retried_with_backoff():
    recorded_sleeps = []
    fake_models_endpoint = FakeModelsEndpoint(failures_before_success=[FakeApiError(429)])
    build_embedder(fake_models_endpoint, recorded_sleeps).embed_documents(["chunk"])
    assert len(fake_models_endpoint.received_requests) == 2
    assert len(recorded_sleeps) == 1


def test_persistent_rate_limit_raises_embedding_error():
    fake_models_endpoint = FakeModelsEndpoint(failures_before_success=[FakeApiError(429)] * 5)
    with pytest.raises(EmbeddingError, match="after 3 attempts"):
        build_embedder(fake_models_endpoint).embed_documents(["chunk"])


def test_invalid_key_error_is_not_retried():
    fake_models_endpoint = FakeModelsEndpoint(failures_before_success=[FakeApiError(401)])
    with pytest.raises(EmbeddingError):
        build_embedder(fake_models_endpoint).embed_documents(["chunk"])
    assert len(fake_models_endpoint.received_requests) == 1


def test_mismatched_embedding_count_raises():
    fake_models_endpoint = FakeModelsEndpoint(drop_one_embedding=True)
    with pytest.raises(EmbeddingError):
        build_embedder(fake_models_endpoint).embed_documents(["a", "b"])
