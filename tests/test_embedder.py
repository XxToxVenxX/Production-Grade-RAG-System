import pytest

from src.ingest.embedder import EmbeddingError, embed_documents_in_batches, split_into_batches
from tests.fake_components import BagOfWordsEmbedder


class RecordingEmbedder:
    def __init__(self):
        self.received_batch_sizes = []

    def embed_documents(self, texts):
        self.received_batch_sizes.append(len(texts))
        return [[float(len(text))] for text in texts]


class BrokenEmbedder:
    def embed_documents(self, texts):
        return [[0.0]]


def test_split_into_batches_keeps_order_and_remainder():
    assert split_into_batches([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]


def test_split_into_batches_rejects_non_positive_size():
    with pytest.raises(ValueError):
        split_into_batches([1], 0)


def test_embed_documents_in_batches_calls_embedder_per_batch():
    recording_embedder = RecordingEmbedder()
    vectors = embed_documents_in_batches(recording_embedder, ["a", "bb", "ccc"], batch_size=2)
    assert recording_embedder.received_batch_sizes == [2, 1]
    assert vectors == [[1.0], [2.0], [3.0]]


def test_embed_documents_in_batches_raises_when_vector_count_mismatches():
    with pytest.raises(EmbeddingError):
        embed_documents_in_batches(BrokenEmbedder(), ["a", "b"], batch_size=2)


def test_bag_of_words_embedder_is_deterministic():
    fake_embedder = BagOfWordsEmbedder()
    assert fake_embedder.embed_query("waiting period") == fake_embedder.embed_query("waiting period")
