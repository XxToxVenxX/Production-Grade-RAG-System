from config import settings


def test_chunk_size_is_within_roadmap_range():
    assert settings.MINIMUM_CHUNK_SIZE_IN_TOKENS <= settings.CHUNK_SIZE_IN_TOKENS <= settings.MAXIMUM_CHUNK_SIZE_IN_TOKENS


def test_chunk_overlap_is_smaller_than_chunk_size():
    assert 0 <= settings.CHUNK_OVERLAP_IN_TOKENS < settings.CHUNK_SIZE_IN_TOKENS


def test_default_top_k_is_within_allowed_range():
    assert 1 <= settings.DEFAULT_TOP_K <= settings.MAXIMUM_TOP_K
