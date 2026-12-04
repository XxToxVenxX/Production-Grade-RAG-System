import pytest

from src.ingest.tokenizer import TiktokenTokenizer, TokenizerLoadError, count_tokens
from tests.fake_components import WhitespaceTokenizer


def test_count_tokens_uses_given_tokenizer():
    assert count_tokens(WhitespaceTokenizer(), "is cataract covered") == 3


def test_tiktoken_tokenizer_round_trips_text():
    try:
        tiktoken_tokenizer = TiktokenTokenizer()
    except TokenizerLoadError as loading_error:
        pytest.skip(f"tiktoken encoding unavailable offline: {loading_error}")
    original_text = "Pre-existing diseases are covered after 36 months."
    assert tiktoken_tokenizer.decode(tiktoken_tokenizer.encode(original_text)) == original_text


def test_tiktoken_tokenizer_raises_load_error_for_unknown_encoding():
    with pytest.raises(TokenizerLoadError):
        TiktokenTokenizer("encoding_that_does_not_exist")
