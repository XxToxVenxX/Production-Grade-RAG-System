from typing import Protocol

from config.settings import TOKENIZER_ENCODING_NAME


class TokenizerLoadError(Exception):
    pass


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: list[int]) -> str: ...


class TiktokenTokenizer:
    def __init__(self, encoding_name: str = TOKENIZER_ENCODING_NAME):
        try:
            import tiktoken

            self._encoding = tiktoken.get_encoding(encoding_name)
        except Exception as loading_error:
            raise TokenizerLoadError(
                f"Could not load tiktoken encoding '{encoding_name}': {loading_error}"
            ) from loading_error

    def encode(self, text: str) -> list[int]:
        return self._encoding.encode(text, disallowed_special=())

    def decode(self, token_ids: list[int]) -> str:
        return self._encoding.decode(token_ids)


def count_tokens(tokenizer: Tokenizer, text: str) -> int:
    return len(tokenizer.encode(text))
