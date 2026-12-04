import hashlib
import math


class WhitespaceTokenizer:
    def __init__(self):
        self._token_id_by_word: dict[str, int] = {}
        self._word_by_token_id: dict[int, str] = {}

    def encode(self, text: str) -> list[int]:
        token_ids = []
        for word in text.split():
            if word not in self._token_id_by_word:
                new_token_id = len(self._token_id_by_word)
                self._token_id_by_word[word] = new_token_id
                self._word_by_token_id[new_token_id] = word
            token_ids.append(self._token_id_by_word[word])
        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(self._word_by_token_id[token_id] for token_id in token_ids)


class BagOfWordsEmbedder:
    def __init__(self, vector_dimension: int = 64):
        self.vector_dimension = vector_dimension

    def embed_documents(self, document_texts: list[str]) -> list[list[float]]:
        return [self._embed_single_text(text) for text in document_texts]

    def embed_query(self, query_text: str) -> list[float]:
        return self._embed_single_text(query_text)

    def _embed_single_text(self, text: str) -> list[float]:
        vector = [0.0] * self.vector_dimension
        for word in text.lower().split():
            bucket_index = int(hashlib.md5(word.strip(".,?").encode()).hexdigest(), 16) % self.vector_dimension
            vector[bucket_index] += 1.0
        vector_length = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / vector_length for value in vector]
