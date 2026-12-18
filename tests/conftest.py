import hashlib
import re

import pytest
from langchain_core.embeddings import Embeddings

WORD = re.compile(r"[a-z]+")


class HashingEmbeddings(Embeddings):
    """Deterministic bag-of-words embedding: texts sharing words get similar vectors."""

    def __init__(self, size: int = 64) -> None:
        self.size = size

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.size
        for word in WORD.findall(text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.size] += 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture
def embeddings() -> HashingEmbeddings:
    return HashingEmbeddings()
