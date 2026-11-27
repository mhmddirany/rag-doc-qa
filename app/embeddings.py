"""Embedding functions for Chroma.

``default`` is Chroma's built-in all-MiniLM-L6-v2 (ONNX, runs locally on CPU, ~80 MB
download on first use). ``hashing`` is a tiny bag-of-words embedding that needs no
download. It is much weaker semantically and exists for tests, CI and offline demos.
"""

import hashlib
import math
import re
from typing import Any

from chromadb.api.types import (
    DefaultEmbeddingFunction,
    Documents,
    EmbeddingFunction,
    Embeddings,
)
from chromadb.utils.embedding_functions import register_embedding_function

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "many", "of", "on", "or", "the", "to", "what", "when",
    "which", "who", "why", "with", "you", "your",
}  # fmt: skip


@register_embedding_function
class HashingEmbeddingFunction(EmbeddingFunction[Documents]):
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed(text) for text in input]

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in _TOKEN.findall(text.lower()):
            if token in _STOPWORDS:
                continue
            h = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    @staticmethod
    def name() -> str:
        return "rag_doc_qa_hashing"

    def get_config(self) -> dict[str, Any]:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "HashingEmbeddingFunction":
        return HashingEmbeddingFunction(dim=config.get("dim", 512))


def get_embedding_function(kind: str) -> EmbeddingFunction:
    if kind == "hashing":
        return HashingEmbeddingFunction()
    return DefaultEmbeddingFunction()
