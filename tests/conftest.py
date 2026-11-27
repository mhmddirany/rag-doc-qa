from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.embeddings import HashingEmbeddingFunction
from app.llm import GeneratedAnswer
from app.main import create_app
from app.rag import RAGPipeline
from app.store import RetrievedChunk, VectorStore

ROOT = Path(__file__).resolve().parent.parent


class FakeGenerator:
    """Stands in for Claude: records what it was given and cites passage 1."""

    model_name = "fake-model"

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[RetrievedChunk]]] = []

    def generate(self, question: str, passages: list[RetrievedChunk]) -> GeneratedAnswer:
        self.calls.append((question, passages))
        if not passages:
            return GeneratedAnswer(text="Nothing found.", model=self.model_name)
        return GeneratedAnswer(
            text="Answer based on the documents [1].",
            model=self.model_name,
            input_tokens=10,
            output_tokens=5,
        )


@pytest.fixture
def store(tmp_path) -> VectorStore:
    return VectorStore(str(tmp_path / "chroma"), "test", HashingEmbeddingFunction())


@pytest.fixture
def generator() -> FakeGenerator:
    return FakeGenerator()


@pytest.fixture
def pipeline(store, generator) -> RAGPipeline:
    return RAGPipeline(store, generator, top_k=3, chunk_size=400, chunk_overlap=50)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        chroma_dir=str(tmp_path / "chroma"),
        embeddings="hashing",
        generator="extractive",
        sample_docs_dir=str(ROOT / "data" / "sample_docs"),
        max_upload_mb=1,
    )


@pytest.fixture
def client(pipeline, settings) -> TestClient:
    return TestClient(create_app(pipeline=pipeline, settings=settings))
