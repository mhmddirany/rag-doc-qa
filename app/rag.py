"""The RAG pipeline: retrieve passages, generate an answer, attach the sources."""

import time
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings
from app.embeddings import get_embedding_function
from app.llm import (
    AnswerGenerator,
    ClaudeGenerator,
    ExtractiveGenerator,
    LocalGenerator,
    parse_citations,
)
from app.loaders import load_document
from app.store import RetrievedChunk, VectorStore


@dataclass
class Source:
    id: int
    source: str
    page: int | None
    score: float
    text: str
    cited: bool


@dataclass
class AskResult:
    answer: str
    sources: list[Source]
    model: str
    latency_ms: int
    input_tokens: int = 0
    output_tokens: int = 0
    refused: bool = False
    cited_ids: list[int] = field(default_factory=list)


class RAGPipeline:
    def __init__(
        self,
        store: VectorStore,
        generator: AnswerGenerator,
        top_k: int = 5,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
    ) -> None:
        self.store = store
        self.generator = generator
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def ingest(self, filename: str, data: bytes) -> int:
        pages = load_document(filename, data)
        return self.store.add_document(filename, pages, self.chunk_size, self.chunk_overlap)

    def ingest_directory(self, directory: str | Path) -> dict[str, int]:
        results = {}
        for path in sorted(Path(directory).iterdir()):
            if path.suffix.lower() in {".txt", ".md", ".pdf"}:
                results[path.name] = self.ingest(path.name, path.read_bytes())
        return results

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        return self.store.search(question, top_k or self.top_k)

    def ask(self, question: str, top_k: int | None = None) -> AskResult:
        start = time.perf_counter()
        passages = self.retrieve(question, top_k)
        generated = self.generator.generate(question, passages)
        cited = parse_citations(generated.text, len(passages))
        sources = [
            Source(
                id=i,
                source=p.source,
                page=p.page,
                score=p.score,
                text=p.text,
                cited=i in cited,
            )
            for i, p in enumerate(passages, start=1)
        ]
        return AskResult(
            answer=generated.text,
            sources=sources,
            model=generated.model,
            latency_ms=int((time.perf_counter() - start) * 1000),
            input_tokens=generated.input_tokens,
            output_tokens=generated.output_tokens,
            refused=generated.refused,
            cited_ids=cited,
        )


def build_pipeline(settings: Settings) -> RAGPipeline:
    store = VectorStore(
        path=settings.chroma_dir,
        collection_name=settings.collection,
        embedding_function=get_embedding_function(settings.embeddings),
    )
    generator: AnswerGenerator
    if settings.generator == "extractive":
        generator = ExtractiveGenerator()
    elif settings.generator == "local":
        generator = LocalGenerator(
            base_url=settings.local_base_url,
            model=settings.local_model,
            timeout=settings.local_timeout,
        )
    else:
        generator = ClaudeGenerator(
            model=settings.claude_model,
            effort=settings.effort,
            max_tokens=settings.max_tokens,
            api_key=settings.anthropic_api_key,
        )
    return RAGPipeline(
        store,
        generator,
        top_k=settings.top_k,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
