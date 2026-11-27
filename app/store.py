"""Vector store: chunk documents, embed them, and search them with Chroma."""

import hashlib
from dataclasses import dataclass

import chromadb
from chromadb.api.types import EmbeddingFunction

from app.chunking import chunk_text
from app.loaders import Page

_BATCH = 500


@dataclass
class RetrievedChunk:
    text: str
    source: str
    page: int | None
    chunk_index: int
    score: float  # cosine similarity, higher is more similar


@dataclass
class DocumentInfo:
    source: str
    chunks: int


class VectorStore:
    def __init__(
        self,
        path: str,
        collection_name: str,
        embedding_function: EmbeddingFunction,
    ) -> None:
        self._client = chromadb.PersistentClient(path=path)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_function,
            configuration={"hnsw": {"space": "cosine"}},
        )

    def add_document(self, source: str, pages: list[Page], chunk_size: int, overlap: int) -> int:
        """Index a document. Re-adding a source with the same name replaces it."""
        self.delete_document(source)

        ids, texts, metadatas = [], [], []
        index = 0
        for page in pages:
            for chunk in chunk_text(page.text, chunk_size, overlap):
                digest = hashlib.sha1(f"{source}:{index}:{chunk}".encode()).hexdigest()[:16]
                ids.append(digest)
                texts.append(chunk)
                meta: dict[str, str | int] = {"source": source, "chunk_index": index}
                if page.page is not None:
                    meta["page"] = page.page
                metadatas.append(meta)
                index += 1

        for start in range(0, len(ids), _BATCH):
            end = start + _BATCH
            self._collection.add(
                ids=ids[start:end], documents=texts[start:end], metadatas=metadatas[start:end]
            )
        return len(ids)

    def delete_document(self, source: str) -> int:
        existing = self._collection.get(where={"source": source}, include=[])
        if existing["ids"]:
            self._collection.delete(ids=existing["ids"])
        return len(existing["ids"])

    def list_documents(self) -> list[DocumentInfo]:
        records = self._collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for meta in records["metadatas"] or []:
            src = str(meta["source"])
            counts[src] = counts.get(src, 0) + 1
        return [DocumentInfo(source=s, chunks=c) for s, c in sorted(counts.items())]

    def count(self) -> int:
        return self._collection.count()

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        total = self.count()
        if total == 0 or not query.strip():
            return []
        result = self._collection.query(
            query_texts=[query],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )
        chunks = []
        for text, meta, dist in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True
        ):
            page = meta.get("page")
            chunks.append(
                RetrievedChunk(
                    text=text,
                    source=str(meta["source"]),
                    page=int(page) if page is not None else None,
                    chunk_index=int(meta["chunk_index"]),
                    score=round(1.0 - float(dist), 4),
                )
            )
        return chunks
