"""FastAPI app: REST API plus a small web UI."""

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import anthropic
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.llm import LocalModelError, MissingCredentialsError
from app.loaders import DocumentLoadError
from app.rag import RAGPipeline, build_pipeline

logger = logging.getLogger("rag_doc_qa")
STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


def create_app(pipeline: RAGPipeline | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    rag = pipeline or build_pipeline(settings)
    app = FastAPI(
        title="RAG Document Q&A",
        description="Upload documents and ask questions. Answers cite their sources.",
        version="0.1.0",
    )
    app.state.pipeline = rag

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "model": rag.generator.model_name,
            "documents": len(rag.store.list_documents()),
            "chunks": rag.store.count(),
        }

    @app.get("/api/documents")
    def list_documents() -> list[dict]:
        return [asdict(d) for d in rag.store.list_documents()]

    @app.post("/api/documents")
    async def upload_documents(files: Annotated[list[UploadFile], File()]) -> list[dict]:
        limit = settings.max_upload_mb * 1024 * 1024
        results = []
        for f in files:
            name = Path(f.filename or "upload").name
            data = await f.read()
            if len(data) > limit:
                raise HTTPException(413, f"'{name}' is larger than {settings.max_upload_mb} MB")
            try:
                chunks = rag.ingest(name, data)
            except DocumentLoadError as exc:
                raise HTTPException(422, str(exc)) from exc
            results.append({"source": name, "chunks": chunks})
        return results

    @app.post("/api/documents/sample")
    def load_sample_documents() -> list[dict]:
        loaded = rag.ingest_directory(settings.sample_docs_dir)
        return [{"source": s, "chunks": c} for s, c in loaded.items()]

    @app.delete("/api/documents/{source}")
    def delete_document(source: str) -> dict:
        removed = rag.store.delete_document(source)
        if removed == 0:
            raise HTTPException(404, f"No document named '{source}'")
        return {"source": source, "chunks_removed": removed}

    @app.post("/api/ask")
    def ask(req: AskRequest) -> dict:
        try:
            result = rag.ask(req.question.strip(), req.top_k)
        except anthropic.AuthenticationError as exc:
            raise HTTPException(
                502, "Claude rejected the API key. Check ANTHROPIC_API_KEY in your .env."
            ) from exc
        except anthropic.RateLimitError as exc:
            raise HTTPException(429, "Rate limited by the Claude API. Try again shortly.") from exc
        except anthropic.APIConnectionError as exc:
            raise HTTPException(503, "Could not reach the Claude API.") from exc
        except anthropic.APIStatusError as exc:
            logger.exception("Claude API error")
            raise HTTPException(502, f"Claude API error ({exc.status_code}).") from exc
        except (MissingCredentialsError, LocalModelError) as exc:
            raise HTTPException(503, str(exc)) from exc
        except anthropic.AnthropicError as exc:
            logger.exception("Claude client error")
            raise HTTPException(502, f"Claude client error: {exc}") from exc
        return asdict(result)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app
