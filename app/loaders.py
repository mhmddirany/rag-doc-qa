"""Turn uploaded files into plain text, page by page."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


class DocumentLoadError(ValueError):
    """The file could not be read (unsupported type, corrupt, or empty)."""


@dataclass
class Page:
    text: str
    page: int | None = None  # 1-based page number for PDFs, None for text files


def load_document(filename: str, data: bytes) -> list[Page]:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentLoadError(f"Unsupported file type '{ext or filename}'. Allowed: {allowed}")

    if ext == ".pdf":
        pages = _load_pdf(data)
    else:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
        pages = [Page(text=text)]

    pages = [p for p in pages if p.text.strip()]
    if not pages:
        raise DocumentLoadError(
            f"No text found in '{filename}'. Scanned PDFs need OCR, which this app doesn't do."
        )
    return pages


def _load_pdf(data: bytes) -> list[Page]:
    try:
        reader = PdfReader(BytesIO(data))
        return [
            Page(text=page.extract_text() or "", page=i + 1) for i, page in enumerate(reader.pages)
        ]
    except PdfReadError as exc:
        raise DocumentLoadError(f"Could not read PDF: {exc}") from exc
