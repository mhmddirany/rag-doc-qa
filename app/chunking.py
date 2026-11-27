"""Split text into overlapping chunks that try to respect paragraph and sentence boundaries.

This is a small, dependency-free version of the "recursive character splitter" idea:
split on the coarsest separator that works (paragraphs, then lines, then sentences,
then words), then pack the pieces into chunks of at most ``chunk_size`` characters.
Each chunk starts with the tail of the previous one (``overlap`` characters) so a
fact that straddles a boundary is still retrievable from one chunk.
"""

import re

SEPARATORS = ["\n\n", "\n", ". ", " "]


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Break text into pieces no longer than chunk_size, keeping separators attached."""
    if len(text) <= chunk_size:
        return [text]
    for i, sep in enumerate(separators):
        if sep not in text:
            continue
        parts = text.split(sep)
        pieces: list[str] = []
        for j, part in enumerate(parts):
            if j < len(parts) - 1:
                part += sep
            if not part:
                continue
            if len(part) > chunk_size:
                pieces.extend(_split(part, chunk_size, separators[i + 1 :]))
            else:
                pieces.append(part)
        return pieces
    # No separator left (e.g. one very long token): hard-cut.
    return [text[k : k + chunk_size] for k in range(0, len(text), chunk_size)]


def _tail(text: str, overlap: int) -> str:
    """Last ``overlap`` characters of text, starting at a word boundary."""
    if overlap <= 0:
        return ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if space != -1 and len(text) > overlap else tail


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = _normalize(text)
    if not text:
        return []

    chunks: list[str] = []
    current = ""
    for piece in _split(text, chunk_size, SEPARATORS):
        if current and len(current) + len(piece) > chunk_size:
            chunks.append(current.strip())
            current = _tail(current, overlap)
            if len(current) + len(piece) > chunk_size:
                current = ""
        current += piece
    if current.strip():
        chunks.append(current.strip())
    return chunks
