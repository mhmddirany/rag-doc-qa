import pytest

from app.chunking import chunk_text


def test_empty_text_gives_no_chunks():
    assert chunk_text("   \n\n ") == []


def test_short_text_is_one_chunk():
    assert chunk_text("Hello world.", chunk_size=100, overlap=10) == ["Hello world."]


def test_chunks_respect_size_limit():
    text = " ".join(f"Sentence number {i} has a few words." for i in range(300))
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)


def test_consecutive_chunks_overlap():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        first_word = nxt.split()[0]
        assert first_word in prev, "next chunk should start with words from the previous one"


def test_no_text_is_lost():
    words = [f"w{i}" for i in range(400)]
    chunks = chunk_text(" ".join(words), chunk_size=150, overlap=30)
    seen = set(" ".join(chunks).split())
    assert seen == set(words)


def test_prefers_paragraph_boundaries():
    para_a = "Alpha " * 30
    para_b = "Beta " * 30
    chunks = chunk_text(f"{para_a.strip()}\n\n{para_b.strip()}", chunk_size=200, overlap=0)
    assert chunks[0].startswith("Alpha") and "Beta" not in chunks[0]
    assert chunks[-1].startswith("Beta")


def test_very_long_token_is_hard_cut():
    chunks = chunk_text("x" * 1000, chunk_size=300, overlap=0)
    assert [len(c) for c in chunks] == [300, 300, 300, 100]


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_arguments(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=size, overlap=overlap)
