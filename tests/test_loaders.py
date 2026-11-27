import pytest

from app.loaders import DocumentLoadError, load_document


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid PDF with one line of text per page."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    font_id = 3 + 2 * len(pages)
    for i, text in enumerate(pages):
        content_id = 4 + 2 * i
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>"
        )
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = b"%PDF-1.4\n"
    offsets = []
    for n, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out


def test_loads_text_file():
    pages = load_document("notes.txt", b"Some notes.")
    assert len(pages) == 1
    assert pages[0].text == "Some notes."
    assert pages[0].page is None


def test_loads_markdown_with_non_utf8_fallback():
    pages = load_document("README.MD", "Caf\xe9".encode("latin-1"))
    assert pages[0].text == "Café"


def test_loads_pdf_pages_with_numbers():
    pages = load_document("report.pdf", make_pdf(["First page text", "Second page text"]))
    assert [p.page for p in pages] == [1, 2]
    assert "Second page" in pages[1].text


def test_rejects_unsupported_type():
    with pytest.raises(DocumentLoadError, match="Unsupported"):
        load_document("image.png", b"\x89PNG")


def test_rejects_empty_document():
    with pytest.raises(DocumentLoadError, match="No text"):
        load_document("empty.txt", b"   ")


def test_rejects_corrupt_pdf():
    with pytest.raises(DocumentLoadError):
        load_document("broken.pdf", b"this is not a pdf")
