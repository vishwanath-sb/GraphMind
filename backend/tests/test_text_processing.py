"""Unit tests for document parsing, text cleaning, and overlapping chunking.

Exercises TXT, DOCX, and PDF extraction, unsupported-extension rejection,
whitespace normalization, chunk overlap, and PDF page number preservation.
Exists to ensure ingestion preprocessing stays accurate.
"""

import io

import docx
import fitz
import pytest

from app.utils.text_processing import (
    chunk_pages,
    chunk_text,
    clean_text,
    extract_pages_from_bytes,
    extract_text_from_bytes,
)


def test_clean_text_normalizes_whitespace() -> None:
    raw = "Hello   world\r\n\r\n\r\n   Second\t\tline  "
    assert clean_text(raw) == "Hello world\n\nSecond line"


def test_extract_text_from_txt() -> None:
    text = extract_text_from_bytes(b"GraphMind knowledge graph.", "notes.txt")
    assert text == "GraphMind knowledge graph."


def test_extract_text_from_docx() -> None:
    doc = docx.Document()
    doc.add_paragraph("First paragraph.")
    doc.add_paragraph("Second paragraph.")
    buf = io.BytesIO()
    doc.save(buf)

    text = extract_text_from_bytes(buf.getvalue(), "sample.docx")
    assert "First paragraph." in text
    assert "Second paragraph." in text


def test_extract_text_from_pdf() -> None:
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "PDF extraction works.")
    pdf_bytes = pdf.tobytes()
    pdf.close()

    text = extract_text_from_bytes(pdf_bytes, "sample.pdf")
    assert "PDF extraction works." in text


def test_extract_text_rejects_unsupported_extension() -> None:
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text_from_bytes(b"data", "image.png")


def test_chunk_text_creates_overlapping_chunks() -> None:
    text = " ".join(f"sentence{i}." for i in range(60))
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=30)

    assert len(chunks) > 1
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    # Verify overlap preserves continuity between consecutive chunks
    assert chunks[0].char_end > chunks[1].char_start


def test_chunk_pages_preserves_pdf_page_numbers() -> None:
    pdf = fitz.open()
    page1 = pdf.new_page()
    page1.insert_text((72, 72), "Page one content.")
    page2 = pdf.new_page()
    page2.insert_text((72, 72), "Page two content.")
    pdf_bytes = pdf.tobytes()
    pdf.close()

    pages = extract_pages_from_bytes(pdf_bytes, "multi.pdf")
    chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=50)

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2
    assert [c.chunk_index for c in chunks] == [0, 1]
