"""Document text extraction, normalization, and overlapping chunking utilities.

Extracts text (with page numbers for PDFs) from PDF, DOCX, and TXT bytes,
cleans whitespace noise, and splits content into overlapping chunks along
natural boundaries. Exists to keep parsing and chunking logic pure, reusable,
and isolated from storage and API code.
"""

import io
import re
from dataclasses import dataclass
from pathlib import Path

import docx
import fitz  # PyMuPDF

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


@dataclass(frozen=True)
class ExtractedPage:
    """Extracted text for a single page (or whole document when unpaginated)."""

    page_number: int | None
    text: str


@dataclass(frozen=True)
class TextChunk:
    """A single overlapping chunk of cleaned document text."""

    chunk_index: int
    text: str
    char_start: int
    char_end: int
    page_number: int | None = None


def extract_pages_from_bytes(content: bytes, filename: str) -> list[ExtractedPage]:
    """Extract text grouped by page (for PDF) or as a single section (DOCX/TXT)."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        pages: list[ExtractedPage] = []
        with fitz.open(stream=content, filetype="pdf") as doc:
            for idx, page in enumerate(doc, start=1):
                page_text = page.get_text("text")
                if page_text.strip():
                    pages.append(ExtractedPage(page_number=idx, text=page_text))
        return pages

    if ext == ".docx":
        document = docx.Document(io.BytesIO(content))
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        joined = "\n\n".join(paragraphs)
        return [ExtractedPage(page_number=None, text=joined)] if joined.strip() else []

    decoded = content.decode("utf-8", errors="replace")
    return [ExtractedPage(page_number=None, text=decoded)] if decoded.strip() else []


def extract_text_from_bytes(content: bytes, filename: str) -> str:
    """Extract raw text from PDF, DOCX, or TXT file bytes."""
    pages = extract_pages_from_bytes(content, filename)
    return "\n\n".join(page.text for page in pages)


def clean_text(text: str) -> str:
    """Normalize line endings, collapse excess whitespace, and strip noise."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    *,
    page_number: int | None = None,
    start_index: int = 0,
) -> list[TextChunk]:
    """Split cleaned text into overlapping chunks, preferring natural boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    chunks: list[TextChunk] = []
    start = 0
    text_len = len(cleaned)
    chunk_index = start_index

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            window = cleaned[start:end]
            for sep in ("\n\n", "\n", ". ", " "):
                split_pos = window.rfind(sep)
                if split_pos > chunk_size // 2:
                    end = start + split_pos + len(sep)
                    break

        chunk_str = cleaned[start:end].strip()
        if chunk_str:
            chunks.append(
                TextChunk(
                    chunk_index=chunk_index,
                    text=chunk_str,
                    char_start=start,
                    char_end=end,
                    page_number=page_number,
                )
            )
            chunk_index += 1

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def chunk_pages(
    pages: list[ExtractedPage],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Chunk extracted pages while preserving each chunk's page_number."""
    all_chunks: list[TextChunk] = []
    next_index = 0
    for page in pages:
        page_chunks = chunk_text(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            page_number=page.page_number,
            start_index=next_index,
        )
        all_chunks.extend(page_chunks)
        next_index += len(page_chunks)
    return all_chunks
