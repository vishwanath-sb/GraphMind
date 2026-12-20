import io
import re
from dataclasses import dataclass
from pathlib import Path

import docx
import fitz  # PyMuPDF

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


@dataclass(frozen=True)
class TextChunk:
    """A single overlapping chunk of cleaned document text."""

    chunk_index: int
    text: str
    char_start: int
    char_end: int


def extract_text_from_bytes(content: bytes, filename: str) -> str:
    """Extract raw text from PDF, DOCX, or TXT file bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        with fitz.open(stream=content, filetype="pdf") as doc:
            pages = [page.get_text("text") for page in doc]
        return "\n\n".join(pages)

    if ext == ".docx":
        document = docx.Document(io.BytesIO(content))
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)

    # .txt
    return content.decode("utf-8", errors="replace")


def clean_text(text: str) -> str:
    """Normalize line endings, collapse excess whitespace, and strip noise."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse horizontal whitespace (spaces/tabs) on each line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    cleaned = "\n".join(lines)
    # Collapse 3+ consecutive newlines into a single paragraph break
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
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
    chunk_index = 0

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            # Prefer breaking at a paragraph, newline, or sentence boundary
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
                )
            )
            chunk_index += 1

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks
