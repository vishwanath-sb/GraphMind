"""Service orchestrating document validation, parsing, chunking, and storage.

Validates file type/size, deduplicates uploads via SHA-256 hash, persists raw
files on disk, extracts/chunks text, and stores metadata and chunks in Neo4j
with rollback on failure. Exists to keep ingestion rules out of API routes.
"""

import hashlib
import logging
import uuid
from pathlib import Path

from fastapi import UploadFile
from neo4j import AsyncSession

from app.core.config import get_settings
from app.repositories.document_repository import DocumentRepository
from app.schemas.document import DocumentListResponse, DocumentResponse, DocumentStatus
from app.utils.text_processing import (
    SUPPORTED_EXTENSIONS,
    chunk_pages,
    extract_pages_from_bytes,
)

logger = logging.getLogger(__name__)


class DuplicateDocumentError(Exception):
    """Raised when an uploaded file matches an existing SHA-256 hash."""


class DocumentValidationError(Exception):
    """Raised when an uploaded file fails validation or yields no text."""


class DocumentService:
    """Orchestrates document validation, text extraction, chunking, and storage."""

    def __init__(self, repository: DocumentRepository | None = None) -> None:
        self._repo = repository or DocumentRepository()

    async def upload_document(
        self, session: AsyncSession, file: UploadFile
    ) -> DocumentResponse:
        settings = get_settings()
        filename = Path(file.filename or "").name
        if not filename:
            raise DocumentValidationError("Filename is required.")

        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise DocumentValidationError(
                f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )

        content = await file.read()
        file_size = len(content)
        if file_size == 0:
            raise DocumentValidationError("Uploaded file is empty.")

        max_bytes = settings.max_upload_size_mb * 1024 * 1024
        if file_size > max_bytes:
            raise DocumentValidationError(
                f"File exceeds maximum size of {settings.max_upload_size_mb} MB."
            )

        file_hash = hashlib.sha256(content).hexdigest()
        existing = await self._repo.get_by_file_hash(session, file_hash)
        if existing is not None:
            raise DuplicateDocumentError(
                f"Document already exists as '{existing['filename']}' (id: {existing['id']})."
            )

        pages = extract_pages_from_bytes(content, filename)
        chunks = chunk_pages(
            pages,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        if not chunks:
            raise DocumentValidationError(
                "No extractable text found in the uploaded document."
            )

        document_id = str(uuid.uuid4())
        upload_dir = Path(settings.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        stored_path = upload_dir / f"{document_id}_{filename}"
        stored_path.write_bytes(content)

        chunk_payloads = [
            {
                "id": f"{document_id}_chunk_{c.chunk_index}",
                "chunk_index": c.chunk_index,
                "text": c.text,
                "char_start": c.char_start,
                "char_end": c.char_end,
                "page_number": c.page_number,
            }
            for c in chunks
        ]

        try:
            doc_record = await self._repo.create_document_with_chunks(
                session,
                document_id=document_id,
                filename=filename,
                file_size=file_size,
                file_hash=file_hash,
                status=DocumentStatus.CHUNKED.value,
                chunks=chunk_payloads,
            )
        except Exception:
            stored_path.unlink(missing_ok=True)
            raise

        logger.info(
            "Stored document %s (%s) with %d chunks",
            document_id,
            filename,
            len(chunk_payloads),
        )
        return DocumentResponse(**doc_record)

    async def list_documents(self, session: AsyncSession) -> DocumentListResponse:
        records = await self._repo.list_documents(session)
        docs = [DocumentResponse(**r) for r in records]
        return DocumentListResponse(documents=docs, total=len(docs))

    async def get_document(
        self, session: AsyncSession, document_id: str
    ) -> DocumentResponse | None:
        record = await self._repo.get_document(session, document_id)
        return DocumentResponse(**record) if record else None

    async def delete_document(
        self, session: AsyncSession, document_id: str
    ) -> bool:
        deleted = await self._repo.delete_document(session, document_id)
        if deleted:
            upload_dir = Path(get_settings().upload_dir)
            for file_path in upload_dir.glob(f"{document_id}_*"):
                file_path.unlink(missing_ok=True)
        return deleted
