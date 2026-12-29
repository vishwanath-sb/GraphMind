"""Pydantic schemas and status enum for document ingestion endpoints.

Defines `DocumentStatus`, document metadata responses, list wrappers, and
extraction result summaries. Exists to standardize document lifecycle states
and validate `/api/documents` API responses.
"""

from enum import Enum

from pydantic import BaseModel


class DocumentStatus(str, Enum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    CHUNKED = "chunked"
    COMPLETED = "completed"
    FAILED = "failed"


class DocumentResponse(BaseModel):
    id: str
    filename: str
    file_size: int
    file_hash: str
    status: DocumentStatus
    chunk_count: int
    error_message: str | None = None
    created_at: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int


class DocumentExtractionResponse(BaseModel):
    document_id: str
    status: DocumentStatus
    chunks_processed: int
    entities_extracted: int
    relationships_extracted: int
