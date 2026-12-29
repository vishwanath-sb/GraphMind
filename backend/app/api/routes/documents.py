"""FastAPI router for `/api/documents` upload, management, and extraction endpoints.

Handles multipart file uploads, listing, retrieval, deletion, and triggering
knowledge-graph extraction while mapping domain exceptions to HTTP status
codes. Exists to expose the document ingestion pipeline over REST.
"""

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from neo4j import AsyncSession

from app.database.neo4j import get_neo4j_session
from app.schemas.document import (
    DocumentExtractionResponse,
    DocumentListResponse,
    DocumentResponse,
)
from app.services.document_service import (
    DocumentService,
    DocumentValidationError,
    DuplicateDocumentError,
)
from app.services.graph_service import DocumentNotFoundError, GraphService

router = APIRouter(prefix="/api/documents", tags=["Documents"])
document_service = DocumentService()
graph_service = GraphService()


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_neo4j_session),
) -> DocumentResponse:
    try:
        return await document_service.upload_document(session, file)
    except DocumentValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    session: AsyncSession = Depends(get_neo4j_session),
) -> DocumentListResponse:
    return await document_service.list_documents(session)


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    session: AsyncSession = Depends(get_neo4j_session),
) -> DocumentResponse:
    doc = await document_service.get_document(session, document_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    return doc


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: str,
    session: AsyncSession = Depends(get_neo4j_session),
) -> None:
    deleted = await document_service.delete_document(session, document_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )


@router.post("/{document_id}/extract", response_model=DocumentExtractionResponse)
async def extract_document_graph(
    document_id: str,
    session: AsyncSession = Depends(get_neo4j_session),
) -> DocumentExtractionResponse:
    try:
        return await graph_service.process_document_to_graph(session, document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Extraction failed: {exc}",
        ) from exc
