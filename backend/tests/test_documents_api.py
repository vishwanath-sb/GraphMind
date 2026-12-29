"""API tests for `/api/documents/upload` validation and duplicate handling.

Covers successful TXT upload, 400 rejection of unsupported extensions, and
409 conflict on duplicate SHA-256 hashes. Exists to ensure document ingestion
error handling stays accurate.
"""

from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from app.database.neo4j import get_neo4j_session
from app.main import app


def _override_session():
    yield MagicMock()


def test_upload_txt_document_succeeds(tmp_path) -> None:
    app.dependency_overrides[get_neo4j_session] = _override_session
    try:
        with (
            patch("app.main.neo4j_client.connect", new=AsyncMock()),
            patch("app.main.neo4j_client.close", new=AsyncMock()),
            patch("app.main.init_neo4j_schema", new=AsyncMock()),
            patch(
                "app.api.routes.documents.document_service._repo.get_by_file_hash",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "app.api.routes.documents.document_service._repo.create_document_with_chunks",
                new=AsyncMock(
                    return_value={
                        "id": "doc-123",
                        "filename": "notes.txt",
                        "file_size": 28,
                        "file_hash": "abc123",
                        "status": "chunked",
                        "chunk_count": 1,
                        "error_message": None,
                        "created_at": "2026-12-19T00:00:00Z",
                    }
                ),
            ),
            patch("app.core.config.Settings.upload_dir", str(tmp_path), create=True),
        ):
            with TestClient(app) as client:
                response = client.post(
                    "/api/documents/upload",
                    files={"file": ("notes.txt", b"GraphMind builds graphs.", "text/plain")},
                )
            assert response.status_code == 201
            data = response.json()
            assert data["filename"] == "notes.txt"
            assert data["status"] == "chunked"
            assert data["chunk_count"] == 1
    finally:
        app.dependency_overrides.clear()


def test_upload_unsupported_extension_returns_400() -> None:
    app.dependency_overrides[get_neo4j_session] = _override_session
    try:
        with (
            patch("app.main.neo4j_client.connect", new=AsyncMock()),
            patch("app.main.neo4j_client.close", new=AsyncMock()),
            patch("app.main.init_neo4j_schema", new=AsyncMock()),
        ):
            with TestClient(app) as client:
                response = client.post(
                    "/api/documents/upload",
                    files={"file": ("image.png", b"1234", "image/png")},
                )
            assert response.status_code == 400
            assert "Unsupported file type" in response.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_upload_duplicate_document_returns_409() -> None:
    app.dependency_overrides[get_neo4j_session] = _override_session
    try:
        with (
            patch("app.main.neo4j_client.connect", new=AsyncMock()),
            patch("app.main.neo4j_client.close", new=AsyncMock()),
            patch("app.main.init_neo4j_schema", new=AsyncMock()),
            patch(
                "app.api.routes.documents.document_service._repo.get_by_file_hash",
                new=AsyncMock(
                    return_value={"id": "existing-1", "filename": "notes.txt"}
                ),
            ),
        ):
            with TestClient(app) as client:
                response = client.post(
                    "/api/documents/upload",
                    files={"file": ("notes.txt", b"GraphMind builds graphs.", "text/plain")},
                )
            assert response.status_code == 409
            assert "already exists" in response.json()["detail"]
    finally:
        app.dependency_overrides.clear()
