"""API tests for the `/api/dashboard` summary endpoint.

Mocks Neo4j session results to verify aggregate document, entity, and
relationship counts are serialized properly. Exists to guard the Dashboard
API contract without needing a live database.
"""

from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from app.database.neo4j import get_neo4j_session
from app.main import app


class _EmptyAsyncIter:
    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


def test_dashboard_summary_returns_metrics() -> None:
    counts_res = MagicMock()
    counts_res.single = AsyncMock(
        return_value={
            "total_documents": 3,
            "total_entities": 12,
            "total_relationships": 9,
        }
    )

    mock_session = MagicMock()
    mock_session.run = AsyncMock(
        side_effect=[
            counts_res,
            _EmptyAsyncIter(),
            _EmptyAsyncIter(),
            _EmptyAsyncIter(),
        ]
    )

    def _override():
        yield mock_session

    app.dependency_overrides[get_neo4j_session] = _override
    try:
        with (
            patch("app.main.neo4j_client.connect", new=AsyncMock()),
            patch("app.main.neo4j_client.close", new=AsyncMock()),
            patch("app.main.init_neo4j_schema", new=AsyncMock()),
        ):
            with TestClient(app) as client:
                response = client.get("/api/dashboard")
            assert response.status_code == 200
            data = response.json()
            assert data["total_documents"] == 3
            assert data["total_entities"] == 12
            assert data["total_relationships"] == 9
    finally:
        app.dependency_overrides.clear()
