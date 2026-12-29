"""API tests for the `/health` status endpoint.

Confirms the service reports `ok` when Neo4j is reachable and `degraded` when
disconnected. Exists to keep liveness/readiness reporting reliable.
"""

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.main import app


def test_health_check_when_neo4j_connected() -> None:
    with (
        patch("app.main.neo4j_client.connect", new=AsyncMock()),
        patch("app.main.neo4j_client.close", new=AsyncMock()),
        patch(
            "app.main.neo4j_client.verify_connectivity",
            new=AsyncMock(return_value=True),
        ),
    ):
        with TestClient(app) as client:
            response = client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "ok"
            assert data["app"] == "GraphMind"
            assert data["environment"] == "development"
            assert data["neo4j"] == "connected"


def test_health_check_when_neo4j_disconnected() -> None:
    with (
        patch("app.main.neo4j_client.connect", new=AsyncMock()),
        patch("app.main.neo4j_client.close", new=AsyncMock()),
        patch(
            "app.main.neo4j_client.verify_connectivity",
            new=AsyncMock(return_value=False),
        ),
    ):
        with TestClient(app) as client:
            response = client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "degraded"
            assert data["neo4j"] == "disconnected"
