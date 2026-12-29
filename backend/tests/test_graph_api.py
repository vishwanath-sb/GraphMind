"""API tests for `/api/graph` listing and entity detail endpoints.

Validates successful graph payload serialization and 404 handling for missing
entities using mocked repository calls. Exists to catch routing and schema
regressions in graph endpoints.
"""

from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from app.database.neo4j import get_neo4j_session
from app.main import app


def _override_session():
    yield MagicMock()


def test_get_graph_returns_nodes_and_edges() -> None:
    app.dependency_overrides[get_neo4j_session] = _override_session
    try:
        with (
            patch("app.main.neo4j_client.connect", new=AsyncMock()),
            patch("app.main.neo4j_client.close", new=AsyncMock()),
            patch("app.main.init_neo4j_schema", new=AsyncMock()),
            patch(
                "app.api.routes.graph.graph_repo.get_filtered_graph",
                new=AsyncMock(
                    return_value={
                        "nodes": [
                            {
                                "id": "e1",
                                "name": "GraphMind",
                                "normalized_name": "graphmind",
                                "entity_type": "Product",
                                "description": "AI platform",
                            }
                        ],
                        "edges": [],
                        "entity_types": ["Product"],
                        "relationship_types": [],
                    }
                ),
            ),
        ):
            with TestClient(app) as client:
                response = client.get("/api/graph")
            assert response.status_code == 200
            data = response.json()
            assert len(data["nodes"]) == 1
            assert data["entity_types"] == ["Product"]
    finally:
        app.dependency_overrides.clear()


def test_get_entity_detail_returns_404_when_missing() -> None:
    app.dependency_overrides[get_neo4j_session] = _override_session
    try:
        with (
            patch("app.main.neo4j_client.connect", new=AsyncMock()),
            patch("app.main.neo4j_client.close", new=AsyncMock()),
            patch("app.main.init_neo4j_schema", new=AsyncMock()),
            patch(
                "app.api.routes.graph.graph_repo.get_entity_details",
                new=AsyncMock(return_value=None),
            ),
        ):
            with TestClient(app) as client:
                response = client.get("/api/graph/entities/missing-id")
            assert response.status_code == 404
    finally:
        app.dependency_overrides.clear()
