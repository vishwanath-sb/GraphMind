"""Unit tests for `GraphRepository` entity persistence and Cypher safety.

Ensures relationship types are normalized and validated against injection
patterns, and verifies `upsert_entity` returns the persisted record. Exists
to protect graph write operations and query safety.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.repositories.graph_repository import (
    GraphRepository,
    validate_relationship_type,
)


def test_validate_relationship_type_normalizes_valid_names() -> None:
    assert validate_relationship_type("works_at") == "WORKS_AT"
    assert validate_relationship_type("developed-by") == "DEVELOPED_BY"
    assert validate_relationship_type("USES") == "USES"


@pytest.mark.parametrize(
    "bad_type",
    [
        "",
        "WORKS_AT]->(x) DETACH DELETE x //",
        "123_INVALID",
        "HAS SPACE!",
    ],
)
def test_validate_relationship_type_rejects_unsafe_input(bad_type: str) -> None:
    with pytest.raises(ValueError):
        validate_relationship_type(bad_type)


@pytest.mark.anyio
async def test_upsert_entity_returns_record() -> None:
    repo = GraphRepository()
    expected = {
        "id": "ent-1",
        "name": "FastAPI",
        "normalized_name": "fastapi",
        "entity_type": "Technology",
        "description": "Python web framework",
    }

    mock_result = MagicMock()
    mock_result.single = AsyncMock(return_value={"entity": expected})
    mock_session = MagicMock()
    mock_session.run = AsyncMock(return_value=mock_result)

    entity = await repo.upsert_entity(
        mock_session,
        entity_id="ent-1",
        name="FastAPI",
        normalized_name="fastapi",
        entity_type="Technology",
        description="Python web framework",
    )

    assert entity == expected
    mock_session.run.assert_awaited_once()
