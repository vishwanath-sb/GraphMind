"""Unit tests for `ExtractionService` validation and rate-limit retry logic.

Checks that ungrounded entities, orphan relationships, and self-loops are
filtered out and that HTTP 429 responses trigger timed retries. Exists to
verify extraction quality and resilience without calling live LLMs.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.schemas.extraction import (
    ChunkExtractionResult,
    EntityCategory,
    ExtractedEntity,
    ExtractedRelationship,
)
from app.services.extraction_service import ExtractionService


@pytest.mark.anyio
async def test_extract_from_chunk_filters_orphan_and_ungrounded_items() -> None:
    mock_result = ChunkExtractionResult(
        entities=[
            ExtractedEntity(
                name="Alice",
                entity_type=EntityCategory.PERSON,
                description="Engineer",
                evidence="Alice works at Acme Corp.",
            ),
            ExtractedEntity(
                name="Acme Corp",
                entity_type=EntityCategory.COMPANY,
                description="Tech company",
                evidence="Alice works at Acme Corp.",
            ),
            ExtractedEntity(
                name="Ghost",
                entity_type=EntityCategory.CONCEPT,
                description="Missing evidence",
                evidence="   ",
            ),
        ],
        relationships=[
            ExtractedRelationship(
                source_entity="Alice",
                target_entity="Acme Corp",
                relationship_type="works_at",
                evidence="Alice works at Acme Corp.",
                confidence=0.95,
            ),
            ExtractedRelationship(
                source_entity="Alice",
                target_entity="UnknownOrg",
                relationship_type="USES",
                evidence="Orphan target should be dropped.",
                confidence=0.8,
            ),
            ExtractedRelationship(
                source_entity="Alice",
                target_entity="Alice",
                relationship_type="RELATED_TO",
                evidence="Self-loop should be dropped.",
                confidence=0.7,
            ),
        ],
    )

    mock_structured_llm = MagicMock()
    mock_structured_llm.ainvoke = AsyncMock(return_value=mock_result)

    mock_chat_model = MagicMock()
    mock_chat_model.with_structured_output.return_value = mock_structured_llm

    service = ExtractionService(chat_model=mock_chat_model)
    output = await service.extract_from_chunk(
        chunk_text="Alice works at Acme Corp.",
        document_id="doc-1",
        chunk_id="doc-1_chunk_0",
    )

    assert output.document_id == "doc-1"
    assert output.chunk_id == "doc-1_chunk_0"
    assert [e.name for e in output.entities] == ["Alice", "Acme Corp"]
    assert len(output.relationships) == 1
    assert output.relationships[0].relationship_type == "WORKS_AT"


@pytest.mark.anyio
async def test_extract_from_chunk_retries_on_429_rate_limit() -> None:
    mock_result = ChunkExtractionResult(entities=[], relationships=[])
    mock_structured_llm = MagicMock()
    mock_structured_llm.ainvoke = AsyncMock(
        side_effect=[
            RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 2.5s."),
            mock_result,
        ]
    )

    mock_chat_model = MagicMock()
    mock_chat_model.with_structured_output.return_value = mock_structured_llm

    service = ExtractionService(chat_model=mock_chat_model)
    with patch("app.services.extraction_service.asyncio.sleep", new=AsyncMock()) as sleep_mock:
        output = await service.extract_from_chunk(
            chunk_text="Test chunk",
            document_id="doc-1",
            chunk_id="doc-1_chunk_0",
        )

    assert output.entities == []
    sleep_mock.assert_awaited_once_with(3.5)
