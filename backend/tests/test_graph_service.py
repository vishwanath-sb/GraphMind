"""Unit tests for `GraphService` entity ID determinism and extraction workflow.

Tests UUID5 deduplication across casing/whitespace, successful document-to-graph
processing with embeddings, and marking documents `failed` on error. Exists to
verify graph construction orchestration in isolation.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.schemas.document import DocumentStatus
from app.schemas.extraction import (
    EntityCategory,
    ExtractedEntity,
    ExtractedRelationship,
)
from app.services.extraction_service import ChunkExtractionWithProvenance
from app.services.graph_service import (
    GraphService,
    normalize_entity_name,
    stable_entity_id,
)


def test_stable_entity_id_is_deterministic_across_casing() -> None:
    id1 = stable_entity_id(normalize_entity_name("  FastAPI "), "Technology")
    id2 = stable_entity_id(normalize_entity_name("fastapi"), "Technology")
    id3 = stable_entity_id(normalize_entity_name("fastapi"), "Product")
    assert id1 == id2
    assert id1 != id3


@pytest.mark.anyio
async def test_process_document_to_graph_succeeds() -> None:
    mock_doc_repo = MagicMock()
    mock_doc_repo.get_document = AsyncMock(return_value={"id": "doc-1"})
    mock_doc_repo.get_document_chunks = AsyncMock(
        return_value=[{"id": "doc-1_chunk_0", "text": "Alice uses Neo4j."}]
    )
    mock_doc_repo.set_chunk_embeddings = AsyncMock()
    mock_doc_repo.update_status = AsyncMock()

    mock_graph_repo = MagicMock()
    mock_graph_repo.upsert_entity = AsyncMock()
    mock_graph_repo.link_chunk_mentions_entity = AsyncMock()
    mock_graph_repo.create_relationship = AsyncMock()

    mock_extraction_service = MagicMock()
    mock_extraction_service.extract_from_chunk = AsyncMock(
        return_value=ChunkExtractionWithProvenance(
            document_id="doc-1",
            chunk_id="doc-1_chunk_0",
            entities=[
                ExtractedEntity(
                    name="Alice",
                    entity_type=EntityCategory.PERSON,
                    description="Developer",
                    evidence="Alice uses Neo4j.",
                ),
                ExtractedEntity(
                    name="Neo4j",
                    entity_type=EntityCategory.TECHNOLOGY,
                    description="Graph DB",
                    evidence="Alice uses Neo4j.",
                ),
            ],
            relationships=[
                ExtractedRelationship(
                    source_entity="Alice",
                    target_entity="Neo4j",
                    relationship_type="USES",
                    evidence="Alice uses Neo4j.",
                    confidence=0.95,
                )
            ],
        )
    )

    mock_embeddings = MagicMock()
    mock_embeddings.aembed_documents = AsyncMock(return_value=[[0.1, 0.2, 0.3]])

    service = GraphService(
        document_repo=mock_doc_repo,
        graph_repo=mock_graph_repo,
        extraction_service=mock_extraction_service,
        embeddings_model=mock_embeddings,
    )

    result = await service.process_document_to_graph(MagicMock(), "doc-1")

    assert result.status == DocumentStatus.COMPLETED
    assert result.chunks_processed == 1
    assert result.entities_extracted == 2
    assert result.relationships_extracted == 1
    assert mock_graph_repo.upsert_entity.await_count == 2
    assert mock_graph_repo.link_chunk_mentions_entity.await_count == 2
    mock_graph_repo.create_relationship.assert_awaited_once()
    mock_doc_repo.set_chunk_embeddings.assert_awaited_once()
    mock_doc_repo.update_status.assert_any_await(
        mock_doc_repo.update_status.call_args_list[0].args[0],
        "doc-1",
        "processing",
    )
    mock_doc_repo.update_status.assert_any_await(
        mock_doc_repo.update_status.call_args_list[1].args[0],
        "doc-1",
        "completed",
    )


@pytest.mark.anyio
async def test_process_document_to_graph_marks_failed_on_error() -> None:
    mock_doc_repo = MagicMock()
    mock_doc_repo.get_document = AsyncMock(return_value={"id": "doc-1"})
    mock_doc_repo.get_document_chunks = AsyncMock(
        return_value=[{"id": "doc-1_chunk_0", "text": "Some text"}]
    )
    mock_doc_repo.update_status = AsyncMock()

    mock_extraction_service = MagicMock()
    mock_extraction_service.extract_from_chunk = AsyncMock(
        side_effect=RuntimeError("LLM quota exceeded")
    )

    service = GraphService(
        document_repo=mock_doc_repo,
        graph_repo=MagicMock(),
        extraction_service=mock_extraction_service,
    )

    with pytest.raises(RuntimeError, match="LLM quota exceeded"):
        await service.process_document_to_graph(MagicMock(), "doc-1")

    last_call = mock_doc_repo.update_status.call_args_list[-1]
    assert last_call.args[2] == "failed"
    assert "LLM quota exceeded" in last_call.kwargs["error_message"]
