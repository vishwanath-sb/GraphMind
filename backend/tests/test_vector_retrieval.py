"""Unit tests for Neo4j vector search parameters and embedding reuse.

Confirms `vector_search_chunks` forwards similarity threshold, document IDs,
and over-fetched `fetch_k`, and that `GraphService` skips re-embedding chunks
already embedded with the active model. Exists to protect vector retrieval.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.config import get_settings
from app.repositories.document_repository import DocumentRepository
from app.services.extraction_service import ChunkExtractionWithProvenance
from app.services.graph_service import GraphService


class _AsyncResultIter:
    def __init__(self, rows):
        self._rows = iter(rows)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._rows)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


@pytest.mark.anyio
async def test_vector_search_chunks_passes_threshold_and_document_filter() -> None:
    repo = DocumentRepository()
    mock_session = MagicMock()
    mock_session.run = AsyncMock(
        return_value=_AsyncResultIter(
            [
                {
                    "result": {
                        "chunk_id": "doc-1_chunk_0",
                        "document_id": "doc-1",
                        "filename": "atlas.pdf",
                        "chunk_index": 0,
                        "page_number": 1,
                        "text": "Atlas uses Neo4j.",
                        "score": 0.88,
                    }
                }
            ]
        )
    )

    results = await repo.vector_search_chunks(
        mock_session,
        query_embedding=[0.1, 0.2],
        top_k=3,
        similarity_threshold=0.5,
        document_ids=["doc-1"],
    )

    assert len(results) == 1
    assert results[0]["page_number"] == 1
    call_kwargs = mock_session.run.call_args.kwargs
    assert call_kwargs["similarity_threshold"] == 0.5
    assert call_kwargs["document_ids"] == ["doc-1"]
    assert call_kwargs["fetch_k"] == 12


@pytest.mark.anyio
async def test_graph_service_skips_reembedding_unchanged_chunks() -> None:
    active_model = get_settings().embedding_model

    mock_doc_repo = MagicMock()
    mock_doc_repo.get_document = AsyncMock(return_value={"id": "doc-1"})
    mock_doc_repo.get_document_chunks = AsyncMock(
        return_value=[
            {
                "id": "doc-1_chunk_0",
                "text": "Already embedded chunk.",
                "embedding_model": active_model,
            }
        ]
    )
    mock_doc_repo.set_chunk_embeddings = AsyncMock()
    mock_doc_repo.update_status = AsyncMock()

    mock_extraction = MagicMock()
    mock_extraction.extract_from_chunk = AsyncMock(
        return_value=ChunkExtractionWithProvenance(
            document_id="doc-1",
            chunk_id="doc-1_chunk_0",
            entities=[],
            relationships=[],
        )
    )

    mock_embeddings = MagicMock()
    mock_embeddings.aembed_documents = AsyncMock()

    service = GraphService(
        document_repo=mock_doc_repo,
        graph_repo=MagicMock(),
        extraction_service=mock_extraction,
        embeddings_model=mock_embeddings,
    )

    await service.process_document_to_graph(MagicMock(), "doc-1")

    mock_embeddings.aembed_documents.assert_not_awaited()
    mock_doc_repo.set_chunk_embeddings.assert_not_awaited()
