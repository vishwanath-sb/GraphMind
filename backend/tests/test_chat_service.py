"""Unit and API tests for `ChatService`, `RetrievalService` modes, and `/api/chat`.

Verifies grounded answers with citations, empty-retrieval handling, Gemini
content-block normalization, vector/graph/hybrid mode routing, and request
validation. Exists to prevent regressions in the QA pipeline.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.database.neo4j import get_neo4j_session
from app.main import app
from app.schemas.chat import GraphFact, QuestionEntities, RetrievalMode, SourceCitation
from app.services.chat_service import ChatService
from app.services.retrieval_service import RetrievalService


@pytest.mark.anyio
async def test_chat_service_returns_grounded_answer_with_citations() -> None:
    mock_retrieval = MagicMock()
    del mock_retrieval.retrieve_hybrid
    mock_retrieval.retrieve_context = AsyncMock(
        return_value=(
            [
                GraphFact(
                    source="GraphMind",
                    relationship="USES",
                    target="Neo4j",
                    evidence="GraphMind stores entities in Neo4j.",
                )
            ],
            [
                SourceCitation(
                    document_id="doc-1",
                    filename="arch.txt",
                    chunk_id="doc-1_chunk_0",
                    chunk_index=0,
                    excerpt="GraphMind stores entities in Neo4j.",
                    score=0.92,
                )
            ],
        )
    )

    mock_ai_msg = MagicMock()
    mock_ai_msg.content = "GraphMind uses Neo4j to store entities (arch.txt)."

    mock_chat_model = MagicMock()
    mock_chat_model.ainvoke = AsyncMock(return_value=mock_ai_msg)

    mock_session = MagicMock()
    mock_session.run = AsyncMock()

    service = ChatService(
        retrieval_service=mock_retrieval, chat_model=mock_chat_model
    )
    res = await service.answer_question(mock_session, "What database does GraphMind use?")

    assert "Neo4j" in res.answer
    assert len(res.graph_facts) == 1
    assert len(res.citations) == 1
    assert res.citations[0].filename == "arch.txt"


@pytest.mark.anyio
async def test_chat_service_handles_empty_retrieval_gracefully() -> None:
    mock_retrieval = MagicMock()
    del mock_retrieval.retrieve_hybrid
    mock_retrieval.retrieve_context = AsyncMock(return_value=([], []))

    mock_session = MagicMock()
    mock_session.run = AsyncMock()

    service = ChatService(
        retrieval_service=mock_retrieval, chat_model=MagicMock()
    )
    res = await service.answer_question(mock_session, "Unknown topic?")

    assert "could not find relevant" in res.answer.lower()
    assert res.citations == []
    assert res.graph_facts == []


@pytest.mark.anyio
async def test_chat_service_extracts_text_from_gemini_block_list() -> None:
    mock_retrieval = MagicMock()
    del mock_retrieval.retrieve_hybrid
    mock_retrieval.retrieve_context = AsyncMock(
        return_value=(
            [
                GraphFact(
                    source="Maya Chen",
                    relationship="LEADS",
                    target="Enterprise Platforms",
                    evidence="Maya Chen leads Enterprise Platforms.",
                )
            ],
            [],
        )
    )

    mock_ai_msg = MagicMock()
    mock_ai_msg.content = [
        {
            "type": "text",
            "text": "Maya Chen leads Enterprise Platforms.",
            "extras": {"signature": "abc123"},
        }
    ]

    mock_chat_model = MagicMock()
    mock_chat_model.ainvoke = AsyncMock(return_value=mock_ai_msg)

    mock_session = MagicMock()
    mock_session.run = AsyncMock()

    service = ChatService(
        retrieval_service=mock_retrieval, chat_model=mock_chat_model
    )
    res = await service.answer_question(mock_session, "Who leads Enterprise Platforms?")

    assert res.answer == "Maya Chen leads Enterprise Platforms."


@pytest.mark.anyio
async def test_retrieval_service_respects_vector_and_graph_modes() -> None:
    mock_graph_repo = MagicMock()
    mock_graph_repo.find_entities_and_facts_by_terms = AsyncMock(
        return_value=[
            {
                "source": "Atlas",
                "relationship": "USES",
                "target": "Neo4j",
                "evidence": "Atlas uses Neo4j.",
                "document_id": "doc-1",
                "filename": "atlas.pdf",
                "hop_distance": 1,
            }
        ]
    )
    mock_doc_repo = MagicMock()
    mock_doc_repo.vector_search_chunks = AsyncMock(
        return_value=[
            {
                "chunk_id": "doc-1_chunk_0",
                "document_id": "doc-1",
                "filename": "atlas.pdf",
                "chunk_index": 0,
                "page_number": 1,
                "text": "Atlas uses Neo4j.",
                "score": 0.9,
            }
        ]
    )

    mock_structured = MagicMock()
    mock_structured.ainvoke = AsyncMock(return_value=QuestionEntities(entities=["Atlas"]))
    mock_chat = MagicMock()
    mock_chat.with_structured_output.return_value = mock_structured

    mock_embeddings = MagicMock()
    mock_embeddings.aembed_query = AsyncMock(return_value=[0.1, 0.2])

    retriever = RetrievalService(
        graph_repo=mock_graph_repo,
        doc_repo=mock_doc_repo,
        chat_model=mock_chat,
        embeddings_model=mock_embeddings,
    )

    vec_only = await retriever.retrieve_hybrid(
        MagicMock(), "What does Atlas use?", mode=RetrievalMode.VECTOR
    )
    assert len(vec_only.vector_results) == 1
    assert len(vec_only.graph_results) == 0

    graph_only = await retriever.retrieve_hybrid(
        MagicMock(), "What does Atlas use?", mode=RetrievalMode.GRAPH
    )
    assert len(graph_only.vector_results) == 0
    assert len(graph_only.graph_results) == 1

    hybrid = await retriever.retrieve_hybrid(
        MagicMock(), "What does Atlas use?", mode=RetrievalMode.HYBRID
    )
    assert len(hybrid.vector_results) == 1
    assert len(hybrid.graph_results) == 1
    assert hybrid.retrieval_metadata["vector_chunks"] == 1
    assert hybrid.retrieval_metadata["graph_relationships"] == 1


def test_chat_endpoint_rejects_invalid_retrieval_mode() -> None:
    app.dependency_overrides[get_neo4j_session] = lambda: MagicMock()
    try:
        with (
            patch("app.main.neo4j_client.connect", new=AsyncMock()),
            patch("app.main.neo4j_client.close", new=AsyncMock()),
            patch("app.main.init_neo4j_schema", new=AsyncMock()),
        ):
            with TestClient(app) as client:
                res = client.post(
                    "/api/chat",
                    json={"question": "Hello?", "retrieval_mode": "invalid_mode"},
                )
            assert res.status_code == 422
    finally:
        app.dependency_overrides.clear()
