from unittest.mock import AsyncMock, MagicMock

import pytest

from app.schemas.chat import GraphFact, SourceCitation
from app.services.chat_service import ChatService


@pytest.mark.anyio
async def test_chat_service_returns_grounded_answer_with_citations() -> None:
    mock_retrieval = MagicMock()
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
