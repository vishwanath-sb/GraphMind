"""Unit tests for multi-hop graph retrieval and overview fallback behavior.

Verifies `find_entities_and_facts_by_terms` uses multi-hop Cypher with
document filtering and that `retrieve_graph` falls back to overview facts
when no query entities are extracted. Exists to guard GraphRAG retrieval.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.repositories.graph_repository import GraphRepository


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
async def test_find_entities_and_facts_supports_multihop_and_provenance() -> None:
    repo = GraphRepository()
    mock_session = MagicMock()
    mock_session.run = AsyncMock(
        return_value=_AsyncResultIter(
            [
                {
                    "fact": {
                        "source": "Alice",
                        "relationship": "WORKS_AT",
                        "target": "Google",
                        "evidence": "Alice works at Google.",
                        "document_id": "doc-1",
                        "filename": "org.pdf",
                        "hop_distance": 1,
                    }
                },
                {
                    "fact": {
                        "source": "Google",
                        "relationship": "DEVELOPS",
                        "target": "Android",
                        "evidence": "Google develops Android.",
                        "document_id": "doc-1",
                        "filename": "org.pdf",
                        "hop_distance": 2,
                    }
                },
            ]
        )
    )

    facts = await repo.find_entities_and_facts_by_terms(
        mock_session,
        terms=["Alice"],
        max_hops=2,
        document_ids=["doc-1"],
    )

    assert len(facts) == 2
    assert facts[0]["hop_distance"] == 1
    assert facts[1]["hop_distance"] == 2
    assert facts[1]["filename"] == "org.pdf"
    cypher = mock_session.run.call_args.args[0]
    assert "*1..2" in cypher
    assert mock_session.run.call_args.kwargs["document_ids"] == ["doc-1"]


@pytest.mark.anyio
async def test_retrieve_graph_falls_back_to_overview_when_no_terms_extracted() -> None:
    from app.schemas.chat import QuestionEntities
    from app.services.retrieval_service import RetrievalService

    mock_graph_repo = MagicMock()
    mock_graph_repo.get_overview_facts = AsyncMock(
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
    mock_structured = MagicMock()
    mock_structured.ainvoke = AsyncMock(return_value=QuestionEntities(entities=[]))
    mock_chat = MagicMock()
    mock_chat.with_structured_output.return_value = mock_structured

    retriever = RetrievalService(graph_repo=mock_graph_repo, chat_model=mock_chat)
    facts = await retriever.retrieve_graph(MagicMock(), "give me the entities all names")

    assert len(facts) == 1
    assert facts[0].source == "Atlas"
    mock_graph_repo.get_overview_facts.assert_awaited_once()
