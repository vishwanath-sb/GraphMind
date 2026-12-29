"""Evaluation benchmark test comparing vector, graph, and hybrid recall.

Runs a synthetic multi-hop QA dataset across all three `RetrievalMode` values
to verify hybrid retrieval achieves the highest or equal keyword recall and
complete source coverage. Exists to quantitatively validate hybrid GraphRAG.
"""

from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.schemas.chat import QuestionEntities, RetrievalMode
from app.services.retrieval_service import RetrievalService


@dataclass(frozen=True)
class EvalCase:
    question: str
    query_terms: list[str]
    expected_keywords: set[str]
    expected_sources: set[str]


EVAL_DATASET = [
    EvalCase(
        question="What are the deployment goals of Project Atlas?",
        query_terms=["Project Atlas"],
        expected_keywords={"zero-downtime", "rolling deployment"},
        expected_sources={"atlas.pdf"},
    ),
    EvalCase(
        question="Which database does Maya Chen's department use?",
        query_terms=["Maya Chen"],
        expected_keywords={"neo4j", "enterprise platforms"},
        expected_sources={"atlas.pdf"},
    ),
    EvalCase(
        question="How does Orion Modernization connect to Atlas API?",
        query_terms=["Orion Modernization", "Atlas API"],
        expected_keywords={"eventbridge", "kafka", "atlas api"},
        expected_sources={"atlas.pdf", "orion.docx"},
    ),
]


def _build_eval_retriever() -> RetrievalService:
    async def _mock_vector_search(session, query_embedding, **kwargs):
        # Simulate semantic chunk hits based on the active query
        idx = int(query_embedding[0])
        if idx == 0:
            return [
                {
                    "chunk_id": "atlas_c0",
                    "document_id": "doc-atlas",
                    "filename": "atlas.pdf",
                    "chunk_index": 0,
                    "page_number": 1,
                    "text": "Project Atlas targets zero-downtime rolling deployment across regions.",
                    "score": 0.92,
                }
            ]
        if idx == 1:
            return [
                {
                    "chunk_id": "atlas_c1",
                    "document_id": "doc-atlas",
                    "filename": "atlas.pdf",
                    "chunk_index": 1,
                    "page_number": 2,
                    "text": "Maya Chen leads the Enterprise Platforms engineering group.",
                    "score": 0.85,
                }
            ]
        return [
            {
                "chunk_id": "orion_c0",
                "document_id": "doc-orion",
                "filename": "orion.docx",
                "chunk_index": 0,
                "page_number": None,
                "text": "Orion Modernization streams domain events through Kafka.",
                "score": 0.89,
            }
        ]

    async def _mock_graph_search(session, terms, **kwargs):
        joined = " ".join(terms).lower()
        if "maya chen" in joined:
            return [
                {
                    "source": "Maya Chen",
                    "relationship": "LEADS",
                    "target": "Enterprise Platforms",
                    "evidence": "Maya Chen leads Enterprise Platforms.",
                    "document_id": "doc-atlas",
                    "filename": "atlas.pdf",
                    "hop_distance": 1,
                },
                {
                    "source": "Enterprise Platforms",
                    "relationship": "USES",
                    "target": "Neo4j",
                    "evidence": "Enterprise Platforms stores graphs in Neo4j.",
                    "document_id": "doc-atlas",
                    "filename": "atlas.pdf",
                    "hop_distance": 2,
                },
            ]
        if "orion" in joined or "atlas api" in joined:
            return [
                {
                    "source": "Orion Modernization",
                    "relationship": "INTEGRATES_WITH",
                    "target": "Atlas API",
                    "evidence": "Orion publishes events to Atlas API via EventBridge.",
                    "document_id": "doc-atlas",
                    "filename": "atlas.pdf",
                    "hop_distance": 1,
                }
            ]
        return []

    mock_graph_repo = MagicMock()
    mock_graph_repo.find_entities_and_facts_by_terms = AsyncMock(
        side_effect=_mock_graph_search
    )
    mock_doc_repo = MagicMock()
    mock_doc_repo.vector_search_chunks = AsyncMock(side_effect=_mock_vector_search)

    async def _mock_extract_terms(messages):
        q = messages[-1].content
        for case in EVAL_DATASET:
            if case.question == q:
                return QuestionEntities(entities=case.query_terms)
        return QuestionEntities(entities=[])

    mock_structured = MagicMock()
    mock_structured.ainvoke = AsyncMock(side_effect=_mock_extract_terms)
    mock_chat = MagicMock()
    mock_chat.with_structured_output.return_value = mock_structured

    async def _mock_embed(question: str):
        for idx, case in enumerate(EVAL_DATASET):
            if case.question == question:
                return [float(idx), 0.5]
        return [0.0, 0.5]

    mock_embeddings = MagicMock()
    mock_embeddings.aembed_query = AsyncMock(side_effect=_mock_embed)

    return RetrievalService(
        graph_repo=mock_graph_repo,
        doc_repo=mock_doc_repo,
        chat_model=mock_chat,
        embeddings_model=mock_embeddings,
    )


def _compute_recall(context_text: str, expected_keywords: set[str]) -> float:
    lowered = context_text.lower()
    hits = sum(1 for kw in expected_keywords if kw in lowered)
    return hits / len(expected_keywords)


@pytest.mark.anyio
async def test_hybrid_mode_achieves_highest_or_equal_recall_across_eval_dataset() -> None:
    retriever = _build_eval_retriever()
    session = MagicMock()

    mode_recalls: dict[RetrievalMode, list[float]] = {
        RetrievalMode.VECTOR: [],
        RetrievalMode.GRAPH: [],
        RetrievalMode.HYBRID: [],
    }
    mode_citation_ok: dict[RetrievalMode, list[bool]] = {
        RetrievalMode.VECTOR: [],
        RetrievalMode.GRAPH: [],
        RetrievalMode.HYBRID: [],
    }

    for case in EVAL_DATASET:
        for mode in (RetrievalMode.VECTOR, RetrievalMode.GRAPH, RetrievalMode.HYBRID):
            fusion = await retriever.retrieve_hybrid(
                session, case.question, mode=mode, top_k=5
            )
            recall = _compute_recall(fusion.formatted_context, case.expected_keywords)
            mode_recalls[mode].append(recall)
            mode_citation_ok[mode].append(
                case.expected_sources.issubset(set(fusion.source_documents))
            )
            assert fusion.retrieval_metadata["latency_ms"] >= 0.0

    avg_vector = sum(mode_recalls[RetrievalMode.VECTOR]) / len(EVAL_DATASET)
    avg_graph = sum(mode_recalls[RetrievalMode.GRAPH]) / len(EVAL_DATASET)
    avg_hybrid = sum(mode_recalls[RetrievalMode.HYBRID]) / len(EVAL_DATASET)

    assert avg_hybrid == 1.0
    assert avg_hybrid >= avg_vector
    assert avg_hybrid >= avg_graph
    assert all(mode_citation_ok[RetrievalMode.HYBRID])
