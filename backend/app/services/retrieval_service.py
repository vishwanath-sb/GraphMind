"""Hybrid GraphRAG retrieval service combining vector search and graph traversal.

Extracts query terms via LLM, queries Neo4j vector index and multi-hop entity
neighborhoods based on `RetrievalMode` (vector, graph, or hybrid), and merges
results via `HybridContextFusionEngine`. Exists to supply grounded context to
`ChatService` with graceful per-modality fallback.
"""

import logging
import time
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from neo4j import AsyncSession

from app.core.config import get_settings
from app.core.llm import get_chat_model, get_embeddings_model
from app.repositories.document_repository import DocumentRepository
from app.repositories.graph_repository import GraphRepository
from app.schemas.chat import GraphFact, QuestionEntities, RetrievalMode, SourceCitation
from app.services.hybrid_fusion import HybridContextFusionEngine, HybridFusionResult

logger = logging.getLogger(__name__)


class RetrievalService:
    """Hybrid GraphRAG retriever coordinating Vector RAG and Neo4j GraphRAG."""

    def __init__(
        self,
        graph_repo: GraphRepository | None = None,
        doc_repo: DocumentRepository | None = None,
        chat_model: BaseChatModel | None = None,
        embeddings_model: Embeddings | None = None,
        fusion_engine: HybridContextFusionEngine | None = None,
    ) -> None:
        self._graph_repo = graph_repo or GraphRepository()
        self._doc_repo = doc_repo or DocumentRepository()
        self._chat_model = chat_model
        self._embeddings_model = embeddings_model
        self._fusion_engine = fusion_engine

    def _get_chat_model(self) -> BaseChatModel:
        if self._chat_model is None:
            self._chat_model = get_chat_model(temperature=0.0)
        return self._chat_model

    def _get_embeddings(self) -> Embeddings:
        if self._embeddings_model is None:
            self._embeddings_model = get_embeddings_model()
        return self._embeddings_model

    def _get_fusion_engine(self) -> HybridContextFusionEngine:
        if self._fusion_engine is None:
            settings = get_settings()
            self._fusion_engine = HybridContextFusionEngine(rrf_k=settings.hybrid_rrf_k)
        return self._fusion_engine

    async def extract_query_terms(self, question: str) -> list[str]:
        structured = self._get_chat_model().with_structured_output(QuestionEntities)
        result = await structured.ainvoke(
            [
                SystemMessage(
                    content=(
                        "Extract the key entity names, technologies, people, organizations, "
                        "or concepts from the user's question for knowledge graph lookup."
                    )
                ),
                HumanMessage(content=question),
            ]
        )
        if not isinstance(result, QuestionEntities):
            result = QuestionEntities.model_validate(result)
        return result.entities

    async def retrieve_vector(
        self,
        session: AsyncSession,
        question: str,
        *,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[SourceCitation]:
        settings = get_settings()
        query_vector = await self._get_embeddings().aembed_query(question)
        chunks: list[dict[str, Any]] = await self._doc_repo.vector_search_chunks(
            session,
            query_vector,
            top_k=top_k,
            similarity_threshold=settings.vector_similarity_threshold,
            document_ids=document_ids,
        )
        return [
            SourceCitation(
                document_id=c["document_id"],
                filename=c["filename"],
                chunk_id=c["chunk_id"],
                chunk_index=c["chunk_index"],
                page_number=c.get("page_number"),
                excerpt=c["text"],
                score=c.get("score"),
            )
            for c in chunks
        ]

    async def retrieve_graph(
        self,
        session: AsyncSession,
        question: str,
        *,
        limit: int = 25,
        max_hops: int = 2,
        document_ids: list[str] | None = None,
    ) -> list[GraphFact]:
        terms = await self.extract_query_terms(question)
        if terms:
            raw_facts = await self._graph_repo.find_entities_and_facts_by_terms(
                session,
                terms,
                limit=limit,
                max_hops=max_hops,
                document_ids=document_ids,
            )
        else:
            raw_facts = await self._graph_repo.get_overview_facts(
                session,
                limit=limit,
                document_ids=document_ids,
            )
        return [GraphFact(**f) for f in raw_facts]

    async def retrieve_hybrid(
        self,
        session: AsyncSession,
        question: str,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> HybridFusionResult:
        start = time.perf_counter()
        warnings: list[str] = []
        vector_results: list[SourceCitation] = []
        graph_results: list[GraphFact] = []

        if mode in {RetrievalMode.VECTOR, RetrievalMode.HYBRID}:
            try:
                vector_results = await self.retrieve_vector(
                    session, question, top_k=top_k, document_ids=document_ids
                )
            except Exception as exc:
                logger.warning("Vector retrieval failed: %s", exc)
                warnings.append(f"Vector retrieval failed: {exc}")

        if mode in {RetrievalMode.GRAPH, RetrievalMode.HYBRID}:
            try:
                graph_results = await self.retrieve_graph(
                    session, question, document_ids=document_ids
                )
            except Exception as exc:
                logger.warning("Graph retrieval failed: %s", exc)
                warnings.append(f"Graph retrieval failed: {exc}")

        fusion = self._get_fusion_engine().fuse(
            question=question,
            vector_results=vector_results,
            graph_results=graph_results,
        )
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        fusion.retrieval_metadata["latency_ms"] = elapsed_ms
        fusion.retrieval_metadata["warnings"] = warnings
        return fusion

    async def retrieve_context(
        self, session: AsyncSession, question: str, top_k: int = 5
    ) -> tuple[list[GraphFact], list[SourceCitation]]:
        """Backward-compatible wrapper returning (graph_facts, citations)."""
        fusion = await self.retrieve_hybrid(
            session, question, mode=RetrievalMode.HYBRID, top_k=top_k
        )
        return fusion.graph_results, fusion.vector_results
