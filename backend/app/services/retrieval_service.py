import logging
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from neo4j import AsyncSession

from app.core.llm import get_chat_model, get_embeddings_model
from app.repositories.document_repository import DocumentRepository
from app.repositories.graph_repository import GraphRepository
from app.schemas.chat import GraphFact, QuestionEntities, SourceCitation

logger = logging.getLogger(__name__)


class RetrievalService:
    """Hybrid GraphRAG retriever combining Neo4j graph traversal and vector search."""

    def __init__(
        self,
        graph_repo: GraphRepository | None = None,
        doc_repo: DocumentRepository | None = None,
        chat_model: BaseChatModel | None = None,
        embeddings_model: Embeddings | None = None,
    ) -> None:
        self._graph_repo = graph_repo or GraphRepository()
        self._doc_repo = doc_repo or DocumentRepository()
        self._chat_model = chat_model
        self._embeddings_model = embeddings_model

    def _get_chat_model(self) -> BaseChatModel:
        if self._chat_model is None:
            self._chat_model = get_chat_model(temperature=0.0)
        return self._chat_model

    def _get_embeddings(self) -> Embeddings:
        if self._embeddings_model is None:
            self._embeddings_model = get_embeddings_model()
        return self._embeddings_model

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

    async def retrieve_context(
        self, session: AsyncSession, question: str, top_k: int = 5
    ) -> tuple[list[GraphFact], list[SourceCitation]]:
        terms = await self.extract_query_terms(question)
        raw_facts = await self._graph_repo.find_entities_and_facts_by_terms(
            session, terms, limit=25
        )
        graph_facts = [GraphFact(**f) for f in raw_facts]

        citations: list[SourceCitation] = []
        try:
            query_vector = await self._get_embeddings().aembed_query(question)
            chunks: list[dict[str, Any]] = await self._doc_repo.vector_search_chunks(
                session, query_vector, top_k=top_k
            )
            citations = [
                SourceCitation(
                    document_id=c["document_id"],
                    filename=c["filename"],
                    chunk_id=c["chunk_id"],
                    chunk_index=c["chunk_index"],
                    excerpt=c["text"],
                    score=c.get("score"),
                )
                for c in chunks
            ]
        except Exception as exc:
            logger.warning("Vector retrieval skipped or failed: %s", exc)

        return graph_facts, citations
