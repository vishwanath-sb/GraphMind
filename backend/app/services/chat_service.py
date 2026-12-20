import logging
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from neo4j import AsyncSession

from app.core.llm import get_chat_model
from app.schemas.chat import ChatResponse, GraphFact, SourceCitation
from app.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)

QA_SYSTEM_PROMPT = """You are GraphMind, an AI assistant answering questions strictly from retrieved Knowledge Graph facts and Document Excerpts.

RULES:
1. Grounding: Answer ONLY using the provided Knowledge Graph Facts and Document Excerpts.
2. Honesty: If the context does not contain enough information to answer the question, state that clearly instead of guessing.
3. Clarity: Be concise, accurate, and mention supporting document filenames when relevant."""


class ChatService:
    """Synthesizes grounded natural-language answers using Hybrid GraphRAG."""

    def __init__(
        self,
        retrieval_service: RetrievalService | None = None,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        self._retrieval = retrieval_service or RetrievalService()
        self._chat_model = chat_model

    def _get_chat_model(self) -> BaseChatModel:
        if self._chat_model is None:
            self._chat_model = get_chat_model(temperature=0.0)
        return self._chat_model

    async def answer_question(
        self, session: AsyncSession, question: str, top_k: int = 5
    ) -> ChatResponse:
        graph_facts, citations = await self._retrieval.retrieve_context(
            session, question, top_k=top_k
        )

        if not graph_facts and not citations:
            answer = (
                "I could not find relevant entities or document excerpts in the "
                "knowledge graph for that question. Try uploading and extracting "
                "relevant documents first."
            )
            await self._log_question(session, question, answer)
            return ChatResponse(
                question=question,
                answer=answer,
                citations=[],
                graph_facts=[],
            )

        context_text = self._format_context(graph_facts, citations)
        ai_message = await self._get_chat_model().ainvoke(
            [
                SystemMessage(content=QA_SYSTEM_PROMPT),
                HumanMessage(
                    content=f"Context:\n{context_text}\n\nQuestion: {question}"
                ),
            ]
        )
        answer = _extract_text_content(ai_message.content)
        await self._log_question(session, question, answer)

        return ChatResponse(
            question=question,
            answer=answer,
            citations=citations,
            graph_facts=graph_facts,
        )

    def _format_context(
        self, graph_facts: list[GraphFact], citations: list[SourceCitation]
    ) -> str:
        sections: list[str] = []

        if graph_facts:
            fact_lines = [
                f"- ({f.source}) -[{f.relationship}]-> ({f.target}) | Evidence: {f.evidence}"
                for f in graph_facts
            ]
            sections.append("Knowledge Graph Facts:\n" + "\n".join(fact_lines))

        if citations:
            chunk_lines = [
                f"[{c.filename}, chunk {c.chunk_index}]: {c.excerpt}"
                for c in citations
            ]
            sections.append("Document Excerpts:\n" + "\n\n".join(chunk_lines))

        return "\n\n".join(sections)

    async def _log_question(
        self, session: AsyncSession, question: str, answer: str
    ) -> None:
        try:
            query = """
            CREATE (q:QueryLog {
                id: $id,
                question: $question,
                answer_preview: $preview,
                created_at: datetime()
            })
            """
            await session.run(
                query,
                id=str(uuid.uuid4()),
                question=question,
                preview=answer[:240],
            )
        except Exception as exc:
            logger.debug("Failed to log question: %s", exc)


def _extract_text_content(content: Any) -> str:
    """Normalize string or multimodal/thinking block lists from LangChain AIMessage."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text" and "text" in block:
                parts.append(str(block["text"]))
        if parts:
            return "\n".join(parts)
    return str(content)
