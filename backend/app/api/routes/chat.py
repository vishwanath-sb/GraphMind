"""FastAPI router for `/api/chat` question-answering endpoints.

Accepts user questions, retrieval mode selections, and optional document
filters, then delegates to `ChatService`. Exists to separate HTTP routing
and request validation from RAG orchestration logic.
"""

from fastapi import APIRouter, Depends
from neo4j import AsyncSession

from app.database.neo4j import get_neo4j_session
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat_service import ChatService

router = APIRouter(prefix="/api/chat", tags=["Chat"])
chat_service = ChatService()


@router.post("", response_model=ChatResponse)
async def ask_question(
    payload: ChatRequest,
    session: AsyncSession = Depends(get_neo4j_session),
) -> ChatResponse:
    return await chat_service.answer_question(
        session,
        payload.question,
        top_k=payload.top_k,
        retrieval_mode=payload.retrieval_mode,
        document_ids=payload.document_ids,
    )
