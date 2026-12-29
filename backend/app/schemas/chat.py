"""Pydantic schemas for Chat and Hybrid GraphRAG retrieval contracts.

Defines `RetrievalMode`, request/response models (`ChatRequest`, `ChatResponse`),
structured query entity extraction output, citations, graph facts, and retrieval
metadata. Exists to enforce API validation and clear data contracts.
"""

from enum import Enum

from pydantic import BaseModel, Field


class RetrievalMode(str, Enum):
    VECTOR = "vector"
    GRAPH = "graph"
    HYBRID = "hybrid"


class QuestionEntities(BaseModel):
    entities: list[str] = Field(
        default_factory=list,
        description="Key entity names, technologies, people, companies, or concepts mentioned in the question.",
    )


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=15)
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID
    document_ids: list[str] | None = None


class SourceCitation(BaseModel):
    document_id: str
    filename: str
    chunk_id: str
    chunk_index: int
    page_number: int | None = None
    excerpt: str
    score: float | None = None


class GraphFact(BaseModel):
    source: str
    relationship: str
    target: str
    evidence: str = ""
    document_id: str = ""
    filename: str = ""
    hop_distance: int = 1


class RetrievalMetadata(BaseModel):
    vector_chunks: int = 0
    graph_entities: int = 0
    graph_relationships: int = 0
    source_documents: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    question: str
    answer: str
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID
    citations: list[SourceCitation] = Field(default_factory=list)
    graph_facts: list[GraphFact] = Field(default_factory=list)
    retrieval_metadata: RetrievalMetadata = Field(default_factory=RetrievalMetadata)
