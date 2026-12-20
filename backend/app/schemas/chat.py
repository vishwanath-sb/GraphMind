from pydantic import BaseModel, Field


class QuestionEntities(BaseModel):
    entities: list[str] = Field(
        default_factory=list,
        description="Key entity names, technologies, people, companies, or concepts mentioned in the question.",
    )


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=15)


class SourceCitation(BaseModel):
    document_id: str
    filename: str
    chunk_id: str
    chunk_index: int
    excerpt: str
    score: float | None = None


class GraphFact(BaseModel):
    source: str
    relationship: str
    target: str
    evidence: str = ""


class ChatResponse(BaseModel):
    question: str
    answer: str
    citations: list[SourceCitation] = Field(default_factory=list)
    graph_facts: list[GraphFact] = Field(default_factory=list)
