"""Pydantic response schemas for the Dashboard summary endpoint.

Models aggregate counts, entity type distribution buckets, recent uploads, and
recent questions. Exists to give the frontend a strongly typed contract for
the `/api/dashboard` payload.
"""

from pydantic import BaseModel, Field


class EntityDistributionItem(BaseModel):
    entity_type: str
    count: int


class RecentUploadItem(BaseModel):
    id: str
    filename: str
    status: str
    chunk_count: int
    created_at: str


class RecentQuestionItem(BaseModel):
    id: str
    question: str
    answer_preview: str
    created_at: str


class DashboardSummaryResponse(BaseModel):
    total_documents: int = 0
    total_entities: int = 0
    total_relationships: int = 0
    entity_distribution: list[EntityDistributionItem] = Field(default_factory=list)
    recent_uploads: list[RecentUploadItem] = Field(default_factory=list)
    recent_questions: list[RecentQuestionItem] = Field(default_factory=list)
