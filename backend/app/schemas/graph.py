"""Pydantic response schemas for Knowledge Graph exploration endpoints.

Defines `GraphNode`, `GraphEdge`, `GraphDataResponse`, `EntityProvenance`, and
`EntityDetailResponse`. Exists to keep `/api/graph` payloads consistent with
the frontend graph visualization types.
"""

from pydantic import BaseModel, Field


class GraphNode(BaseModel):
    id: str
    name: str
    normalized_name: str = ""
    entity_type: str
    description: str = ""


class GraphEdge(BaseModel):
    id: str
    source_id: str
    target_id: str
    type: str
    evidence: str = ""
    document_id: str = ""
    confidence: float = 1.0


class GraphDataResponse(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    entity_types: list[str] = Field(default_factory=list)
    relationship_types: list[str] = Field(default_factory=list)


class EntityProvenance(BaseModel):
    document_id: str
    filename: str
    chunk_id: str
    chunk_index: int
    evidence: str = ""


class EntityDetailResponse(BaseModel):
    entity: GraphNode
    provenance: list[EntityProvenance] = Field(default_factory=list)
    neighbors: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
