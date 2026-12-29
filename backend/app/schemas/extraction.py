"""Pydantic schemas defining structured LLM output for graph extraction.

Specifies allowed `EntityCategory` values and the `ExtractedEntity`,
`ExtractedRelationship`, and `ChunkExtractionResult` models used with
`with_structured_output()`. Exists to constrain and validate LLM extractions
before they enter Neo4j.
"""

from enum import Enum

from pydantic import BaseModel, Field


class EntityCategory(str, Enum):
    PERSON = "Person"
    ORGANIZATION = "Organization"
    COMPANY = "Company"
    TECHNOLOGY = "Technology"
    PRODUCT = "Product"
    CONCEPT = "Concept"
    LOCATION = "Location"
    PROCESS = "Process"
    DEPARTMENT = "Department"


class ExtractedEntity(BaseModel):
    name: str = Field(
        description="Canonical name of the entity as stated in the text."
    )
    entity_type: EntityCategory = Field(
        description="Category of the entity."
    )
    description: str = Field(
        default="",
        description="Brief factual description of the entity grounded only in the text.",
    )
    evidence: str = Field(
        description="Exact quote or sentence from the chunk supporting this entity."
    )


class ExtractedRelationship(BaseModel):
    source_entity: str = Field(
        description="Name of the source entity (must match an extracted entity name)."
    )
    target_entity: str = Field(
        description="Name of the target entity (must match an extracted entity name)."
    )
    relationship_type: str = Field(
        description=(
            "Uppercase underscore-separated relationship type such as "
            "WORKS_AT, DEVELOPED_BY, USES, PART_OF, DEPENDS_ON, COLLABORATES_WITH, RELATED_TO."
        )
    )
    evidence: str = Field(
        description="Exact quote or sentence from the chunk supporting this relationship."
    )
    confidence: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0 based on how explicitly the text states this relationship.",
    )


class ChunkExtractionResult(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    relationships: list[ExtractedRelationship] = Field(default_factory=list)
