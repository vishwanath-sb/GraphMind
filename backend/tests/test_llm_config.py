"""Unit tests for extraction schema validation and LLM provider selection.

Checks Pydantic constraints on extraction models, Gemini instantiation via
`get_chat_model()`, and rejection of unknown providers. Exists to catch
configuration and schema mismatches early.
"""

from unittest.mock import patch

import pytest
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import ValidationError

from app.core.config import Settings
from app.core.llm import get_chat_model
from app.schemas.extraction import (
    ChunkExtractionResult,
    EntityCategory,
    ExtractedEntity,
    ExtractedRelationship,
)


def test_chunk_extraction_result_validates_entities_and_relationships() -> None:
    result = ChunkExtractionResult(
        entities=[
            ExtractedEntity(
                name="GraphMind",
                entity_type=EntityCategory.PRODUCT,
                description="Knowledge graph platform",
                evidence="GraphMind builds knowledge graphs.",
            ),
            ExtractedEntity(
                name="Neo4j",
                entity_type=EntityCategory.TECHNOLOGY,
                description="Graph database",
                evidence="GraphMind stores data in Neo4j.",
            ),
        ],
        relationships=[
            ExtractedRelationship(
                source_entity="GraphMind",
                target_entity="Neo4j",
                relationship_type="USES",
                evidence="GraphMind stores data in Neo4j.",
                confidence=0.95,
            )
        ],
    )
    assert len(result.entities) == 2
    assert result.relationships[0].relationship_type == "USES"


def test_extracted_relationship_rejects_invalid_confidence() -> None:
    with pytest.raises(ValidationError):
        ExtractedRelationship(
            source_entity="A",
            target_entity="B",
            relationship_type="USES",
            evidence="A uses B.",
            confidence=1.5,
        )


def test_get_chat_model_returns_gemini_when_configured() -> None:
    fake_settings = Settings(
        neo4j_password="pw",
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        google_api_key="test-key",
    )
    with patch("app.core.llm.get_settings", return_value=fake_settings):
        model = get_chat_model()
        assert isinstance(model, ChatGoogleGenerativeAI)


def test_get_chat_model_rejects_unknown_provider() -> None:
    fake_settings = Settings(
        neo4j_password="pw",
        llm_provider="unknown_vendor",
        google_api_key="test-key",
    )
    with patch("app.core.llm.get_settings", return_value=fake_settings):
        with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
            get_chat_model()
