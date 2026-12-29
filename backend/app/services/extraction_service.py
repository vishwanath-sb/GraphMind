"""LLM-powered entity and relationship extraction service for document chunks.

Calls the chat model with structured output, retries on HTTP 429 rate limits,
and filters out ungrounded entities, orphan/self-loop relationships, and unsafe
relationship types. Exists to turn raw text chunks into validated graph triples.
"""

import asyncio
import logging
import re
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.llm import get_chat_model
from app.repositories.graph_repository import validate_relationship_type
from app.schemas.extraction import (
    ChunkExtractionResult,
    ExtractedEntity,
    ExtractedRelationship,
)

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = """You are a precise knowledge graph extraction engine.
Your job is to extract structured entities and relationships from a single document chunk.

STRICT RULES:
1. Grounding: Extract ONLY entities and relationships explicitly supported by the provided text. Do NOT invent facts or use outside knowledge.
2. Evidence: Every entity and relationship MUST include an exact `evidence` quote copied from the text.
3. Entities: Use clear canonical names (e.g., "FastAPI", "Alice Smith", "Neo4j"). Assign the most accurate `entity_type`.
4. Relationships:
   - `source_entity` and `target_entity` MUST match the `name` of entities you extracted.
   - Use UPPER_SNAKE_CASE verb phrases for `relationship_type` (e.g., WORKS_AT, DEVELOPED_BY, USES, PART_OF, DEPENDS_ON, COLLABORATES_WITH, RELATED_TO).
   - Assign `confidence` between 0.0 and 1.0 reflecting how explicitly the text states the relationship.
5. If the text contains no meaningful entities or relationships, return empty lists."""


@dataclass(frozen=True)
class ChunkExtractionWithProvenance:
    """Validated extraction output bound to its source document and chunk."""

    document_id: str
    chunk_id: str
    entities: list[ExtractedEntity]
    relationships: list[ExtractedRelationship]


class ExtractionService:
    """Extracts and validates entities and relationships from text chunks using an LLM."""

    def __init__(self, chat_model: BaseChatModel | None = None) -> None:
        self._chat_model = chat_model

    def _get_model(self) -> BaseChatModel:
        if self._chat_model is None:
            self._chat_model = get_chat_model(temperature=0.0)
        return self._chat_model

    async def extract_from_chunk(
        self,
        *,
        chunk_text: str,
        document_id: str,
        chunk_id: str,
    ) -> ChunkExtractionWithProvenance:
        if not chunk_text.strip():
            return ChunkExtractionWithProvenance(
                document_id=document_id,
                chunk_id=chunk_id,
                entities=[],
                relationships=[],
            )

        structured_llm = self._get_model().with_structured_output(ChunkExtractionResult)
        messages = [
            SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(content=f"Extract entities and relationships from:\n\n{chunk_text}"),
        ]
        raw_result = await self._invoke_with_rate_limit_retry(structured_llm, messages, chunk_id)

        if not isinstance(raw_result, ChunkExtractionResult):
            raw_result = ChunkExtractionResult.model_validate(raw_result)

        valid_entities, valid_relationships = self._validate_extraction(raw_result)

        logger.info(
            "Extracted %d entities and %d relationships from chunk %s",
            len(valid_entities),
            len(valid_relationships),
            chunk_id,
        )

        return ChunkExtractionWithProvenance(
            document_id=document_id,
            chunk_id=chunk_id,
            entities=valid_entities,
            relationships=valid_relationships,
        )

    async def _invoke_with_rate_limit_retry(
        self, structured_llm, messages, chunk_id: str, max_retries: int = 3
    ):
        for attempt in range(max_retries + 1):
            try:
                return await structured_llm.ainvoke(messages)
            except Exception as exc:
                msg = str(exc)
                is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg
                if not is_rate_limit or attempt >= max_retries:
                    raise

                match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
                delay = float(match.group(1)) + 1.0 if match else 15.0 * (attempt + 1)
                delay = min(delay, 65.0)
                logger.warning(
                    "Rate limited on chunk %s (attempt %d/%d); sleeping %.1fs",
                    chunk_id,
                    attempt + 1,
                    max_retries,
                    delay,
                )
                await asyncio.sleep(delay)

    def _validate_extraction(
        self, result: ChunkExtractionResult
    ) -> tuple[list[ExtractedEntity], list[ExtractedRelationship]]:
        """Filter out ungrounded entities, orphan relationships, and unsafe rel types."""
        valid_entities: list[ExtractedEntity] = []
        entity_names_lower: set[str] = set()

        for entity in result.entities:
            name = entity.name.strip()
            evidence = entity.evidence.strip()
            if not name or not evidence:
                continue
            key = name.lower()
            if key in entity_names_lower:
                continue
            entity_names_lower.add(key)
            valid_entities.append(
                entity.model_copy(update={"name": name, "evidence": evidence})
            )

        valid_relationships: list[ExtractedRelationship] = []
        for rel in result.relationships:
            src = rel.source_entity.strip()
            tgt = rel.target_entity.strip()
            evidence = rel.evidence.strip()
            if not src or not tgt or not evidence:
                continue
            if src.lower() == tgt.lower():
                continue
            if src.lower() not in entity_names_lower or tgt.lower() not in entity_names_lower:
                logger.debug("Skipping orphan relationship %s -> %s", src, tgt)
                continue
            try:
                safe_type = validate_relationship_type(rel.relationship_type)
            except ValueError:
                logger.debug("Skipping invalid relationship type: %s", rel.relationship_type)
                continue

            valid_relationships.append(
                rel.model_copy(
                    update={
                        "source_entity": src,
                        "target_entity": tgt,
                        "relationship_type": safe_type,
                        "evidence": evidence,
                    }
                )
            )

        return valid_entities, valid_relationships
