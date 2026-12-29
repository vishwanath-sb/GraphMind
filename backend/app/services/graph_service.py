"""Service that builds the Neo4j knowledge graph and chunk embeddings for a document.

Deterministically normalizes entity names into UUID5 IDs for deduplication,
runs per-chunk extraction, writes entities/mentions/relationships to Neo4j,
and generates missing vector embeddings while tracking processing status.
Exists to orchestrate the full document-to-graph pipeline.
"""

import logging
import re
import uuid

from langchain_core.embeddings import Embeddings
from neo4j import AsyncSession

from app.core.config import get_settings
from app.core.llm import get_embeddings_model
from app.repositories.document_repository import DocumentRepository
from app.repositories.graph_repository import GraphRepository
from app.schemas.document import DocumentExtractionResponse, DocumentStatus
from app.services.extraction_service import ExtractionService

logger = logging.getLogger(__name__)


class DocumentNotFoundError(Exception):
    """Raised when a target document does not exist."""


def normalize_entity_name(name: str) -> str:
    """Normalize an entity name for deterministic resolution and deduplication."""
    collapsed = re.sub(r"\s+", " ", name.strip())
    return collapsed.lower()


def stable_entity_id(normalized_name: str, entity_type: str) -> str:
    """Generate a deterministic UUID5 from normalized name and entity type."""
    key = f"{entity_type.strip().lower()}::{normalized_name}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, key))


class GraphService:
    """Coordinates entity resolution and knowledge graph construction in Neo4j."""

    def __init__(
        self,
        document_repo: DocumentRepository | None = None,
        graph_repo: GraphRepository | None = None,
        extraction_service: ExtractionService | None = None,
        embeddings_model: Embeddings | None = None,
    ) -> None:
        self._doc_repo = document_repo or DocumentRepository()
        self._graph_repo = graph_repo or GraphRepository()
        self._extraction_service = extraction_service or ExtractionService()
        self._embeddings_model = embeddings_model

    def _get_embeddings(self) -> Embeddings:
        if self._embeddings_model is None:
            self._embeddings_model = get_embeddings_model()
        return self._embeddings_model

    async def process_document_to_graph(
        self, session: AsyncSession, document_id: str
    ) -> DocumentExtractionResponse:
        doc = await self._doc_repo.get_document(session, document_id)
        if doc is None:
            raise DocumentNotFoundError(f"Document '{document_id}' not found.")

        chunks = await self._doc_repo.get_document_chunks(session, document_id)
        await self._doc_repo.update_status(
            session, document_id, DocumentStatus.PROCESSING.value
        )

        total_entities = 0
        total_relationships = 0

        try:
            for chunk in chunks:
                extraction = await self._extraction_service.extract_from_chunk(
                    chunk_text=chunk["text"],
                    document_id=document_id,
                    chunk_id=chunk["id"],
                )

                name_to_id: dict[str, str] = {}

                for entity in extraction.entities:
                    norm_name = normalize_entity_name(entity.name)
                    entity_id = stable_entity_id(norm_name, entity.entity_type.value)
                    name_to_id[entity.name.lower()] = entity_id

                    await self._graph_repo.upsert_entity(
                        session,
                        entity_id=entity_id,
                        name=entity.name,
                        normalized_name=norm_name,
                        entity_type=entity.entity_type.value,
                        description=entity.description,
                    )
                    await self._graph_repo.link_chunk_mentions_entity(
                        session,
                        chunk_id=chunk["id"],
                        entity_id=entity_id,
                        evidence=entity.evidence,
                    )
                    total_entities += 1

                for rel in extraction.relationships:
                    src_id = name_to_id.get(rel.source_entity.lower())
                    tgt_id = name_to_id.get(rel.target_entity.lower())
                    if not src_id or not tgt_id:
                        continue

                    await self._graph_repo.create_relationship(
                        session,
                        source_id=src_id,
                        target_id=tgt_id,
                        rel_type=rel.relationship_type,
                        evidence=rel.evidence,
                        document_id=document_id,
                        confidence=rel.confidence,
                    )
                    total_relationships += 1

            active_embedding_model = get_settings().embedding_model
            chunks_to_embed = [
                c for c in chunks if c.get("embedding_model") != active_embedding_model
            ]
            if chunks_to_embed:
                vectors = await self._get_embeddings().aembed_documents(
                    [c["text"] for c in chunks_to_embed]
                )
                await self._doc_repo.set_chunk_embeddings(
                    session,
                    [
                        {"chunk_id": chunk["id"], "embedding": vec}
                        for chunk, vec in zip(chunks_to_embed, vectors, strict=True)
                    ],
                    embedding_model=active_embedding_model,
                )

            await self._doc_repo.update_status(
                session, document_id, DocumentStatus.COMPLETED.value
            )
            logger.info(
                "Document %s completed: %d chunks, %d entity mentions, %d relationships",
                document_id,
                len(chunks),
                total_entities,
                total_relationships,
            )
            return DocumentExtractionResponse(
                document_id=document_id,
                status=DocumentStatus.COMPLETED,
                chunks_processed=len(chunks),
                entities_extracted=total_entities,
                relationships_extracted=total_relationships,
            )
        except Exception as exc:
            logger.exception("Graph extraction failed for document %s", document_id)
            await self._doc_repo.update_status(
                session,
                document_id,
                DocumentStatus.FAILED.value,
                error_message=str(exc),
            )
            raise
