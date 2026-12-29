"""Idempotent Neo4j schema initialization for constraints and indexes.

Creates uniqueness constraints on Document, Chunk, and Entity IDs, lookup
indexes for deduplication/filtering, and the cosine vector index for chunk
embeddings. Exists so a fresh database is ready for graph and vector queries
automatically on backend startup.
"""

import logging

from neo4j import AsyncDriver

from app.core.config import get_settings

logger = logging.getLogger(__name__)

SCHEMA_STATEMENTS = [
    # Uniqueness constraints (automatically create backing indexes in Neo4j)
    "CREATE CONSTRAINT document_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
    "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
    "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE",
    # Lookup indexes for fast filtering, deduplication, and search
    "CREATE INDEX document_hash_idx IF NOT EXISTS FOR (d:Document) ON (d.file_hash)",
    "CREATE INDEX entity_normalized_name_idx IF NOT EXISTS FOR (e:Entity) ON (e.normalized_name)",
    "CREATE INDEX entity_type_idx IF NOT EXISTS FOR (e:Entity) ON (e.entity_type)",
]


async def init_neo4j_schema(driver: AsyncDriver) -> None:
    """Create Neo4j uniqueness constraints, lookup indexes, and vector index idempotently."""
    dims = get_settings().embedding_dimensions
    vector_index_stmt = f"""
    CREATE VECTOR INDEX chunk_embedding_idx IF NOT EXISTS
    FOR (c:Chunk) ON (c.embedding)
    OPTIONS {{indexConfig: {{
        `vector.dimensions`: {int(dims)},
        `vector.similarity_function`: 'cosine'
    }}}}
    """

    async with driver.session() as session:
        for statement in SCHEMA_STATEMENTS:
            await session.run(statement)
        await session.run(vector_index_stmt)
    logger.info(
        "Verified %d Neo4j schema constraints/indexes and vector index (%d dims)",
        len(SCHEMA_STATEMENTS),
        dims,
    )
