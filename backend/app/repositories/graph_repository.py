"""Data-access repository for `:Entity` nodes and relationships in Neo4j.

Provides safe relationship-type validation (preventing Cypher injection) and
parameterized queries for entity upserts, relationships, chunk mentions,
filtered graph views, provenance details, neighbor expansion, shortest paths,
and multi-hop GraphRAG fact lookup. Exists to keep Cypher isolated from business logic.
"""

import re
from typing import Any

from neo4j import AsyncSession

REL_TYPE_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


def validate_relationship_type(rel_type: str) -> str:
    """Validate relationship type before interpolating into Cypher.

    Cypher does not allow parameterized relationship types, so we normalize and
    strictly validate against uppercase identifier characters to prevent Cypher injection.
    """
    normalized = rel_type.strip().upper().replace(" ", "_").replace("-", "_")
    if not REL_TYPE_PATTERN.match(normalized):
        raise ValueError(
            f"Invalid relationship type '{rel_type}'. Must match ^[A-Z][A-Z0-9_]*$."
        )
    return normalized


class GraphRepository:
    """Repository for parameterized Neo4j entity and relationship operations."""

    async def upsert_entity(
        self,
        session: AsyncSession,
        *,
        entity_id: str,
        name: str,
        normalized_name: str,
        entity_type: str,
        description: str = "",
    ) -> dict[str, Any]:
        query = """
        MERGE (e:Entity {id: $entity_id})
        ON CREATE SET
            e.name = $name,
            e.normalized_name = $normalized_name,
            e.entity_type = $entity_type,
            e.description = $description,
            e.created_at = datetime()
        ON MATCH SET
            e.name = COALESCE(e.name, $name),
            e.description = CASE
                WHEN size($description) > size(COALESCE(e.description, '')) THEN $description
                ELSE e.description
            END,
            e.updated_at = datetime()
        RETURN e {
            .id,
            .name,
            .normalized_name,
            .entity_type,
            .description
        } AS entity
        """
        result = await session.run(
            query,
            entity_id=entity_id,
            name=name,
            normalized_name=normalized_name,
            entity_type=entity_type,
            description=description,
        )
        record = await result.single()
        return record["entity"]

    async def create_relationship(
        self,
        session: AsyncSession,
        *,
        source_id: str,
        target_id: str,
        rel_type: str,
        evidence: str = "",
        document_id: str = "",
        confidence: float = 1.0,
    ) -> dict[str, Any] | None:
        safe_rel_type = validate_relationship_type(rel_type)
        query = f"""
        MATCH (src:Entity {{id: $source_id}})
        MATCH (tgt:Entity {{id: $target_id}})
        MERGE (src)-[r:{safe_rel_type} {{document_id: $document_id}}]->(tgt)
        ON CREATE SET
            r.evidence = $evidence,
            r.confidence = $confidence,
            r.created_at = datetime()
        ON MATCH SET
            r.evidence = COALESCE($evidence, r.evidence),
            r.confidence = $confidence
        RETURN {{
            source_id: src.id,
            target_id: tgt.id,
            type: type(r),
            evidence: r.evidence,
            document_id: r.document_id,
            confidence: r.confidence
        }} AS relationship
        """
        result = await session.run(
            query,
            source_id=source_id,
            target_id=target_id,
            evidence=evidence,
            document_id=document_id,
            confidence=confidence,
        )
        record = await result.single()
        return record["relationship"] if record else None

    async def get_entity_by_id(
        self, session: AsyncSession, entity_id: str
    ) -> dict[str, Any] | None:
        query = """
        MATCH (e:Entity {id: $entity_id})
        RETURN e {
            .id,
            .name,
            .normalized_name,
            .entity_type,
            .description
        } AS entity
        """
        result = await session.run(query, entity_id=entity_id)
        record = await result.single()
        return record["entity"] if record else None

    async def get_graph_overview(
        self, session: AsyncSession, limit: int = 100
    ) -> dict[str, list[dict[str, Any]]]:
        nodes_query = """
        MATCH (e:Entity)
        RETURN e {
            .id,
            .name,
            .normalized_name,
            .entity_type,
            .description
        } AS entity
        LIMIT $limit
        """
        edges_query = """
        MATCH (src:Entity)-[r]->(tgt:Entity)
        RETURN {
            source_id: src.id,
            target_id: tgt.id,
            type: type(r),
            evidence: r.evidence,
            document_id: r.document_id,
            confidence: r.confidence
        } AS relationship
        LIMIT $limit
        """
        nodes_res = await session.run(nodes_query, limit=limit)
        nodes = [record["entity"] async for record in nodes_res]

        edges_res = await session.run(edges_query, limit=limit)
        edges = [record["relationship"] async for record in edges_res]

        return {"nodes": nodes, "relationships": edges}

    async def delete_entity(self, session: AsyncSession, entity_id: str) -> bool:
        query = """
        MATCH (e:Entity {id: $entity_id})
        DETACH DELETE e
        RETURN count(e) AS deleted_count
        """
        result = await session.run(query, entity_id=entity_id)
        record = await result.single()
        return bool(record and record["deleted_count"] > 0)

    async def link_chunk_mentions_entity(
        self,
        session: AsyncSession,
        *,
        chunk_id: str,
        entity_id: str,
        evidence: str,
    ) -> None:
        query = """
        MATCH (c:Chunk {id: $chunk_id})
        MATCH (e:Entity {id: $entity_id})
        MERGE (c)-[m:MENTIONS]->(e)
        ON CREATE SET m.evidence = $evidence
        """
        await session.run(
            query,
            chunk_id=chunk_id,
            entity_id=entity_id,
            evidence=evidence,
        )

    async def get_filtered_graph(
        self,
        session: AsyncSession,
        *,
        entity_type: str | None = None,
        relationship_type: str | None = None,
        search: str | None = None,
        limit: int = 150,
    ) -> dict[str, Any]:
        safe_rel_type = (
            validate_relationship_type(relationship_type)
            if relationship_type
            else None
        )

        nodes_query = """
        MATCH (e:Entity)
        WHERE ($entity_type IS NULL OR e.entity_type = $entity_type)
          AND ($search IS NULL OR toLower(e.name) CONTAINS toLower($search))
        RETURN e {
            .id,
            .name,
            .normalized_name,
            .entity_type,
            .description
        } AS entity
        ORDER BY e.name ASC
        LIMIT $limit
        """
        nodes_res = await session.run(
            nodes_query,
            entity_type=entity_type or None,
            search=search or None,
            limit=limit,
        )
        nodes = [record["entity"] async for record in nodes_res]
        node_ids = [n["id"] for n in nodes]

        edges: list[dict[str, Any]] = []
        if node_ids:
            edges_query = """
            MATCH (src:Entity)-[r]->(tgt:Entity)
            WHERE src.id IN $node_ids
              AND tgt.id IN $node_ids
              AND ($rel_type IS NULL OR type(r) = $rel_type)
            RETURN {
                id: src.id + '--' + type(r) + '--' + tgt.id + '--' + coalesce(r.document_id, ''),
                source_id: src.id,
                target_id: tgt.id,
                type: type(r),
                evidence: coalesce(r.evidence, ''),
                document_id: coalesce(r.document_id, ''),
                confidence: coalesce(r.confidence, 1.0)
            } AS edge
            LIMIT $limit
            """
            edges_res = await session.run(
                edges_query,
                node_ids=node_ids,
                rel_type=safe_rel_type,
                limit=limit * 2,
            )
            edges = [record["edge"] async for record in edges_res]

        meta_query = """
        OPTIONAL MATCH (e:Entity)
        WITH collect(DISTINCT e.entity_type) AS entity_types
        OPTIONAL MATCH (:Entity)-[r]->(:Entity)
        RETURN entity_types, collect(DISTINCT type(r)) AS relationship_types
        """
        meta_res = await session.run(meta_query)
        meta_rec = await meta_res.single()
        entity_types = sorted(t for t in (meta_rec["entity_types"] if meta_rec else []) if t)
        rel_types = sorted(t for t in (meta_rec["relationship_types"] if meta_rec else []) if t)

        return {
            "nodes": nodes,
            "edges": edges,
            "entity_types": entity_types,
            "relationship_types": rel_types,
        }

    async def get_entity_details(
        self, session: AsyncSession, entity_id: str
    ) -> dict[str, Any] | None:
        entity = await self.get_entity_by_id(session, entity_id)
        if entity is None:
            return None

        prov_query = """
        MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk)-[m:MENTIONS]->(e:Entity {id: $entity_id})
        RETURN {
            document_id: d.id,
            filename: d.filename,
            chunk_id: c.id,
            chunk_index: c.chunk_index,
            evidence: coalesce(m.evidence, '')
        } AS provenance
        ORDER BY d.filename ASC, c.chunk_index ASC
        """
        prov_res = await session.run(prov_query, entity_id=entity_id)
        provenance = [record["provenance"] async for record in prov_res]

        neighbors_data = await self.get_entity_neighbors(session, entity_id)
        return {
            "entity": entity,
            "provenance": provenance,
            "neighbors": neighbors_data["nodes"],
            "edges": neighbors_data["edges"],
        }

    async def get_entity_neighbors(
        self, session: AsyncSession, entity_id: str, limit: int = 50
    ) -> dict[str, list[dict[str, Any]]]:
        query = """
        MATCH (e:Entity {id: $entity_id})-[r]-(n:Entity)
        WITH startNode(r) AS src, endNode(r) AS tgt, r, n
        RETURN DISTINCT
            n {
                .id,
                .name,
                .normalized_name,
                .entity_type,
                .description
            } AS neighbor,
            {
                id: src.id + '--' + type(r) + '--' + tgt.id + '--' + coalesce(r.document_id, ''),
                source_id: src.id,
                target_id: tgt.id,
                type: type(r),
                evidence: coalesce(r.evidence, ''),
                document_id: coalesce(r.document_id, ''),
                confidence: coalesce(r.confidence, 1.0)
            } AS edge
        LIMIT $limit
        """
        res = await session.run(query, entity_id=entity_id, limit=limit)
        nodes_by_id: dict[str, dict[str, Any]] = {}
        edges_by_id: dict[str, dict[str, Any]] = {}
        async for record in res:
            n = record["neighbor"]
            edge = record["edge"]
            nodes_by_id[n["id"]] = n
            edges_by_id[edge["id"]] = edge
        return {
            "nodes": list(nodes_by_id.values()),
            "edges": list(edges_by_id.values()),
        }

    async def get_shortest_path(
        self, session: AsyncSession, source_id: str, target_id: str
    ) -> dict[str, list[dict[str, Any]]]:
        query = """
        MATCH (a:Entity {id: $source_id}), (b:Entity {id: $target_id})
        MATCH path = shortestPath((a)-[*..5]-(b))
        WHERE ALL(n IN nodes(path) WHERE n:Entity)
        RETURN
            [n IN nodes(path) | n {
                .id,
                .name,
                .normalized_name,
                .entity_type,
                .description
            }] AS nodes,
            [r IN relationships(path) | {
                id: startNode(r).id + '--' + type(r) + '--' + endNode(r).id + '--' + coalesce(r.document_id, ''),
                source_id: startNode(r).id,
                target_id: endNode(r).id,
                type: type(r),
                evidence: coalesce(r.evidence, ''),
                document_id: coalesce(r.document_id, ''),
                confidence: coalesce(r.confidence, 1.0)
            }] AS edges
        """
        res = await session.run(query, source_id=source_id, target_id=target_id)
        record = await res.single()
        if not record:
            return {"nodes": [], "edges": []}
        return {"nodes": record["nodes"], "edges": record["edges"]}

    async def find_entities_and_facts_by_terms(
        self,
        session: AsyncSession,
        terms: list[str],
        limit: int = 25,
        max_hops: int = 2,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        cleaned_terms = [t.strip().lower() for t in terms if t.strip()]
        if not cleaned_terms:
            return []

        hops = 1 if max_hops <= 1 else 2
        cleaned_doc_ids = [d for d in (document_ids or []) if d]

        query = f"""
        MATCH (e:Entity)
        WHERE ANY(term IN $terms WHERE e.normalized_name CONTAINS term OR term CONTAINS e.normalized_name)
        MATCH path = (e)-[*1..{hops}]-(n:Entity)
        WHERE ALL(node IN nodes(path) WHERE node:Entity)
        WITH relationships(path) AS rels
        UNWIND range(0, size(rels) - 1) AS idx
        WITH rels[idx] AS r, idx + 1 AS hop_distance
        WHERE size($document_ids) = 0 OR r.document_id IN $document_ids
        OPTIONAL MATCH (d:Document {{id: r.document_id}})
        WITH startNode(r) AS src, endNode(r) AS tgt, r, d, min(hop_distance) AS hop_distance
        RETURN DISTINCT {{
            source: src.name,
            relationship: type(r),
            target: tgt.name,
            evidence: coalesce(r.evidence, ''),
            document_id: coalesce(r.document_id, ''),
            filename: coalesce(d.filename, ''),
            hop_distance: hop_distance
        }} AS fact
        ORDER BY fact.hop_distance ASC
        LIMIT $limit
        """
        res = await session.run(
            query,
            terms=cleaned_terms,
            document_ids=cleaned_doc_ids,
            limit=limit,
        )
        return [record["fact"] async for record in res]

    async def get_overview_facts(
        self,
        session: AsyncSession,
        limit: int = 25,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return representative graph facts when a question has no specific entity terms."""
        cleaned_doc_ids = [d for d in (document_ids or []) if d]
        query = """
        MATCH (src:Entity)-[r]->(tgt:Entity)
        WHERE size($document_ids) = 0 OR r.document_id IN $document_ids
        OPTIONAL MATCH (d:Document {id: r.document_id})
        RETURN {
            source: src.name,
            relationship: type(r),
            target: tgt.name,
            evidence: coalesce(r.evidence, ''),
            document_id: coalesce(r.document_id, ''),
            filename: coalesce(d.filename, ''),
            hop_distance: 1
        } AS fact
        LIMIT $limit
        """
        res = await session.run(query, document_ids=cleaned_doc_ids, limit=limit)
        return [record["fact"] async for record in res]
