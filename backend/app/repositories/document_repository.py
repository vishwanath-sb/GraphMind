"""Data-access repository for `:Document` and `:Chunk` nodes in Neo4j.

Encapsulates Cypher queries for deduplication by SHA-256 hash, document/chunk
creation, status updates, cascading deletes with orphan entity cleanup,
embedding storage, and vector similarity search. Exists to isolate database
query logic from services.
"""

from typing import Any

from neo4j import AsyncSession


class DocumentRepository:
    """Repository for :Document and :Chunk persistence in Neo4j."""

    async def get_by_file_hash(
        self, session: AsyncSession, file_hash: str
    ) -> dict[str, Any] | None:
        query = """
        MATCH (d:Document {file_hash: $file_hash})
        RETURN d {
            .id,
            .filename,
            .file_size,
            .file_hash,
            .status,
            .chunk_count,
            .error_message,
            created_at: toString(d.created_at)
        } AS document
        LIMIT 1
        """
        result = await session.run(query, file_hash=file_hash)
        record = await result.single()
        return record["document"] if record else None

    async def create_document_with_chunks(
        self,
        session: AsyncSession,
        *,
        document_id: str,
        filename: str,
        file_size: int,
        file_hash: str,
        status: str,
        chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        query = """
        CREATE (d:Document {
            id: $document_id,
            filename: $filename,
            file_size: $file_size,
            file_hash: $file_hash,
            status: $status,
            chunk_count: size($chunks),
            error_message: null,
            created_at: datetime()
        })
        WITH d
        UNWIND $chunks AS chunk
        MERGE (c:Chunk {id: chunk.id})
        ON CREATE SET
            c.document_id = $document_id,
            c.chunk_index = chunk.chunk_index,
            c.text = chunk.text,
            c.char_start = chunk.char_start,
            c.char_end = chunk.char_end,
            c.page_number = chunk.page_number,
            c.created_at = datetime()
        MERGE (d)-[:HAS_CHUNK]->(c)
        WITH DISTINCT d
        RETURN d {
            .id,
            .filename,
            .file_size,
            .file_hash,
            .status,
            .chunk_count,
            .error_message,
            created_at: toString(d.created_at)
        } AS document
        """
        result = await session.run(
            query,
            document_id=document_id,
            filename=filename,
            file_size=file_size,
            file_hash=file_hash,
            status=status,
            chunks=chunks,
        )
        record = await result.single()
        return record["document"]

    async def list_documents(self, session: AsyncSession) -> list[dict[str, Any]]:
        query = """
        MATCH (d:Document)
        RETURN d {
            .id,
            .filename,
            .file_size,
            .file_hash,
            .status,
            .chunk_count,
            .error_message,
            created_at: toString(d.created_at)
        } AS document
        ORDER BY d.created_at DESC
        """
        result = await session.run(query)
        return [record["document"] async for record in result]

    async def get_document(
        self, session: AsyncSession, document_id: str
    ) -> dict[str, Any] | None:
        query = """
        MATCH (d:Document {id: $document_id})
        RETURN d {
            .id,
            .filename,
            .file_size,
            .file_hash,
            .status,
            .chunk_count,
            .error_message,
            created_at: toString(d.created_at)
        } AS document
        """
        result = await session.run(query, document_id=document_id)
        record = await result.single()
        return record["document"] if record else None

    async def get_document_chunks(
        self, session: AsyncSession, document_id: str
    ) -> list[dict[str, Any]]:
        query = """
        MATCH (d:Document {id: $document_id})-[:HAS_CHUNK]->(c:Chunk)
        RETURN c {
            .id,
            .document_id,
            .chunk_index,
            .text,
            .char_start,
            .char_end,
            .page_number,
            .embedding_model
        } AS chunk
        ORDER BY c.chunk_index ASC
        """
        result = await session.run(query, document_id=document_id)
        return [record["chunk"] async for record in result]

    async def update_status(
        self,
        session: AsyncSession,
        document_id: str,
        status: str,
        error_message: str | None = None,
    ) -> None:
        query = """
        MATCH (d:Document {id: $document_id})
        SET d.status = $status,
            d.error_message = $error_message,
            d.updated_at = datetime()
        """
        await session.run(
            query,
            document_id=document_id,
            status=status,
            error_message=error_message,
        )

    async def delete_document(
        self, session: AsyncSession, document_id: str
    ) -> bool:
        query = """
        MATCH (d:Document {id: $document_id})
        OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
        OPTIONAL MATCH (:Entity)-[r {document_id: $document_id}]->(:Entity)
        DELETE r
        WITH d, collect(DISTINCT c) AS chunks
        FOREACH (chunk IN chunks | DETACH DELETE chunk)
        DETACH DELETE d
        WITH count(d) AS deleted_count
        MATCH (orphan:Entity)
        WHERE NOT (orphan)<-[:MENTIONS]-()
        DETACH DELETE orphan
        RETURN deleted_count
        """
        result = await session.run(query, document_id=document_id)
        record = await result.single()
        return bool(record and record["deleted_count"] > 0)

    async def set_chunk_embeddings(
        self,
        session: AsyncSession,
        items: list[dict[str, Any]],
        embedding_model: str = "",
    ) -> None:
        if not items:
            return
        query = """
        UNWIND $items AS item
        MATCH (c:Chunk {id: item.chunk_id})
        CALL db.create.setNodeVectorProperty(c, 'embedding', item.embedding)
        SET c.embedding_model = $embedding_model,
            c.embedded_at = datetime()
        """
        await session.run(query, items=items, embedding_model=embedding_model)

    async def vector_search_chunks(
        self,
        session: AsyncSession,
        query_embedding: list[float],
        top_k: int = 5,
        similarity_threshold: float = 0.0,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        cleaned_doc_ids = [d for d in (document_ids or []) if d]
        fetch_k = top_k * 4 if cleaned_doc_ids else top_k

        query = """
        CALL db.index.vector.queryNodes('chunk_embedding_idx', $fetch_k, $embedding)
        YIELD node AS c, score
        WHERE score >= $similarity_threshold
        MATCH (d:Document)-[:HAS_CHUNK]->(c)
        WHERE size($document_ids) = 0 OR d.id IN $document_ids
        RETURN {
            chunk_id: c.id,
            document_id: d.id,
            filename: d.filename,
            chunk_index: c.chunk_index,
            page_number: c.page_number,
            text: c.text,
            score: score
        } AS result
        ORDER BY result.score DESC
        LIMIT $top_k
        """
        res = await session.run(
            query,
            fetch_k=fetch_k,
            top_k=top_k,
            embedding=query_embedding,
            similarity_threshold=similarity_threshold,
            document_ids=cleaned_doc_ids,
        )
        return [record["result"] async for record in res]
