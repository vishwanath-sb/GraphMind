"""FastAPI router for `/api/dashboard` analytics summary endpoints.

Queries Neo4j for document, entity, and relationship totals, entity type
distribution, recent uploads, and recent query logs. Exists to power the
overview Dashboard page with a single aggregated API call.
"""

from fastapi import APIRouter, Depends
from neo4j import AsyncSession

from app.database.neo4j import get_neo4j_session
from app.schemas.dashboard import DashboardSummaryResponse

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("", response_model=DashboardSummaryResponse)
async def get_dashboard_summary(
    session: AsyncSession = Depends(get_neo4j_session),
) -> DashboardSummaryResponse:
    counts_res = await session.run(
        """
        OPTIONAL MATCH (d:Document)
        WITH count(DISTINCT d) AS total_documents
        OPTIONAL MATCH (e:Entity)
        WITH total_documents, count(DISTINCT e) AS total_entities
        OPTIONAL MATCH (:Entity)-[r]->(:Entity)
        RETURN total_documents, total_entities, count(DISTINCT r) AS total_relationships
        """
    )
    counts = await counts_res.single()

    dist_res = await session.run(
        """
        MATCH (e:Entity)
        RETURN e.entity_type AS entity_type, count(e) AS count
        ORDER BY count DESC
        """
    )
    distribution = [
        {"entity_type": r["entity_type"], "count": r["count"]}
        async for r in dist_res
        if r["entity_type"]
    ]

    uploads_res = await session.run(
        """
        MATCH (d:Document)
        RETURN d {
            .id,
            .filename,
            .status,
            .chunk_count,
            created_at: toString(d.created_at)
        } AS doc
        ORDER BY d.created_at DESC
        LIMIT 5
        """
    )
    recent_uploads = [r["doc"] async for r in uploads_res]

    questions_res = await session.run(
        """
        MATCH (q:QueryLog)
        RETURN q {
            .id,
            .question,
            .answer_preview,
            created_at: toString(q.created_at)
        } AS item
        ORDER BY q.created_at DESC
        LIMIT 5
        """
    )
    recent_questions = [r["item"] async for r in questions_res]

    return DashboardSummaryResponse(
        total_documents=counts["total_documents"] if counts else 0,
        total_entities=counts["total_entities"] if counts else 0,
        total_relationships=counts["total_relationships"] if counts else 0,
        entity_distribution=distribution,
        recent_uploads=recent_uploads,
        recent_questions=recent_questions,
    )
