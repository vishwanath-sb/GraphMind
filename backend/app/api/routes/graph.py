"""FastAPI router for `/api/graph` exploration and pathfinding endpoints.

Exposes filtered graph data, entity details with provenance, neighbor
expansion, and shortest-path queries via `GraphRepository`. Exists to back the
interactive Graph Explorer UI and external graph queries.
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from neo4j import AsyncSession

from app.database.neo4j import get_neo4j_session
from app.repositories.graph_repository import GraphRepository
from app.schemas.graph import EntityDetailResponse, GraphDataResponse

router = APIRouter(prefix="/api/graph", tags=["Graph"])
graph_repo = GraphRepository()


@router.get("", response_model=GraphDataResponse)
async def get_graph(
    entity_type: str | None = Query(default=None),
    relationship_type: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=150, ge=1, le=500),
    session: AsyncSession = Depends(get_neo4j_session),
) -> GraphDataResponse:
    try:
        data = await graph_repo.get_filtered_graph(
            session,
            entity_type=entity_type,
            relationship_type=relationship_type,
            search=search,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return GraphDataResponse(**data)


@router.get("/entities/{entity_id}", response_model=EntityDetailResponse)
async def get_entity_detail(
    entity_id: str,
    session: AsyncSession = Depends(get_neo4j_session),
) -> EntityDetailResponse:
    detail = await graph_repo.get_entity_details(session, entity_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Entity '{entity_id}' not found.",
        )
    return EntityDetailResponse(**detail)


@router.get("/entities/{entity_id}/neighbors", response_model=GraphDataResponse)
async def get_entity_neighbors(
    entity_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    session: AsyncSession = Depends(get_neo4j_session),
) -> GraphDataResponse:
    data = await graph_repo.get_entity_neighbors(session, entity_id, limit=limit)
    return GraphDataResponse(nodes=data["nodes"], edges=data["edges"])


@router.get("/path", response_model=GraphDataResponse)
async def get_shortest_path(
    source_id: str = Query(...),
    target_id: str = Query(...),
    session: AsyncSession = Depends(get_neo4j_session),
) -> GraphDataResponse:
    data = await graph_repo.get_shortest_path(session, source_id, target_id)
    return GraphDataResponse(nodes=data["nodes"], edges=data["edges"])
