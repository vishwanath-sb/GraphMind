"""FastAPI application entry point and lifecycle manager.

Creates the GraphMind API app, configures CORS, registers feature routers,
exposes the /health endpoint, and manages Neo4j connection/schema startup and
shutdown. Exists as the single composition root for the backend server.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.chat import router as chat_router
from app.api.routes.dashboard import router as dashboard_router
from app.api.routes.documents import router as documents_router
from app.api.routes.graph import router as graph_router
from app.core.config import get_settings
from app.database.neo4j import neo4j_client
from app.database.schema import init_neo4j_schema

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage startup and shutdown resources."""
    settings = get_settings()
    logger.info("Starting %s in %s mode", settings.app_name, settings.app_env)
    try:
        await neo4j_client.connect()
        await init_neo4j_schema(neo4j_client.driver)
    except Exception as exc:
        logger.error("Could not connect to Neo4j on startup: %s", exc)
    yield
    await neo4j_client.close()
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="AI-Powered Knowledge Graph from Documents",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(documents_router)
    app.include_router(graph_router)
    app.include_router(chat_router)
    app.include_router(dashboard_router)

    @app.get("/health", tags=["Health"])
    async def health_check() -> dict[str, str]:
        neo4j_ok = await neo4j_client.verify_connectivity()
        return {
            "status": "ok" if neo4j_ok else "degraded",
            "app": settings.app_name,
            "environment": settings.app_env,
            "neo4j": "connected" if neo4j_ok else "disconnected",
        }

    return app


app = create_app()
