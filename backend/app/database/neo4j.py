"""Neo4j async driver lifecycle management and FastAPI session dependency.

Wraps the single shared `AsyncDriver` pool (`neo4j_client`) and provides
`get_neo4j_session()` for per-request sessions. Exists to safely reuse pooled
database connections and guarantee clean session disposal.
"""

import logging
from collections.abc import AsyncGenerator

from neo4j import AsyncDriver, AsyncGraphDatabase, AsyncSession

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class Neo4jClient:
    """Manages a single AsyncDriver connection pool for the application lifecycle."""

    def __init__(self) -> None:
        self._driver: AsyncDriver | None = None

    async def connect(self) -> None:
        if self._driver is not None:
            return

        settings = get_settings()
        self._driver = AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
        await self._driver.verify_connectivity()
        logger.info("Connected to Neo4j at %s", settings.neo4j_uri)

    async def close(self) -> None:
        if self._driver is not None:
            await self._driver.close()
            self._driver = None
            logger.info("Closed Neo4j driver")

    async def verify_connectivity(self) -> bool:
        if self._driver is None:
            return False
        try:
            await self._driver.verify_connectivity()
            return True
        except Exception as exc:
            logger.warning("Neo4j connectivity check failed: %s", exc)
            return False

    @property
    def driver(self) -> AsyncDriver:
        if self._driver is None:
            raise RuntimeError("Neo4j driver is not initialized. Call connect() first.")
        return self._driver


neo4j_client = Neo4jClient()


async def get_neo4j_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency that yields an AsyncSession and closes it after the request."""
    async with neo4j_client.driver.session() as session:
        yield session
