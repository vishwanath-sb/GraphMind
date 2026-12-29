"""Application configuration loaded from environment variables and `.env`.

Defines the typed `Settings` model and cached `get_settings()` accessor for
Neo4j credentials, CORS origins, upload/chunking limits, hybrid retrieval
parameters, and LLM/embedding provider settings. Exists to centralize and
validate runtime configuration in one place.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application settings loaded from the root .env file."""

    app_name: str = "GraphMind"
    app_env: str = "development"
    backend_cors_origins: str = "http://localhost:5173"
    max_upload_size_mb: int = 20
    upload_dir: str = str(ROOT_DIR / "backend" / "uploads")
    chunk_size: int = 1000
    chunk_overlap: int = 150
    vector_similarity_threshold: float = 0.0
    hybrid_rrf_k: int = 60

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str

    llm_provider: str = "gemini"
    llm_model: str = "gemini-2.5-flash"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    google_api_key: str = ""
    gemini_api_key: str = ""
    openai_api_key: str = ""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origins_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.backend_cors_origins.split(",")
            if origin.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance so .env is parsed once."""
    return Settings()
