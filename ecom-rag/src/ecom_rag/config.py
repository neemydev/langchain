"""Application settings, loaded from environment / `ecom-rag/.env`."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# ecom-rag/  (config.py is at ecom-rag/src/ecom_rag/config.py → parents[2])
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # datastores
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/ecommerce_agent"
    qdrant_url: str = "http://localhost:6333"

    # cohere
    cohere_api_key: str | None = None
    embedding_model: str = "embed-english-v3.0"
    rerank_model: str = "rerank-english-v3.0"

    # agent chat model — "provider:model"; default Cohere (uses COHERE_API_KEY).
    # Switch to Claude with chat_model="anthropic:claude-sonnet-4-6" + ANTHROPIC_API_KEY.
    chat_model: str = "cohere:command-a-03-2025"
    anthropic_api_key: str | None = None

    # qdrant collections
    products_collection: str = "products"
    policies_collection: str = "policies"

    # langsmith
    langsmith_api_key: str | None = None
    langsmith_tracing: bool = False
    langsmith_project: str = "ecom-rag"

    @property
    def catalog_json(self) -> Path:
        return DATA_DIR / "catalog.json"


@lru_cache
def get_settings() -> Settings:
    """Cached singleton so the .env is parsed once per process."""
    return Settings()
