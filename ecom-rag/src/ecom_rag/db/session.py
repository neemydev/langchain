"""Engine, session factory, and schema/index initialization."""
from __future__ import annotations

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from ecom_rag.config import get_settings
from ecom_rag.db.models import Base

_settings = get_settings()

engine = create_engine(_settings.database_url, pool_pre_ping=True, future=True)
SessionLocal = sessionmaker(bind=engine, class_=Session, expire_on_commit=False)

# pg_search BM25 + pgvector HNSW need raw DDL (not expressible via ORM create_all).
_BM25_INDEX = """
CREATE INDEX IF NOT EXISTS products_bm25
ON products USING bm25 (product_id, name, brand, category, search_text)
WITH (key_field='product_id');
"""
_HNSW_INDEX = """
CREATE INDEX IF NOT EXISTS products_embedding_hnsw
ON products USING hnsw (embedding vector_cosine_ops);
"""
# B-tree indexes for the structured filters used in hybrid search
_FILTER_INDEXES = [
    "CREATE INDEX IF NOT EXISTS products_category_idx ON products (category);",
    "CREATE INDEX IF NOT EXISTS products_brand_idx ON products (brand);",
    "CREATE INDEX IF NOT EXISTS products_price_idx ON products (price);",
    "CREATE INDEX IF NOT EXISTS products_in_stock_idx ON products (in_stock);",
]


def init_db(create_vector_index: bool = False) -> None:
    """Create extensions, tables, and indexes.

    The HNSW index is skipped by default because the `embedding` column is empty
    until the Cohere indexing step runs — create it there (or pass True) once
    vectors exist, so the index build isn't wasted on NULLs.
    """
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_search;"))
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))

    Base.metadata.create_all(engine)

    with engine.begin() as conn:
        conn.execute(text(_BM25_INDEX))
        for stmt in _FILTER_INDEXES:
            conn.execute(text(stmt))
        if create_vector_index:
            conn.execute(text(_HNSW_INDEX))


def create_vector_index() -> None:
    """Build the HNSW index — call after embeddings are populated."""
    with engine.begin() as conn:
        conn.execute(text(_HNSW_INDEX))
