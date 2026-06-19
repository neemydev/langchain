"""SQLAlchemy ORM models. ParadeDB = one store for structured + BM25 + dense vectors."""
from __future__ import annotations

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, DateTime, Integer, Numeric, String, Text, func
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Cohere embed-english-v3.0 → 1024 dims
EMBEDDING_DIM = 1024


class Base(DeclarativeBase):
    pass


class Product(Base):
    __tablename__ = "products"

    product_id: Mapped[str] = mapped_column(String, primary_key=True)
    sku: Mapped[str | None] = mapped_column(String, unique=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    brand: Mapped[str | None] = mapped_column(String)
    category: Mapped[str | None] = mapped_column(String)
    gender: Mapped[str | None] = mapped_column(String)
    colors: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    description: Mapped[str | None] = mapped_column(Text)
    tags: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)

    product_url: Mapped[str | None] = mapped_column(String)
    image_url: Mapped[str | None] = mapped_column(String)
    source_url: Mapped[str | None] = mapped_column(String)  # stale ref — not shown to users

    price: Mapped[float | None] = mapped_column(Numeric(10, 2))
    currency: Mapped[str] = mapped_column(String, default="USD")
    in_stock: Mapped[bool] = mapped_column(Boolean, default=True)
    stock_quantity: Mapped[int] = mapped_column(Integer, default=0)
    rating: Mapped[float | None] = mapped_column(Numeric(2, 1))

    # denormalized lexical field for the BM25 index (name + brand + category + desc + tags + colors)
    search_text: Mapped[str | None] = mapped_column(Text)
    # dense semantic vector (populated by the indexing step; nullable until embedded)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Product {self.product_id} {self.name!r} {self.category}>"
