"""Populate the dense `embedding` column with Cohere, then build the HNSW index.

Requires COHERE_API_KEY in `ecom-rag/.env`.
Run:  PYTHONPATH=src uv run python -m ecom_rag.ingestion.index_embeddings
"""
from __future__ import annotations

import sys

from sqlalchemy import select

from ecom_rag.config import get_settings
from ecom_rag.db.models import Product
from ecom_rag.db.session import SessionLocal, create_vector_index

BATCH = 96  # Cohere v3 embed batch limit


def embed_doc_text(p: Product) -> str:
    """Natural-language doc string for semantic embedding (richer than keywords)."""
    bits = [p.name or ""]
    if p.description:
        bits.append(p.description)
    meta = []
    if p.category:
        meta.append(p.category)
    if p.colors:
        meta.append(", ".join(p.colors))
    if p.tags:
        meta.append(", ".join(p.tags))
    if meta:
        bits.append("(" + " | ".join(meta) + ")")
    return ". ".join(bits)


def run(only_missing: bool = True) -> int:
    settings = get_settings()
    if not settings.cohere_api_key:
        sys.exit("COHERE_API_KEY is not set in ecom-rag/.env — add it and re-run.")

    from langchain_cohere import CohereEmbeddings

    embeddings = CohereEmbeddings(
        model=settings.embedding_model,
        cohere_api_key=settings.cohere_api_key,
    )

    with SessionLocal() as session:
        stmt = select(Product)
        if only_missing:
            stmt = stmt.where(Product.embedding.is_(None))
        products = list(session.scalars(stmt))
        if not products:
            print("nothing to embed (all products already have vectors).")
            return 0

        done = 0
        for i in range(0, len(products), BATCH):
            chunk = products[i : i + BATCH]
            vectors = embeddings.embed_documents([embed_doc_text(p) for p in chunk])
            for p, vec in zip(chunk, vectors):
                p.embedding = vec
            session.commit()
            done += len(chunk)
            print(f"  embedded {done}/{len(products)}")

    print("building HNSW index…")
    create_vector_index()
    print("done.")
    return done


if __name__ == "__main__":
    run()
