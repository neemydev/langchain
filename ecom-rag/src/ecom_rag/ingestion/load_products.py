"""Load `data/catalog.json` into the Postgres `products` table (upsert by product_id).

No API key needed — this only writes structured data + the lexical `search_text`.
Embeddings are populated later by `index_embeddings.py`.

Run:  PYTHONPATH=src uv run python -m ecom_rag.ingestion.load_products
"""
from __future__ import annotations

import json

from sqlalchemy.dialects.postgresql import insert

from ecom_rag.config import get_settings
from ecom_rag.db.models import Product
from ecom_rag.db.session import SessionLocal, init_db

# fields we map straight from catalog.json → products columns
_DIRECT_FIELDS = (
    "product_id", "sku", "name", "brand", "category", "gender", "colors",
    "description", "tags", "product_url", "image_url", "source_url",
    "price", "currency", "in_stock", "stock_quantity", "rating",
)


def build_search_text(p: dict) -> str:
    """Denormalized lexical field for BM25 — what people type when searching."""
    parts = [
        p.get("name", ""),
        p.get("brand", ""),
        p.get("category", ""),
        p.get("description", ""),
        " ".join(p.get("colors") or []),
        " ".join(p.get("tags") or []),
    ]
    return " ".join(s for s in parts if s).strip()


def to_row(p: dict) -> dict:
    row = {k: p.get(k) for k in _DIRECT_FIELDS}
    row["colors"] = p.get("colors") or []
    row["tags"] = p.get("tags") or []
    row["search_text"] = build_search_text(p)
    return row


def load(catalog_path=None) -> int:
    settings = get_settings()
    path = catalog_path or settings.catalog_json
    products = json.loads(path.read_text(encoding="utf-8"))

    init_db()  # extensions + table + BM25/filter indexes (vector index built later)

    rows = [to_row(p) for p in products]
    update_cols = {c for c in _DIRECT_FIELDS if c != "product_id"} | {"search_text"}

    with SessionLocal() as session:
        stmt = insert(Product).values(rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=[Product.product_id],
            set_={c: getattr(stmt.excluded, c) for c in update_cols},
        )
        session.execute(stmt)
        session.commit()

    return len(rows)


def main() -> None:
    n = load()
    with SessionLocal() as session:
        from sqlalchemy import func, select
        total = session.scalar(select(func.count()).select_from(Product))
        cats = session.scalar(select(func.count(func.distinct(Product.category))))
        in_stock = session.scalar(
            select(func.count()).select_from(Product).where(Product.in_stock.is_(True))
        )
    print(f"upserted   : {n}")
    print(f"in products: {total}  | categories: {cats} | in_stock: {in_stock}")


if __name__ == "__main__":
    main()
