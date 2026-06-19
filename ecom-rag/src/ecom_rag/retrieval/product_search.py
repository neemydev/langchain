"""Hybrid product search over ParadeDB: BM25 (pg_search) ⊕ dense (pgvector), fused with RRF,
then reranked (Cohere) — the full Retrieval Quality Layer.

Stages:  filter (SQL) → over-fetch BM25 + dense → RRF fuse → rerank → top-N.

- BM25 always runs (lexical: brand/model names, exact tokens).
- Dense runs when a Cohere key is set AND products have embeddings; else BM25-only.
- Rerank runs when a Cohere key is set; else the fused order is kept.
- Structured filters apply inside BOTH sides as plain SQL on real columns.

CLI:  PYTHONPATH=src uv run python -m ecom_rag.retrieval.product_search "waterproof boots" --max-price 200
"""
from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import text

from ecom_rag.config import get_settings
from ecom_rag.db.session import SessionLocal

RRF_K = 60          # standard Reciprocal Rank Fusion constant
CANDIDATES = 30     # over-fetch per side before fusion
RERANK_POOL = 25    # max candidates handed to the reranker

_DISPLAY_COLS = (
    "product_id, name, brand, category, price, in_stock, stock_quantity, "
    "rating, product_url, image_url, description"
)


@dataclass
class ProductFilters:
    category: str | None = None
    brand: str | None = None
    min_price: float | None = None
    max_price: float | None = None
    in_stock: bool | None = None

    def sql(self) -> tuple[str, dict]:
        conds, params = [], {}
        if self.category:
            conds.append("category ILIKE :category")
            params["category"] = self.category
        if self.brand:
            conds.append("brand ILIKE :brand")
            params["brand"] = self.brand
        if self.min_price is not None:
            conds.append("price >= :min_price")
            params["min_price"] = self.min_price
        if self.max_price is not None:
            conds.append("price <= :max_price")
            params["max_price"] = self.max_price
        if self.in_stock is not None:
            conds.append("in_stock = :in_stock")
            params["in_stock"] = self.in_stock
        clause = (" AND " + " AND ".join(conds)) if conds else ""
        return clause, params


def _bm25_ids(session, query: str, filters: ProductFilters, limit: int) -> list[str]:
    clause, params = filters.sql()
    params |= {"q": query, "limit": limit}
    sql = text(
        f"SELECT product_id FROM products "
        f"WHERE search_text @@@ :q{clause} "
        f"ORDER BY paradedb.score(product_id) DESC LIMIT :limit"
    )
    return [r[0] for r in session.execute(sql, params)]


def _dense_ids(session, query_vec: list[float], filters: ProductFilters, limit: int) -> list[str]:
    clause, params = filters.sql()
    params |= {"qvec": "[" + ",".join(f"{x:.7f}" for x in query_vec) + "]", "limit": limit}
    sql = text(
        f"SELECT product_id FROM products "
        f"WHERE embedding IS NOT NULL{clause} "
        f"ORDER BY embedding <=> CAST(:qvec AS vector) LIMIT :limit"
    )
    return [r[0] for r in session.execute(sql, params)]


def _rrf(*ranked_lists: list[str]) -> list[str]:
    """Fuse ranked id lists by Reciprocal Rank Fusion; returns ids best-first."""
    scores: dict[str, float] = {}
    for ids in ranked_lists:
        for rank, pid in enumerate(ids):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (RRF_K + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def _fetch(session, ids: list[str]) -> dict[str, dict]:
    rows = session.execute(
        text(f"SELECT {_DISPLAY_COLS} FROM products WHERE product_id = ANY(:ids)"),
        {"ids": ids},
    ).mappings()
    return {r["product_id"]: dict(r) for r in rows}


def _embed_query(query: str) -> list[float] | None:
    settings = get_settings()
    if not settings.cohere_api_key:
        return None
    from langchain_cohere import CohereEmbeddings

    embeddings = CohereEmbeddings(
        model=settings.embedding_model, cohere_api_key=settings.cohere_api_key
    )
    return embeddings.embed_query(query)


def _rerank(query: str, ids: list[str], rows: dict[str, dict], top_n: int) -> list[str]:
    """Cohere cross-encoder rerank over (name + description); returns top_n ids best-first."""
    settings = get_settings()
    from langchain_cohere import CohereRerank

    reranker = CohereRerank(model=settings.rerank_model, cohere_api_key=settings.cohere_api_key)
    docs = [f"{rows[i]['name']}. {rows[i].get('description') or ''}" for i in ids]
    ranked = reranker.rerank(documents=docs, query=query, top_n=min(top_n, len(docs)))
    return [ids[r["index"]] for r in ranked]


def search_products(
    query: str,
    filters: ProductFilters | None = None,
    limit: int = 8,
    rerank: bool = True,
) -> list[dict]:
    """Return up to `limit` products best-first: BM25 ⊕ dense (RRF) → rerank."""
    filters = filters or ProductFilters()
    settings = get_settings()

    with SessionLocal() as session:
        bm25 = _bm25_ids(session, query, filters, CANDIDATES)
        query_vec = _embed_query(query)
        dense = _dense_ids(session, query_vec, filters, CANDIDATES) if query_vec else []

        fused = _rrf(bm25, dense) if dense else bm25
        if not fused:
            return []

        cand_ids = fused[:RERANK_POOL]
        rows = _fetch(session, cand_ids)

        if rerank and settings.cohere_api_key and len(cand_ids) > 1:
            ordered = _rerank(query, cand_ids, rows, top_n=limit)
            mode = "hybrid+rerank" if dense else "BM25+rerank"
        else:
            ordered = cand_ids[:limit]
            mode = "hybrid" if dense else "BM25-only"

    return [{**rows[i], "_search_mode": mode} for i in ordered if i in rows]


def lookup_product(product_id: str | None = None, sku: str | None = None) -> dict | None:
    """Exact fetch by product_id or sku (tier-1: not search)."""
    if not (product_id or sku):
        return None
    field, val = ("product_id", product_id) if product_id else ("sku", sku)
    with SessionLocal() as session:
        rows = _fetch_one(session, field, val)
    return rows


def _fetch_one(session, field: str, val: str) -> dict | None:
    row = session.execute(
        text(f"SELECT {_DISPLAY_COLS} FROM products WHERE {field} = :val"),
        {"val": val},
    ).mappings().first()
    return dict(row) if row else None


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--category")
    ap.add_argument("--brand")
    ap.add_argument("--min-price", type=float)
    ap.add_argument("--max-price", type=float)
    ap.add_argument("--in-stock", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--limit", type=int, default=8)
    a = ap.parse_args()

    f = ProductFilters(
        category=a.category, brand=a.brand, min_price=a.min_price,
        max_price=a.max_price, in_stock=True if a.in_stock else None,
    )
    results = search_products(a.query, f, a.limit, rerank=not a.no_rerank)
    if not results:
        print("no matches")
        return
    print(f"[{results[0]['_search_mode']}] {len(results)} results for {a.query!r}")
    for i, r in enumerate(results, 1):
        price = f"${r['price']}" if r["price"] is not None else "n/a"
        print(f" {i:>2}. {r['name'][:58]:<58} {r['category'] or '':<13} {price:>8}  {'✓' if r['in_stock'] else '✗'}")


if __name__ == "__main__":
    main()
