"""Agent tools — the retriever exposed to the LLM via LangChain's @tool.

- `search_products` → tiers 1&2: hybrid discovery (BM25 ⊕ dense, RRF, reranked).
- `lookup_product`  → exact tier: fetch by product_id or SKU (not search).
"""
from __future__ import annotations

from langchain_core.tools import tool

from ecom_rag.retrieval.product_search import (
    ProductFilters,
    lookup_product as _lookup_product,
    search_products as _search_products,
)


def _format(p: dict) -> str:
    price = f"${p['price']}" if p.get("price") is not None else "price n/a"
    stock = "in stock" if p.get("in_stock") else "out of stock"
    rating = f"{p['rating']}★" if p.get("rating") is not None else ""
    parts = [
        f"[{p['product_id']}] {p['name']}",
        f"{p.get('brand') or '—'} · {p.get('category') or '—'}",
        f"{price} · {stock}{' · ' + rating if rating else ''}",
    ]
    return " | ".join(parts)


@tool
def search_products(
    query: str,
    category: str | None = None,
    brand: str | None = None,
    min_price: float | None = None,
    max_price: float | None = None,
    in_stock_only: bool = False,
    limit: int = 6,
) -> str:
    """Search the store's product catalog for items matching a shopper's request.

    Use this for any product discovery — by description, use-case, style, brand, or
    model ("waterproof hiking boots", "a warm jacket for winter", "Merrell Moab").
    Combines keyword (BM25) and semantic search, then reranks for relevance.

    Args:
        query: What the shopper is looking for, in natural language.
        category: Optional exact category filter (e.g. "Boots", "Jackets").
        brand: Optional brand filter (e.g. "Merrell").
        min_price: Optional minimum price (USD).
        max_price: Optional maximum price (USD).
        in_stock_only: If true, only return items currently in stock.
        limit: Max number of products to return (default 6).
    """
    filters = ProductFilters(
        category=category, brand=brand, min_price=min_price,
        max_price=max_price, in_stock=True if in_stock_only else None,
    )
    results = _search_products(query, filters, limit=limit)
    if not results:
        return "No matching products found."
    lines = [_format(p) for p in results]
    return f"Found {len(results)} products ({results[0]['_search_mode']}):\n" + "\n".join(lines)


@tool
def lookup_product(product_id: str | None = None, sku: str | None = None) -> str:
    """Look up one specific product by its exact product_id or SKU.

    Use this when the shopper references an exact identifier (e.g. "tell me about
    product 297896" or a SKU) — NOT for general search.

    Args:
        product_id: The exact product id.
        sku: The exact SKU.
    """
    p = _lookup_product(product_id=product_id, sku=sku)
    if not p:
        return "No product found with that id/SKU."
    extra = f"\n{p.get('description') or ''}".rstrip()
    return _format(p) + extra


TOOLS = [search_products, lookup_product]
