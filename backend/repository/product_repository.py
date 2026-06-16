"""Repository layer = the ONLY place that knows data lives in a JSON file.

Everything here is about reading/writing storage. There are no business rules
and no knowledge of HTTP. If you later switch to PostgreSQL, you rewrite *only*
this file — the service and API layers stay untouched. That's the whole point
of separating layers.
"""

import json
from pathlib import Path

# Path to our "database". Resolved relative to this file so it works no matter
# which directory you run the app from.
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "products.json"


def _read_all() -> list[dict]:
    """Load the entire JSON file into a Python list of dicts."""
    with open(DB_PATH, "r") as f:
        return json.load(f)


def _write_all(products: list[dict]) -> None:
    """Overwrite the whole file with the given list. indent=2 keeps it readable."""
    with open(DB_PATH, "w") as f:
        json.dump(products, f, indent=2)


def get_all() -> list[dict]:
    return _read_all()


def get_by_id(product_id: int) -> dict | None:
    """Return the product with this id, or None if it doesn't exist."""
    for product in _read_all():
        if product["id"] == product_id:
            return product
    return None


def add(product: dict) -> dict:
    """Append a new product and persist. Assumes id is already set."""
    products = _read_all()
    products.append(product)
    _write_all(products)
    return product


def update(product_id: int, data: dict) -> dict | None:
    """Replace the fields of an existing product. Returns None if not found."""
    products = _read_all()
    for i, product in enumerate(products):
        if product["id"] == product_id:
            updated = {**data, "id": product_id}  # keep the original id
            products[i] = updated
            _write_all(products)
            return updated
    return None


def delete(product_id: int) -> bool:
    """Remove a product. Returns True if something was deleted, else False."""
    products = _read_all()
    remaining = [p for p in products if p["id"] != product_id]
    if len(remaining) == len(products):
        return False  # nothing matched
    _write_all(remaining)
    return True


def next_id() -> int:
    """Compute the next id = (highest existing id) + 1. Starts at 1 if empty."""
    products = _read_all()
    if not products:
        return 1
    return max(p["id"] for p in products) + 1
