"""Service layer = business logic.

It sits between the API (HTTP) and the repository (storage). It doesn't know
about requests/responses, and it doesn't know data is in a JSON file — it just
calls the repository. Here we decide things like "assign the next id on create"
and "raise NotFound when an id doesn't exist".

We raise a plain custom exception (ProductNotFound) instead of an HTTP error,
so this layer stays independent of FastAPI. The API layer translates it into
a 404.
"""

from backend.repository import product_repository as repo


class ProductNotFound(Exception):
    """Raised when an operation targets a product id that doesn't exist."""

    def __init__(self, product_id: int):
        self.product_id = product_id
        super().__init__(f"Product {product_id} not found")


def list_products() -> list[dict]:
    return repo.get_all()


def get_product(product_id: int) -> dict:
    product = repo.get_by_id(product_id)
    if product is None:
        raise ProductNotFound(product_id)
    return product


def create_product(data: dict) -> dict:
    """Assign a fresh id, then persist."""
    new_product = {"id": repo.next_id(), **data}
    return repo.add(new_product)


def update_product(product_id: int, data: dict) -> dict:
    updated = repo.update(product_id, data)
    if updated is None:
        raise ProductNotFound(product_id)
    return updated


def delete_product(product_id: int) -> None:
    if not repo.delete(product_id):
        raise ProductNotFound(product_id)
