"""API layer = the HTTP boundary.

This is the ONLY layer that knows about HTTP: URLs, status codes, request
bodies. Each route does three things:
  1. receive validated input (FastAPI + Pydantic do the validating)
  2. call the service layer
  3. shape the response (or turn a service exception into an HTTP error)

An APIRouter is just a group of related routes that we plug into the main app.
"""

from fastapi import APIRouter, HTTPException

from backend.models import Product, ProductCreate
from backend.services import product_service as service
from backend.services.product_service import ProductNotFound

# prefix=/products means every route below starts with /products.
router = APIRouter(prefix="/products", tags=["products"])


@router.get("", response_model=list[Product])
def list_products():
    """GET /products — return every product."""
    return service.list_products()


@router.get("/{product_id}", response_model=Product)
def get_product(product_id: int):
    """GET /products/{id} — one product, or 404."""
    try:
        return service.get_product(product_id)
    except ProductNotFound as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("", response_model=Product, status_code=201)
def create_product(payload: ProductCreate):
    """POST /products — create. Body is validated against ProductCreate.

    Returns 201 Created with the new product (including its assigned id).
    """
    return service.create_product(payload.model_dump())


@router.put("/{product_id}", response_model=Product)
def update_product(product_id: int, payload: ProductCreate):
    """PUT /products/{id} — replace a product's fields, or 404."""
    try:
        return service.update_product(product_id, payload.model_dump())
    except ProductNotFound as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.delete("/{product_id}", status_code=204)
def delete_product(product_id: int):
    """DELETE /products/{id} — remove it, or 404. 204 = success, no body."""
    try:
        service.delete_product(product_id)
    except ProductNotFound as e:
        raise HTTPException(status_code=404, detail=str(e))
