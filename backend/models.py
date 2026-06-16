"""Pydantic models = the shape of our data.

FastAPI uses these to (1) validate incoming JSON and (2) document the API.
If a request body doesn't match, FastAPI auto-returns a 422 error — you never
write that check yourself.
"""

from pydantic import BaseModel, Field


class ProductCreate(BaseModel):
    """What the client must send to create/update a product (no id — we assign it)."""

    name: str = Field(..., min_length=1, examples=["Mechanical Keyboard"])
    price: float = Field(..., ge=0, examples=[89.99])
    stock: int = Field(..., ge=0, examples=[12])


class Product(ProductCreate):
    """A full product as stored in the db — ProductCreate plus the id."""
    id: int
