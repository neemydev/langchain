"""Application entrypoint — wires the layers into a runnable FastAPI app.

Run it with:
    uv run uvicorn backend.main:app --reload

Then open http://localhost:8000/docs for an interactive UI to try every
endpoint (FastAPI generates it for free from your routes + Pydantic models).
"""

from fastapi import FastAPI

from backend.api.products import router as products_router

app = FastAPI(title="Products API", description="A tiny CRUD backend for learning.")

# Plug the products routes into the app.
app.include_router(products_router)


@app.get("/")
def root():
    """A friendly landing route so http://localhost:8000 isn't a 404."""
    return {"message": "Products API. Visit /docs to try it out."}
