"""Entrypoint — `uvicorn app:app` (run from the ecom-rag/ dir with PYTHONPATH=src)."""
from ecom_rag.web.server import app

__all__ = ["app"]
