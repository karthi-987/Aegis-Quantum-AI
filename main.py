"""
Root entry point for Aegis Quantum AI.

Run the server with:
    uvicorn main:app --reload
    uvicorn app.main:app --reload
"""
from app.main import app  # noqa: F401 — re-exported for uvicorn
