"""
main.py - FastAPI Application Entry Point

This is the starting point of the chatbot application.
It creates the FastAPI app instance, mounts the static assets directory, and includes the API routes.

TO RUN THE SERVER
─────────────────
    uvicorn app.main:app --reload

Then open your browser at:
    http://127.0.0.1:8000        ← Chat UI
    http://127.0.0.1:8000/docs   ← Swagger UI (interactive docs)
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app.api import router
from app.config import logger

# ---------------------------------------------------------------------------
# Path to the HTML template & static directories
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"

# ---------------------------------------------------------------------------
# Create the FastAPI Application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Simple AI Chatbot API",
        description=(
    "An enhanced, beginner-friendly chatbot backend built with *FastAPI* and "
    "the *Ollama* LLM API with *TinyLlama*."
   
    ),
 version="2.0.0",
)

# ---------------------------------------------------------------------------
# Mount Static Files
# ---------------------------------------------------------------------------
# Binds the URL prefix '/static' to the physical directory 'app/static/' on disk.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# ---------------------------------------------------------------------------
# Include the API Router
# ---------------------------------------------------------------------------
app.include_router(router)

logger.info("Simple AI Chatbot API is ready ")


# ---------------------------------------------------------------------------
# Health Check Endpoint
# ---------------------------------------------------------------------------
@app.get(
    "/health",
    summary="Health Check",
    description="Returns a simple status to confirm the API is running.",
)
async def health_check() -> dict[str, str]:
    """Return a simple health status."""
    return {"status": "ok"}