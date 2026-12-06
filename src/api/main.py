"""FastAPI application entry point (routes & static PT-BR UI implemented in Phase 4)."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.config import PROJECT_ROOT

app = FastAPI(
    title="Leitor de Hidrômetros — Condomínio Laguna & Mare",
    version="0.1.0",
)

WEB_DIR = PROJECT_ROOT / "src" / "web"
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/health")
def health() -> dict[str, str]:
    """Basic health check endpoint."""
    return {"status": "ok"}
