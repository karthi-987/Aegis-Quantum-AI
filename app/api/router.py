"""
Central API router — aggregates all v1 module routers under the /api/v1 prefix.
Each module is mounted with its own prefix and OpenAPI tags for clean Swagger grouping.
"""
from fastapi import APIRouter
from app.api.v1 import (
    health,
    datasets,
    preprocessing,
    training,
    prediction,
    quantum,
    experiments,
    reports,
    analytics,
    settings,
    system,
)

api_router = APIRouter()

# ── Health ─────────────────────────────────────────────────
api_router.include_router(
    health.router,
    tags=["Health"]
)

# ── Dataset Management ──────────────────────────────────────
api_router.include_router(
    datasets.router,
    prefix="/datasets",
    tags=["Datasets"]
)

# ── Preprocessing ───────────────────────────────────────────
api_router.include_router(
    preprocessing.router,
    prefix="/preprocessing",
    tags=["Preprocessing"]
)

# ── Training ────────────────────────────────────────────────
api_router.include_router(
    training.router,
    prefix="/training",
    tags=["Training"]
)

# ── Prediction ──────────────────────────────────────────────
api_router.include_router(
    prediction.router,
    prefix="/prediction",
    tags=["Prediction"]
)

# ── Quantum Computing ───────────────────────────────────────
api_router.include_router(
    quantum.router,
    prefix="/quantum",
    tags=["Quantum"]
)

# ── Experiments ─────────────────────────────────────────────
api_router.include_router(
    experiments.router,
    prefix="/experiments",
    tags=["Experiments"]
)

# ── Reports ─────────────────────────────────────────────────
api_router.include_router(
    reports.router,
    prefix="/reports",
    tags=["Reports"]
)

# ── Analytics ───────────────────────────────────────────────
api_router.include_router(
    analytics.router,
    prefix="/analytics",
    tags=["Analytics"]
)

# ── Settings ────────────────────────────────────────────────
api_router.include_router(
    settings.router,
    prefix="/settings",
    tags=["Settings"]
)

# ── System ─────────────────────────────────────────────────
api_router.include_router(
    system.router,
    prefix="/system",
    tags=["System"]
)

# ── CIC-IDS2017 Comparative Evaluation (Add-Only Extension) ─
try:
    from app.api.v1 import comparisons
    api_router.include_router(
        comparisons.router,
        prefix="/comparisons",
        tags=["Comparisons"]
    )
except Exception:
    pass

