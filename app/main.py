"""
Aegis Quantum AI — FastAPI Application Entry Point.

Bootstraps the platform: middleware, exception handlers, lifespan events, CORS,
OpenAPI documentation, and all versioned API routes.
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.core.logging import logger
from app.core.exceptions import register_exception_handlers
from app.storage.manager import storage_manager
from app.api.router import api_router

settings = get_settings()


# ── Lifespan (startup / shutdown) ───────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan context manager.
    Handles startup initialisation and graceful shutdown cleanup.
    """
    # ── Startup ──────────────────────────────
    logger.info("=" * 60)
    logger.info(f"  Starting {settings.PROJECT_NAME} v{settings.VERSION}")
    logger.info(f"  Environment : {settings.ENVIRONMENT}")
    logger.info(f"  API Prefix  : {settings.API_V1_STR}")
    logger.info(f"  Debug Mode  : {settings.DEBUG}")
    logger.info("=" * 60)

    # Ensure all storage directories are initialised
    storage_manager.ensure_directories()
    logger.info("Storage directories verified and ready.")
    logger.info(f"  → datasets/raw/       : {storage_manager.raw_dir}")
    logger.info(f"  → datasets/metadata/  : {storage_manager.metadata_dir}")
    logger.info(f"  → datasets/processed/ : {storage_manager.processed_dir}")
    logger.info(f"  → datasets/temp/      : {storage_manager.temp_dir}")

    logger.info(f"{settings.PROJECT_NAME} is ready to serve requests.")

    yield  # ← Application runs here

    # ── Shutdown ─────────────────────────────
    logger.info(f"Shutting down {settings.PROJECT_NAME}. Goodbye!")


# ── Application Factory ─────────────────────────────────────────────────────

def create_application() -> FastAPI:
    """
    Factory function that creates and configures the FastAPI application instance.
    """
    application = FastAPI(
        title=settings.PROJECT_NAME,
        description=(
            "## Aegis Quantum AI — Enterprise Research Platform API\n\n"
            "This API powers the **Aegis Quantum AI** research platform, providing:\n\n"
            "- 📂 **Dataset Management** — Upload, validate, analyse, preview, and manage CSV datasets\n"
            "- 🔧 **Preprocessing** *(coming soon)* — Automated data cleaning and feature engineering\n"
            "- 🤖 **Training** *(coming soon)* — AI model training pipelines\n"
            "- 🎯 **Prediction** *(coming soon)* — Model inference and deployment\n"
            "- ⚛️  **Quantum** *(coming soon)* — Quantum computing circuit management\n"
            "- 🧪 **Experiments** *(coming soon)* — Research experiment tracking\n"
            "- 📊 **Reports & Analytics** *(coming soon)* — Automated report generation\n\n"
            "---\n"
            "**Version:** Research Edition v1.0  \n"
            "**Base URL:** `/api/v1`"
        ),
        version=settings.VERSION,
        openapi_url=f"{settings.API_V1_STR}/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        contact={
            "name": "Aegis Quantum AI Engineering Team",
            "email": "engineering@aegis-quantum.ai"
        },
        license_info={
            "name": "Proprietary",
            "url": "https://aegis-quantum.ai/license"
        },
        lifespan=lifespan
    )

    # ── CORS Middleware ──────────────────────────────────────
    cors_origins = settings.CORS_ORIGINS
    if isinstance(cors_origins, str):
        cors_origins = [cors_origins]

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"]
    )

    # ── Global Exception Handlers ────────────────────────────
    register_exception_handlers(application)

    # ── API Routes ───────────────────────────────────────────
    application.include_router(
        api_router,
        prefix=settings.API_V1_STR
    )

    # ── Root Redirect ────────────────────────────────────────
    @application.get("/", include_in_schema=False)
    async def root():
        return {
            "project": settings.PROJECT_NAME,
            "version": settings.VERSION,
            "environment": settings.ENVIRONMENT,
            "docs": "/docs",
            "health": f"{settings.API_V1_STR}/health",
            "api_prefix": settings.API_V1_STR
        }

    return application


app = create_application()
