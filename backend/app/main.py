from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.api.routes.health import router as health_router


def create_app() -> FastAPI:
    """
    Application factory.

    Creates and configures the FastAPI application.
    """

    app = FastAPI(
        title=settings.APP_NAME,
        description="AI-powered drone security monitoring system",
        version="0.1.0"
    )

    # Allow the React frontend to communicate with FastAPI.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Content-Type", "Authorization"]
    )

    # Register application routes.
    app.include_router(health_router)

    return app


app = create_app()
