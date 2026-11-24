
from fastapi import APIRouter, HTTPException

from app.storage.qdrant_client import get_qdrant_client


router = APIRouter(
    prefix="/health",
    tags=["Health"],
)


@router.get("")
def health_check():
    """Check whether FastAPI is running."""

    return {
        "status": "healthy",
        "service": "Drone Security Analyst",
    }


@router.get("/qdrant")
def qdrant_health_check():
    """Check whether Qdrant can respond to a request."""

    try:
        client = get_qdrant_client()

        # Make a real network request to Qdrant.
        result = client.get_collections()

        return {
            "status": "connected",
            "database": "qdrant",
            "collections": [
                collection.name
                for collection in result.collections
            ],
        }

    except Exception:
        # Do not expose internal database errors to API callers.
        raise HTTPException(
            status_code=503,
            detail="Qdrant is unavailable",
        ) from None
