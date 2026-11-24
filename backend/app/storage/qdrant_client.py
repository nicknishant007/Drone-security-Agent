
from functools import lru_cache

from qdrant_client import QdrantClient

from app.core.config import settings


@lru_cache(maxsize=1) #We don't want to construct a new client wrapper every time some service needs Qdrant
def get_qdrant_client() -> QdrantClient:
    """
    Create and reuse a Qdrant client.

    The client communicates with the Qdrant server
    through its HTTP API.
    """

    client = QdrantClient(
        url=settings.QDRANT_URL,
        timeout=5, ##HTTP request timeout in 5 seconds
        prefer_grpc=False, #We want to use HTTP API instead of gRPC
    )

    return client
