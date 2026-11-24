from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.main import app
from app.api.routes import health


client = TestClient(app)

#It's a pytest fixture that lets us temporarily replace functions or values during a test
def test_qdrant_health_check(monkeypatch):
    # Simulate a Qdrant client responding successfully.
    mock_client = MagicMock()

    collection = MagicMock()
    collection.name = "frame_observations"

    mock_client.get_collections.return_value.collections = [
        collection
    ]

    # Replace the real client with our simulated client.
    monkeypatch.setattr(
        health,
        "get_qdrant_client",
        lambda: mock_client,
    )

    response = client.get("/health/qdrant")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "connected"
    assert data["database"] == "qdrant"
    assert data["collections"] == ["frame_observations"]
