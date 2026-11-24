from uuid import NAMESPACE_URL, uuid5

from qdrant_client import models

from app.rag.embeddings.hf_embeddings import HFEmbeddingProvider
from app.rag.ingestion.document_builder import DocumentBuilder
from app.rag.ingestion.ingestion_pipeline import RAGIngestionPipeline
from app.rag.vectorstore.qdrant_store import QdrantStore


def test_qdrant_integration():
    embeddings = HFEmbeddingProvider()
    store = QdrantStore()

    pipeline = RAGIngestionPipeline(
        document_builder=DocumentBuilder(),
        embeddings=embeddings,
        vector_store=store,
    )

    summary_json = {
        "summary": (
            "A person was observed near the main gate "
            "and a truck entered the property."
        ),
        "suggested_status": "REVIEW",
        "risk_level": "medium",
        "events": [
            {
                "event_type": "vehicle_entry",
                "description": "Truck entered the main gate.",
                "track_ids": [2],
                "start_offset_ms": 5000,
                "end_offset_ms": 12000,
            }
        ],
        "recommendations": [
            "Review the vehicle entry footage."
        ],
    }

    metadata = {
        "window_id": "integration-test-001",
        "run_id": "integration-run",
        "camera_id": "dock-camera-01",
        "status": "REVIEW",
        "object_classes": ["person", "truck"],
        "window_start_utc": "2026-11-25T10:00:00+00:00",
        "window_end_utc": "2026-11-25T10:02:00+00:00",
        "video_start_offset_ms": 0,
        "video_end_offset_ms": 120000,
        "is_partial": True,
    }

    result = pipeline.run(
        summary_json=summary_json,
        metadata=metadata,
    )

    print("Ingestion:", result)

    document_id = result["document_id"]

    # Retrieve exactly the point that was inserted.
    points = store.client.retrieve(
        collection_name=store.collection_name,
        ids=[document_id],
        with_payload=True,
        with_vectors=False,
    )

    assert len(points) == 1

    payload = points[0].payload

    assert payload["object_classes"] == ["person", "truck"]
    assert payload["status"] == "REVIEW"
    assert payload["event_date_utc"] == "2026-11-25"
    assert payload["summary_json"] == summary_json

    # Verify a combined metadata filter:
    # truck + camera + recording time.
    filtered, _ = store.client.scroll(
        collection_name=store.collection_name,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="object_classes",
                    match=models.MatchValue(value="truck"),
                ),
                models.FieldCondition(
                    key="camera_id",
                    match=models.MatchValue(
                        value="dock-camera-01"
                    ),
                ),
                models.FieldCondition(
                    key="window_start_ms",
                    range=models.Range(
                        lt=1795604400000,
                    ),
                ),
                models.FieldCondition(
                    key="window_end_ms",
                    range=models.Range(
                        gt=1795600800000,
                    ),
                ),
            ]
        ),
        with_payload=True,
        with_vectors=False,
    )

    assert any(
        str(point.id) == document_id
        for point in filtered
    )

    print("Qdrant persistence verified.")
    print("Combined metadata filter verified.")
    print("Stored document ID:", document_id)


