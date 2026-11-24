
from app.rag.ingestion.document_builder import DocumentBuilder
from app.rag.ingestion.ingestion_pipeline import RAGIngestionPipeline


class FakeEmbeddings:
    def embed(self, text):
        assert "person" in text.lower()
        return [0.1, 0.2, 0.3]


class FakeVectorStore:
    def __init__(self):
        self.saved = []

    def upsert(self, text, vector, payload):
        self.saved.append({
            "text": text,
            "vector": vector,
            "payload": payload,
        })
        return "test-document-id"


def test_ingestion_and_metadata():
    store = FakeVectorStore()

    pipeline = RAGIngestionPipeline(
        document_builder=DocumentBuilder(),
        embeddings=FakeEmbeddings(),
        vector_store=store,
    )

    summary_json = {
        "summary": "A person appeared near the gate.",
        "suggested_status": "REVIEW",
        "risk_level": "medium",
        "events": [
            {
                "event_type": "person_activity",
                "description": "Person seen at gate.",
                "track_ids": [1],
                "start_offset_ms": 1000,
                "end_offset_ms": 5000,
            }
        ],
        "recommendations": ["Review the recording."],
    }

    metadata = {
        "window_id": "window-001",
        "run_id": "run-001",
        "camera_id": "dock-camera-01",
        "status": "REVIEW",
        "object_classes": ["person"],
        "window_start_utc": "2026-11-25T10:00:00+00:00",
        "window_end_utc": "2026-11-25T10:02:00+00:00",
        "video_start_offset_ms": 0,
        "video_end_offset_ms": 120000,
        "is_partial": True,
    }

    result = pipeline.run(summary_json, metadata)

    assert result["status"] == "saved"
    assert len(store.saved) == 1

    payload = store.saved[0]["payload"]

    assert payload["event_date_utc"] == "2026-11-25"
    assert payload["object_classes"] == ["person"]
    assert payload["event_types"] == ["person_activity"]
    assert payload["track_ids"] == [1]
    assert payload["status"] == "REVIEW"
    assert payload["window_start_ms"] < payload["window_end_ms"]
    assert payload["summary_json"] == summary_json
