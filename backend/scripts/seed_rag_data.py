
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from app.rag.embeddings.hf_embeddings import HFEmbeddingProvider
from app.rag.ingestion.document_builder import DocumentBuilder
from app.rag.ingestion.ingestion_pipeline import RAGIngestionPipeline
from app.rag.vectorstore.qdrant_store import QdrantStore


IST = ZoneInfo("Asia/Kolkata")

TEST_RECORDS = [
    {
        "id": "001",
        "day": 24,
        "hour": 10,
        "objects": ["truck"],
        "status": "REVIEW",
        "risk": "medium",
        "summary": "A truck stopped near the restricted main gate.",
        "event_type": "vehicle_stopped",
        "description": "Truck remained near the restricted gate.",
    },
    {
        "id": "002",
        "day": 24,
        "hour": 11,
        "objects": ["person"],
        "status": "ALERT",
        "risk": "high",
        "summary": "A person remained near the main gate for several minutes.",
        "event_type": "person_loitering",
        "description": "Person tracked near the entrance.",
    },
    {
        "id": "003",
        "day": 24,
        "hour": 14,
        "objects": ["car"],
        "status": "NORMAL",
        "risk": "low",
        "summary": "A car entered the visitor parking area normally.",
        "event_type": "vehicle_entry",
        "description": "Car entered visitor parking.",
    },
    {
        "id": "004",
        "day": 25,
        "hour": 10,
        "objects": ["truck"],
        "status": "NORMAL",
        "risk": "low",
        "summary": "A truck entered the loading area without unusual activity.",
        "event_type": "vehicle_entry",
        "description": "Normal delivery truck entry.",
    },
    {
        "id": "005",
        "day": 25,
        "hour": 11,
        "objects": ["person", "truck"],
        "status": "REVIEW",
        "risk": "medium",
        "summary": "A person stood beside a stationary truck near the warehouse.",
        "event_type": "person_near_vehicle",
        "description": "Person observed beside parked truck.",
    },
    {
        "id": "006",
        "day": 25,
        "hour": 20,
        "objects": ["person"],
        "status": "ALERT",
        "risk": "high",
        "summary": "A person was detected near a restricted drone dock at night.",
        "event_type": "restricted_zone_presence",
        "description": "Person appeared inside the restricted dock area.",
    },
]


def main():
    embeddings = HFEmbeddingProvider()

    store = QdrantStore(
        collection_name="drone_security_rag_test"
    )

    pipeline = RAGIngestionPipeline(
        document_builder=DocumentBuilder(),
        embeddings=embeddings,
        vector_store=store,
    )

    for record in TEST_RECORDS:
        start = datetime(
            2026, 11, record["day"],
            record["hour"], 0,
            tzinfo=IST,
        )
        end = start + timedelta(minutes=5)

        summary_json = {
            "summary": record["summary"],
            "suggested_status": record["status"],
            "risk_level": record["risk"],
            "events": [
                {
                    "event_type": record["event_type"],
                    "description": record["description"],
                    "track_ids": [1],
                    "start_offset_ms": 0,
                    "end_offset_ms": 60000,
                }
            ],
            "recommendations": [
                "Review the footage if necessary."
            ],
        }

        metadata = {
            "window_id": f"seed-window-{record['id']}",
            "run_id": "synthetic-test-run",
            "camera_id": "dock-camera-01",
            "status": record["status"],
            "object_classes": record["objects"],
            "window_start_utc": (
                start.isoformat()
            ),
            "window_end_utc": (
                end.isoformat()
            ),
            "video_start_offset_ms": 0,
            "video_end_offset_ms": 300000,
            "is_partial": False,
        }

        result = pipeline.run(
            summary_json=summary_json,
            metadata=metadata,
        )

        print(
            f"Saved {record['id']}: "
            f"{result['document_id']}"
        )

    print("\nAll six test summaries inserted.")


if __name__ == "__main__":
    main()
