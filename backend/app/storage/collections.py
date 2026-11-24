from qdrant_client import QdrantClient, models

from app.core.config import settings

FRAME_COLLECTION = "frame_observations"
EVENT_COLLECTION = "security_events"
SUMMARY_COLLECTION = settings.QDRANT_COLLECTION


def ensure_payload_index(
    client: QdrantClient,
    collection_name: str,
    field_name: str,
    field_schema: models.PayloadSchemaType,
) -> None:
    """
    Create a missing payload index without recreating
    an existing one.
    """

    info = client.get_collection(collection_name)

    if field_name in info.payload_schema:
        return

    client.create_payload_index(
        collection_name=collection_name,
        field_name=field_name,
        field_schema=field_schema,
        wait=True,
    )


def initialize_collections(client: QdrantClient) -> None:
    """
    Initialize Qdrant collections and search indexes.

    Safe to call repeatedly: existing collections
    and indexes are preserved.
    """

    # Frames and events do not need semantic embeddings.
    for name in (FRAME_COLLECTION, EVENT_COLLECTION):
        if not client.collection_exists(name):
            client.create_collection(
                collection_name=name,
                vectors_config={},
                on_disk_payload=True,
            )

    # Summaries will have semantic vectors for RAG.
    if not client.collection_exists(SUMMARY_COLLECTION):
        client.create_collection(
            collection_name=SUMMARY_COLLECTION,
            vectors_config=models.VectorParams(
                size=settings.EMBEDDING_DIMENSION,
                distance=models.Distance.COSINE,
            ),
            on_disk_payload=True,
        )

    # Verify the expected vector dimension even if
    # someone already created this collection.
    summary_info = client.get_collection(SUMMARY_COLLECTION)
    vector_config = summary_info.config.params.vectors

    if (
        not isinstance(vector_config, models.VectorParams)
        or vector_config.size != settings.EMBEDDING_DIMENSION
        or vector_config.distance != models.Distance.COSINE
    ):
        raise ValueError(
            "Summary collection vector configuration does "
            "not match the configured embedding model."
        )

    # Fields we'll filter frequently during retrieval.
    indexes = {
        FRAME_COLLECTION: {
            "run_id": models.PayloadSchemaType.KEYWORD,
            "camera_id": models.PayloadSchemaType.KEYWORD,
            "frame_id": models.PayloadSchemaType.INTEGER,
            "event_time_ms": models.PayloadSchemaType.INTEGER,
            "class_names": models.PayloadSchemaType.KEYWORD,
            "zone_ids": models.PayloadSchemaType.KEYWORD,
        },
        EVENT_COLLECTION: {
            "run_id": models.PayloadSchemaType.KEYWORD,
            "event_type": models.PayloadSchemaType.KEYWORD,
            "severity": models.PayloadSchemaType.KEYWORD,
            "zone_id": models.PayloadSchemaType.KEYWORD,
        },
        SUMMARY_COLLECTION: {
            "run_id": models.PayloadSchemaType.KEYWORD,
            "camera_id": models.PayloadSchemaType.KEYWORD,
            "window_start_ms": models.PayloadSchemaType.INTEGER,
            "window_end_ms": models.PayloadSchemaType.INTEGER,
            "zones": models.PayloadSchemaType.KEYWORD,
            "status": models.PayloadSchemaType.KEYWORD,
            "object_classes": models.PayloadSchemaType.KEYWORD,
        },
    }

    for collection_name, fields in indexes.items():
        for field_name, field_type in fields.items():
            ensure_payload_index(
                client=client,
                collection_name=collection_name,
                field_name=field_name,
                field_schema=field_type,
            )
