from datetime import datetime, timezone
from uuid import uuid4

from qdrant_client import models

from app.schemas.observations import Detection, FrameObservation
from app.storage.collections import (
    FRAME_COLLECTION,
    initialize_collections,
)
from app.storage.frame_repository import (
    FrameRepository,
    make_frame_point_id,
)
from app.storage.qdrant_client import get_qdrant_client


def test_frame_save_and_retrieve():
    """
    Integration test against the running Qdrant server.

    Only the test point is deleted afterwards.
    """
    client = get_qdrant_client()
    initialize_collections(client)

    repository = FrameRepository(client)

    run_id = uuid4()
    now = datetime.now(timezone.utc)

    frame = FrameObservation(
        run_id=run_id,
        camera_id="test_camera",
        frame_id=1,
        source_frame_number=1,
        event_time_utc=now,
        event_time_ms=int(now.timestamp() * 1000),
        video_offset_ms=0,
        processed_at_utc=now,
        image_width=640,
        image_height=480,
        detections=[
            Detection(
                class_id=0,
                class_name="person",
                confidence=0.93,
                bbox_xyxy=(100, 100, 200, 400),
                track_id=7,
                zone_id="main_gate",
            )
        ],
        source_mode="simulation",
    )

    point_id = make_frame_point_id(
        run_id=run_id,
        camera_id=frame.camera_id,
        frame_id=frame.frame_id,
    )

    try:
        # Saving the same frame twice must not create duplicates.
        repository.save(frame)
        repository.save(frame)

        saved = repository.get(
            run_id=run_id,
            camera_id="test_camera",
            frame_id=1,
        )

        assert saved is not None
        assert saved.frame_id == 1
        assert saved.detections[0].class_name == "person"
        assert saved.detections[0].track_id == 7

        points = client.retrieve(
            collection_name=FRAME_COLLECTION,
            ids=[point_id],
        )

        assert len(points) == 1

    finally:
        # Remove only this test's point.
        client.delete(
            collection_name=FRAME_COLLECTION,
            points_selector=models.PointIdsList(
                points=[point_id]
            ),
            wait=True,
        )
