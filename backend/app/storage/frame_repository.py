
from uuid import NAMESPACE_URL, uuid5, UUID

from qdrant_client import QdrantClient, models

from app.schemas.observations import FrameObservation
from app.storage.collections import FRAME_COLLECTION


def make_frame_point_id(
    run_id: UUID,
    camera_id: str,
    frame_id: int,
) -> str:
    """
    Create a stable UUID for a processed frame.

    The same run, camera and frame always produce
    the same point ID, preventing retry duplicates.
    """

    key = f"{run_id}:{camera_id}:{frame_id}"

    return str(uuid5(NAMESPACE_URL, key))


class FrameRepository:
    """
    Storage operations for frame observations.
    """

    def __init__(self, client: QdrantClient):
        self.client = client

    def save(self, frame: FrameObservation) -> None:
        """
        Insert or replace a frame observation.
        """

        point_id = make_frame_point_id(
            run_id=frame.run_id,
            camera_id=frame.camera_id,
            frame_id=frame.frame_id,
        )

        # Convert Pydantic UUIDs and datetimes into
        # values that Qdrant can store as JSON.
        payload = frame.model_dump(mode="json")

        # Denormalized fields support filtering
        # without searching inside nested detections.
        payload["class_names"] = sorted({
            detection.class_name
            for detection in frame.detections
        })

        payload["zone_ids"] = sorted({
            detection.zone_id
            for detection in frame.detections
            if detection.zone_id is not None
        })

        payload["track_ids"] = sorted({
            detection.track_id
            for detection in frame.detections
            if detection.track_id is not None
        })

        point = models.PointStruct(
            id=point_id,
            vector={},
            payload=payload,
        )

        self.client.upsert(
            collection_name=FRAME_COLLECTION,
            points=[point],
            wait=True,
        )

    def get(
        self,
        run_id: UUID,
        camera_id: str,
        frame_id: int,
    ) -> FrameObservation | None:
        """
        Retrieve a frame by its deterministic point ID.

        Returns None when the frame does not exist.
        """

        point_id = make_frame_point_id(
            run_id=run_id,
            camera_id=camera_id,
            frame_id=frame_id,
        )

        points = self.client.retrieve(
            collection_name=FRAME_COLLECTION,
            ids=[point_id],
            with_payload=True,
            with_vectors=False,
        )

        if not points:
            return None

        return FrameObservation.model_validate(
            points[0].payload
        )
