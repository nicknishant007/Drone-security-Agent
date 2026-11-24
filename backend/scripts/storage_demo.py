
from datetime import datetime, timezone
from uuid import uuid4

from app.schemas.observations import (
    Detection,
    FrameObservation,
    VLMDescription,
)
from app.schemas.telemetry import DroneTelemetry
from app.storage.collections import initialize_collections
from app.storage.frame_repository import FrameRepository
from app.storage.qdrant_client import get_qdrant_client


def main() -> None:
    client = get_qdrant_client()

    # Ensure our three Qdrant collections exist.
    initialize_collections(client)

    # One simulated video-processing session.
    run_id = uuid4()
    now = datetime.now(timezone.utc)

    # Simulated output from YOLO + ByteTrack.
    detection = Detection(
        class_id=0,
        class_name="person",
        confidence=0.95,
        bbox_xyxy=(100, 100, 200, 400),
        track_id=7,
        zone_id="main_gate",
    )

    # Simulated VLM description.
    vlm = VLMDescription(
        status="completed",
        description="A person is near the main gate.",
        model="mock-vlm",
        generated_at_utc=now,
    )

    telemetry = DroneTelemetry(
        timestamp_utc=now,
        altitude_m=0.0,
        battery_pct=85.0,
        speed_mps=0.0,
    )

    frame = FrameObservation(
        run_id=run_id,
        camera_id="gate_cam_01",
        frame_id=120,
        source_frame_number=360,
        event_time_utc=now,
        event_time_ms=int(now.timestamp() * 1000),
        video_offset_ms=120000,
        processed_at_utc=now,
        image_width=1280,
        image_height=720,
        detections=[detection],
        vlm=vlm,
        telemetry=telemetry,
        source_mode="simulation",
    )

    repository = FrameRepository(client)

    # Step 1: Save the observation to Qdrant.
    repository.save(frame)
    print("Frame saved successfully.")

    # Step 2: Retrieve the same observation.
    saved_frame = repository.get(
        run_id=run_id,
        camera_id="gate_cam_01",
        frame_id=120,
    )

    if saved_frame is None:
        raise RuntimeError("Saved frame was not found")

    # Step 3: Print the retrieved metadata.
    print(saved_frame.model_dump_json(indent=2))

    print("Qdrant storage demo completed successfully.")


if __name__ == "__main__":
    main()
