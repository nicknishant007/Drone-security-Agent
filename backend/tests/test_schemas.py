
from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.schemas.observations import (
    Detection,
    FrameObservation,
    VLMDescription,
)
from app.schemas.telemetry import DroneTelemetry


def test_valid_detection():
    detection = Detection(
        class_id=0,
        class_name="person",
        confidence=0.95,
        bbox_xyxy=(100, 100, 200, 400),
        track_id=7,
        zone_id="main_gate",
    )

    assert detection.class_name == "person"
    assert detection.track_id == 7


def test_invalid_confidence():
    with pytest.raises(ValidationError):
        Detection(
            class_id=0,
            class_name="person",
            confidence=1.8,
            bbox_xyxy=(100, 100, 200, 400),
        )


def test_invalid_bounding_box():
    with pytest.raises(ValidationError):
        Detection(
            class_id=0,
            class_name="person",
            confidence=0.9,
            bbox_xyxy=(200, 100, 100, 400),
        )


def test_valid_frame_observation():
    now = datetime.now(timezone.utc)

    telemetry = DroneTelemetry(
        timestamp_utc=now,
        altitude_m=0,
        battery_pct=85,
        speed_mps=0,
    )

    detection = Detection(
        class_id=0,
        class_name="person",
        confidence=0.96,
        bbox_xyxy=(100, 100, 200, 400),
        track_id=7,
    )

    frame = FrameObservation(
        run_id=uuid4(),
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
        vlm=VLMDescription(status="pending"),
        telemetry=telemetry,
        source_mode="simulation",
    )

    assert frame.frame_id == 120
    assert len(frame.detections) == 1
    assert frame.telemetry.battery_pct == 85


def test_detection_outside_frame():
    now = datetime.now(timezone.utc)

    with pytest.raises(ValidationError):
        FrameObservation(
            run_id=uuid4(),
            camera_id="gate_cam_01",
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
                    confidence=0.9,
                    bbox_xyxy=(100, 100, 800, 400),
                )
            ],
            source_mode="simulation",
        )
