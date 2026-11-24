from datetime import UTC, datetime
from uuid import uuid4

from app.schemas.events import SecurityEvent
from app.schemas.observations import Detection, FrameObservation
from app.storage.frame_index import SQLiteFrameIndex


def test_sqlite_frame_and_event_search(tmp_path):
    index = SQLiteFrameIndex(f"sqlite:///{tmp_path / 'frames.db'}")
    run_id = uuid4()
    now = datetime.now(UTC)
    observation = FrameObservation(
        run_id=run_id,
        camera_id="gate",
        frame_id=3,
        source_frame_number=30,
        event_time_utc=now,
        event_time_ms=int(now.timestamp() * 1000),
        video_offset_ms=1000,
        processed_at_utc=now,
        image_width=100,
        image_height=100,
        detections=[
            Detection(
                class_id=0,
                class_name="person",
                confidence=0.9,
                bbox_xyxy=(1, 1, 10, 20),
                track_id=8,
                zone_id="main_gate",
            )
        ],
        source_mode="real_video",
    )
    index.save_frame(observation)
    index.save_frame(observation)
    assert index.get_frame(run_id, "gate", 3).detections[0].track_id == 8
    assert (
        len(index.search_frames(class_name="person", track_id=8, camera_id="gate")) == 1
    )
    event = SecurityEvent(
        event_id=uuid4(),
        run_id=run_id,
        camera_id="gate",
        event_type="presence",
        severity="critical",
        rule_id="test",
        started_at_utc=now,
        triggered_at_utc=now,
        description="Evidence-backed rule event",
        evidence_frame_ids=[3],
        source_mode="real_video",
    )
    index.save_event(event)
    assert index.search_events(run_id=run_id, severity="critical")[0][
        "event_id"
    ] == str(event.event_id)
