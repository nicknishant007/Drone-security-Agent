from datetime import UTC, datetime, timedelta
from uuid import uuid4

from app.agents.graph import execute_window
from app.context.context_manager import ContextManager
from app.schemas.observations import Detection, FrameObservation


def test_observation_to_partial_window_to_summary_and_storage():
    run_id = uuid4()
    start = datetime(2026, 2, 1, tzinfo=UTC)
    manager = ContextManager(window_seconds=300)
    for frame_id, offset in enumerate((0, 1000, 2000)):
        moment = start + timedelta(milliseconds=offset)
        observation = FrameObservation(
            run_id=run_id,
            camera_id="test-camera",
            frame_id=frame_id,
            source_frame_number=frame_id,
            event_time_utc=moment,
            event_time_ms=int(moment.timestamp() * 1000),
            video_offset_ms=offset,
            processed_at_utc=moment,
            image_width=20,
            image_height=20,
            detections=[
                Detection(
                    class_id=0,
                    class_name="person",
                    confidence=0.8,
                    bbox_xyxy=(1, 1, 10, 10),
                    track_id=3,
                )
            ],
            source_mode="simulation",
        )
        assert manager.add(observation) == []
    window = manager.flush(run_id=run_id, camera_id="test-camera")[0]
    calls = []
    state = execute_window(
        window,
        summarizer=lambda _: {
            "summary_text": "One tracked person was observed.",
            "status": "completed",
            "security_status": "NORMAL",
            "risk_level": "low",
        },
        storage=lambda state: calls.append(state["window_id"]) or {"ok": True},
        alert=lambda _: (_ for _ in ()).throw(AssertionError("NORMAL must not alert")),
    )
    assert window.is_partial and window.frame_count == 3
    assert state["storage_result"]["ok"] and calls == [window.window_id]
