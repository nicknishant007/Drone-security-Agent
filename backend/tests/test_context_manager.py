
from datetime import datetime, timedelta, timezone

from app.context.context_manager import ContextManager


START = datetime(2026, 11, 25, tzinfo=timezone.utc)


def make_observation(
    offset_ms: int,
    run_id: str = "test-run",
    camera_id: str = "camera-01",
):
    return {
        "run_id": run_id,
        "camera_id": camera_id,
        "frame_id": offset_ms,
        "video_offset_ms": offset_ms,
        "event_time_utc": START + timedelta(
            milliseconds=offset_ms
        ),
        "detections": [
            {
                "class_name": "person",
                "confidence": 0.90,
                "track_id": 1,
            }
        ],
        "vlm_description": {
            "status": "skipped",
            "description": None,
        },
        "telemetry": {
            "battery_percent": 95.0,
        },
    }


def test_short_video_creates_partial_window():
    manager = ContextManager(window_seconds=300)

    # Simulate 45 frames at approximately 3 FPS.
    for i in range(45):
        result = manager.add(
            make_observation(round(i * 1000 / 3))
        )
        assert result == []

    windows = manager.flush("test-run", "camera-01")

    assert len(windows) == 1

    window = windows[0]

    assert window.is_partial is True
    assert window.frame_count == 45
    assert window.total_detections == 45
    assert window.object_counts["person"] == 45

    # Only one persistent person track.
    assert len(window.tracks) == 1
    assert window.tracks[0].track_id == 1


def test_five_minute_boundary():
    manager = ContextManager(window_seconds=300)

    manager.add(make_observation(0))
    manager.add(make_observation(299000))

    completed = manager.add(make_observation(300000))

    assert len(completed) == 1
    assert completed[0].is_partial is False
    assert completed[0].frame_count == 2
    assert completed[0].video_end_offset_ms == 300000

    remaining = manager.flush("test-run", "camera-01")

    assert len(remaining) == 1
    assert remaining[0].frame_count == 1
    assert remaining[0].is_partial is True


def test_different_cameras_are_isolated():
    manager = ContextManager()

    manager.add(
        make_observation(0, camera_id="camera-01")
    )

    manager.add(
        make_observation(0, camera_id="camera-02")
    )

    first = manager.flush("test-run", "camera-01")
    second = manager.flush("test-run", "camera-02")

    assert len(first) == 1
    assert len(second) == 1
    assert first[0].camera_id != second[0].camera_id


def test_rejects_out_of_order_frames():
    manager = ContextManager()

    manager.add(make_observation(5000))

    try:
        manager.add(make_observation(1000))
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_empty_flush():
    manager = ContextManager()

    assert manager.flush("missing", "camera-01") == []


def test_vlm_caption_is_preserved():
    manager = ContextManager()

    obs = make_observation(0)
    obs["vlm_description"] = {
        "status": "completed",
        "description": "A person is walking near a gate.",
    }

    manager.add(obs)

    window = manager.flush("test-run", "camera-01")[0]

    assert len(window.vlm_captions) == 1
    assert window.vlm_captions[0].video_offset_ms == 0
    assert "person" in window.vlm_captions[0].description
