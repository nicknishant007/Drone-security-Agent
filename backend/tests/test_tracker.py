
from types import SimpleNamespace

import numpy as np
import pytest

from app.vision.tracker import YoloByteTracker


class FakeScalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class FakeCoordinates:
    def __init__(self, coordinates):
        self.coordinates = coordinates

    def tolist(self):
        return self.coordinates


class FakeTrackingModel:
    """
    Simulate a YOLO tracking result across frames.

    This tests our adapter, not the ByteTrack algorithm.
    """

    def __init__(self):
        self.calls = []
        self.frame_number = 0

    def track(self, **kwargs):
        self.calls.append(kwargs)
        self.frame_number += 1

        # Simulate the same tracked person moving.
        x1 = 100 + self.frame_number * 10

        box = SimpleNamespace(
            cls=FakeScalar(0),
            conf=FakeScalar(0.92),
            xyxy=[
                FakeCoordinates([x1, 50, x1 + 80, 300])
            ],
            id=FakeScalar(7),
        )

        return [
            SimpleNamespace(
                names={0: "person"},
                boxes=[box],
            )
        ]


def test_track_id_persists_across_frames():
    fake_model = FakeTrackingModel()

    tracker = YoloByteTracker(model=fake_model)

    frame = np.zeros(
        (480, 640, 3),
        dtype=np.uint8,
    )

    first = tracker.track(frame)
    second = tracker.track(frame)

    assert len(first) == 1
    assert len(second) == 1

    assert first[0].track_id == 7
    assert second[0].track_id == 7

    # Bounding box moved, but fake track ID stayed the same.
    assert first[0].bbox_xyxy != second[0].bbox_xyxy

    assert all(
        call["persist"] is True
        for call in fake_model.calls
    )

    assert all(
        call["tracker"] == "bytetrack.yaml"
        for call in fake_model.calls
    )


def test_missing_track_id():
    fake_model = FakeTrackingModel()

    tracker = YoloByteTracker(model=fake_model)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Replace the fake result with one having no ID.
    original_track = fake_model.track

    def track_without_id(**kwargs):
        result = original_track(**kwargs)
        result[0].boxes[0].id = None
        return result

    fake_model.track = track_without_id

    detections = tracker.track(frame)

    assert len(detections) == 1
    assert detections[0].track_id is None


def test_invalid_frame():
    tracker = YoloByteTracker(model=FakeTrackingModel())

    with pytest.raises(ValueError):
        tracker.track(
            np.zeros((100, 100), dtype=np.uint8)
        )
