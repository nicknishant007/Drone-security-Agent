
from types import SimpleNamespace

import numpy as np
import pytest

from app.vision.detector import YoloDetector


class FakeScalar:
    """Simulate one value in a YOLO tensor."""

    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class FakeCoordinates:
    """Simulate bounding-box coordinates."""

    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class FakeModel:
    """Simulate YOLO predictions without neural inference."""

    def __init__(self):
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)

        person = SimpleNamespace(
            cls=FakeScalar(0),
            conf=FakeScalar(0.94),
            xyxy=[
                FakeCoordinates([100, 50, 200, 300])
            ],
        )

        irrelevant_object = SimpleNamespace(
            cls=FakeScalar(1),
            conf=FakeScalar(0.88),
            xyxy=[
                FakeCoordinates([20, 20, 80, 90])
            ],
        )

        return [
            SimpleNamespace(
                names={0: "person", 1: "dog"},
                boxes=[person, irrelevant_object],
            )
        ]


def test_yolo_detector():
    fake_model = FakeModel()

    detector = YoloDetector(
        confidence=0.35,
        model=fake_model,
    )

    frame = np.zeros(
        (480, 640, 3),
        dtype=np.uint8,
    )

    detections = detector.detect(frame)

    # Person is retained; dog is excluded.
    assert len(detections) == 1

    detection = detections[0]

    assert detection.class_name == "person"
    assert detection.confidence == pytest.approx(0.94)
    assert detection.bbox_xyxy == (100, 50, 200, 300)
    assert detection.track_id is None

    # Verify that the NumPy frame was passed to YOLO.
    assert fake_model.calls[0]["source"] is frame
    assert fake_model.calls[0]["conf"] == 0.35


def test_invalid_confidence():
    with pytest.raises(ValueError):
        YoloDetector(
            confidence=1.5,
            model=FakeModel(),
        )


def test_invalid_frame():
    detector = YoloDetector(model=FakeModel())

    with pytest.raises(ValueError):
        detector.detect(
            np.zeros((100, 100), dtype=np.uint8)
        )
