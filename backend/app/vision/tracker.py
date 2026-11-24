
import math
from typing import Any

import numpy as np
from ultralytics import YOLO

from app.schemas.observations import Detection


class YoloByteTracker:
    """
    Runs YOLO detection and ByteTrack tracking together.

    Create one instance per video/camera session.
    Process frames sequentially in their original order.
    """

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        confidence: float = 0.10,
        image_size: int = 640,
        device: str = "cpu",
        tracker_config: str = "bytetrack.yaml",
        model: Any = None,
    ) -> None:

        if not 0 < confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")

        if image_size <= 0:
            raise ValueError("image_size must be positive")

        self.confidence = confidence
        self.image_size = image_size
        self.device = device
        self.tracker_config = tracker_config

        # Load once, not once for every frame.
        # A fake model can be provided during testing.
        self.model = model if model is not None else YOLO(model_path)

        self.allowed_classes = {
            "person",
            "car",
            "truck",
            "bus",
            "motorcycle",
            "bicycle",
            "dog",
            "airplane",
            "ball",
            "missile"
        }

    def track(self, frame: np.ndarray) -> list[Detection]:
        """
        Detect and track objects in one sequential video frame.

        Returns our existing Pydantic Detection objects.
        """

        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
        ):
            raise ValueError(
                "Expected a BGR uint8 frame with shape (H, W, 3)"
            )

        height, width = frame.shape[:2]

        # Ultralytics runs YOLO and ByteTrack internally.
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )

        detections: list[Detection] = []

        if not results:
            return detections

        result = results[0]

        if result.boxes is None:
            return detections

        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = result.names[class_id]

            if class_name not in self.allowed_classes:
                continue

            confidence = float(box.conf.item())

            if not math.isfinite(confidence):
                continue

            # Convert YOLO tensor coordinates to Python values.
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            # Restrict the bounding box to the image.
            x1 = max(0, min(width, int(x1)))
            y1 = max(0, min(height, int(y1)))
            x2 = max(0, min(width, int(x2)))
            y2 = max(0, min(height, int(y2)))

            if x1 >= x2 or y1 >= y2:
                continue

            # A track ID might not be available.
            track_id = None

            if box.id is not None:
                track_id = int(box.id.item())

            detection = Detection(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                bbox_xyxy=(x1, y1, x2, y2),
                track_id=track_id,
                zone_id=None,
            )

            detections.append(detection)

        return detections
