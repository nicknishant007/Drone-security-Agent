
import math
from typing import Any

import numpy as np
from ultralytics import YOLO

from app.schemas.observations import Detection


class YoloDetector:
    """
    Detect people and vehicles in OpenCV frames.

    Returns our application's Pydantic Detection models.
    """

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        confidence: float = 0.35,
        image_size: int = 640,
        device: str = "cpu",
        model: Any = None,
    ) -> None:

        if not 0 < confidence <= 1:
            raise ValueError(
                "confidence must be between 0 and 1"
            )

        if image_size <= 0:
            raise ValueError("image_size must be positive")

        self.confidence = confidence
        self.image_size = image_size
        self.device = device

        # In normal operation, load pretrained weights.
        # Tests can inject a fake model to avoid downloading them.
        self.model = (
            model if model is not None
            else YOLO(model_path)
        )

        # Focus on relevant security-monitoring objects.
        self.allowed_classes = {
            "person",
            "car",
            "truck",
            "bus",
            "motorcycle",
            "bicycle",
        }

    def detect(
        self,
        frame: np.ndarray,
    ) -> list[Detection]:
        """
        Run YOLO on one BGR uint8 OpenCV frame.
        """

        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
        ):
            raise ValueError(
                "Expected a BGR uint8 image with shape (H, W, 3)"
            )

        height, width = frame.shape[:2]

        # YOLO handles resizing, normalization and tensor conversion.
        results = self.model.predict(
            source=frame,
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

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            # Clip coordinates to valid image boundaries.
            x1 = max(0, min(width, int(x1)))
            y1 = max(0, min(height, int(y1)))
            x2 = max(0, min(width, int(x2)))
            y2 = max(0, min(height, int(y2)))

            # A zero-area bounding box is invalid.
            if x1 >= x2 or y1 >= y2:
                continue

            detection = Detection(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                bbox_xyxy=(x1, y1, x2, y2),
                track_id=None,
                zone_id=None,
            )

            detections.append(detection)

        return detections
