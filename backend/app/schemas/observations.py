
from datetime import datetime
from uuid import UUID

from pydantic import (
    BaseModel,
    Field,
    AwareDatetime,
    model_validator,
)

from app.schemas.common import SourceMode, VLMStatus
from app.schemas.telemetry import DroneTelemetry


class Detection(BaseModel):
    """
    One object detected by YOLO and optionally
    assigned a track ID by ByteTrack.
    """

    class_id: int = Field(ge=0)
    class_name: str = Field(min_length=1)

    confidence: float = Field(ge=0, le=1)

    # Coordinates: [x_min, y_min, x_max, y_max]
    bbox_xyxy: tuple[int, int, int, int]

    # None if the tracker cannot associate the object.
    track_id: int | None = Field(default=None, ge=0)

    # Optional region of interest, such as main_gate.
    zone_id: str | None = None

    @model_validator(mode="after")
    def validate_bbox(self):
        x1, y1, x2, y2 = self.bbox_xyxy

        if not (0 <= x1 < x2 and 0 <= y1 < y2):
            raise ValueError("Invalid bounding box coordinates")

        return self


class VLMDescription(BaseModel):
    """
    Natural-language description of a selected frame.
    """

    status: VLMStatus

    description: str | None = None
    model: str | None = None
    generated_at_utc: AwareDatetime | None = None


class FrameObservation(BaseModel):
    """
    Complete metadata for one processed video frame.
    """

    schema_version: int = 1

    run_id: UUID
    camera_id: str = Field(min_length=1)

    frame_id: int = Field(ge=0)
    source_frame_number: int = Field(ge=0)

    event_time_utc: AwareDatetime
    event_time_ms: int = Field(ge=0)

    video_offset_ms: int = Field(ge=0)
    processed_at_utc: AwareDatetime

    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)

    snapshot_url: str | None = None

    detections: list[Detection] = Field(
        default_factory=list
    )

    vlm: VLMDescription | None = None

    telemetry: DroneTelemetry | None = None

    source_mode: SourceMode

    @model_validator(mode="after")
    def validate_detection_bounds(self):
        # YOLO bounding boxes must fit inside the frame.
        for detection in self.detections:
            _, _, x2, y2 = detection.bbox_xyxy

            if x2 > self.image_width or y2 > self.image_height:
                raise ValueError(
                    "Detection bounding box exceeds frame dimensions"
                )

        return self
