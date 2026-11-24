
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class TrackSummary(BaseModel):
    track_id: int
    object_class: str
    first_seen_ms: int
    last_seen_ms: int
    detection_count: int = 0
    max_confidence: float = 0.0


class CaptionRecord(BaseModel):
    video_offset_ms: int
    description: str


class ContextWindow(BaseModel):
    # Identity
    run_id: str
    camera_id: str
    window_id: str

    # Absolute UTC timestamps
    window_start_utc: datetime
    window_end_utc: datetime

    # Video-relative timestamps
    video_start_offset_ms: int
    video_end_offset_ms: int

    # Window metadata
    is_partial: bool
    frame_count: int

    # Aggregated information
    total_detections: int = 0
    object_counts: dict[str, int] = Field(default_factory=dict)
    tracks: list[TrackSummary] = Field(default_factory=list)
    vlm_captions: list[CaptionRecord] = Field(default_factory=list)
    telemetry_summary: dict[str, Any] = Field(default_factory=dict)
