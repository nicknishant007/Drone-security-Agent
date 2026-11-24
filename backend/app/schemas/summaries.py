from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, Field

from app.schemas.common import SourceMode

SummaryStatus = Literal[
    "pending",
    "completed",
    "failed",
    "fallback",
]


class ActivitySummary(BaseModel):
    """
    Summary of activity within a time window.

    The standard duration is 300 seconds, but the
    final video window may be shorter.
    """

    summary_id: UUID

    run_id: UUID
    camera_id: str = Field(min_length=1)

    window_start_utc: AwareDatetime
    window_end_utc: AwareDatetime

    window_start_ms: int = Field(ge=0)
    window_end_ms: int = Field(ge=0)

    status: SummaryStatus = "pending"
    security_status: Literal["NORMAL", "REVIEW", "ALERT"] = "REVIEW"

    summary_text: str | None = None

    # Counts represent observed tracks, not frames.
    object_counts: dict[str, int] = Field(default_factory=dict)

    zones: list[str] = Field(default_factory=list)

    event_ids: list[UUID] = Field(default_factory=list)

    supporting_frame_ids: list[int] = Field(default_factory=list)

    is_partial: bool = False

    source_mode: SourceMode
    model: str | None = None

    schema_version: int = 1
