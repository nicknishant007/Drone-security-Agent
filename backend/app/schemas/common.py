
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, field_validator


# Indicates where the observation originated.
SourceMode = Literal["simulation", "real_video"]

# Indicates how a VLM request ended.
VLMStatus = Literal["pending", "completed", "skipped", "failed"]


class TimestampedModel(BaseModel):
    """
    Base model for records that have an event timestamp.
    """

    event_time_utc: datetime

    @field_validator("event_time_utc")
    @classmethod
    def validate_timezone(cls, value: datetime) -> datetime:
        # UTC/offset-aware timestamps are required for
        # reliable comparisons across video sessions.
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "event_time_utc must include timezone information"
            )

        return value
