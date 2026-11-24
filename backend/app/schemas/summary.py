
from typing import Literal

from pydantic import BaseModel, Field


SecurityStatus = Literal["NORMAL", "REVIEW", "ALERT"]
RiskLevel = Literal["low", "medium", "high", "critical"]


class SecurityEvent(BaseModel):
    event_type: str
    description: str

    track_ids: list[int] = Field(default_factory=list)

    start_offset_ms: int
    end_offset_ms: int


class SummaryResult(BaseModel):
    summary: str = Field(min_length=1)

    # This is the LLM's suggestion, not yet
    # the authoritative security status.
    suggested_status: SecurityStatus

    risk_level: RiskLevel

    events: list[SecurityEvent] = Field(default_factory=list)

    recommendations: list[str] = Field(default_factory=list)
