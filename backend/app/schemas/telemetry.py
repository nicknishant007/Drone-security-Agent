
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, AwareDatetime


class DroneTelemetry(BaseModel):
    """
    Operational metadata associated with a video frame.

    In our prototype, telemetry is simulated.
    """

    timestamp_utc: AwareDatetime

    latitude: float | None = Field(
        default=None,
        ge=-90,
        le=90,
    )

    longitude: float | None = Field(
        default=None,
        ge=-180,
        le=180,
    )

    altitude_m: float = Field(ge=0)

    battery_pct: float = Field(ge=0, le=100)

    speed_mps: float = Field(ge=0)

    flight_mode: str = "docked"

    status: str = "nominal"

    source: Literal["simulated", "real"] = "simulated"
