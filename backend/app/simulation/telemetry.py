
from datetime import datetime

from app.schemas.telemetry import DroneTelemetry


class TelemetrySimulator:
    """
    Generate simulated telemetry for a docked drone.

    Values are based on video time so repeated tests
    produce the same results.
    """

    def __init__(
        self,
        initial_battery_pct: float = 100.0,
        battery_drain_per_minute: float = 0.1,
    ) -> None:

        if not 0 <= initial_battery_pct <= 100:
            raise ValueError("Invalid initial battery")

        if battery_drain_per_minute < 0:
            raise ValueError("Battery drain cannot be negative")

        self.initial_battery_pct = initial_battery_pct
        self.battery_drain_per_minute = battery_drain_per_minute

    def generate(
        self,
        event_time_utc: datetime,
        video_offset_ms: int,
    ) -> DroneTelemetry:

        if video_offset_ms < 0:
            raise ValueError("Video offset cannot be negative")

        elapsed_minutes = video_offset_ms / 60_000

        battery_used = (
            elapsed_minutes * self.battery_drain_per_minute
        )

        battery_remaining = max(
            0.0,
            self.initial_battery_pct - battery_used,
        )

        return DroneTelemetry(
            timestamp_utc=event_time_utc,
            battery_pct=round(battery_remaining, 2),
            altitude_m=0.0,
            speed_mps=0.0,
            flight_mode="docked",
            status="available",
            source="simulated",
        )
