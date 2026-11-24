
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID

from app.ingestion.video_source import VideoFrame
from app.schemas.observations import (
    FrameObservation,
    VLMDescription,
)
from app.simulation.telemetry import TelemetrySimulator


def usable_caption(description: str | None) -> bool:
    """Reject obviously invalid or repetitive captions."""

    if not description:
        return False

    text = " ".join(description.split())

    if not text:
        return False

    if len(text) > 800:
        return False

    if text.lower().startswith("ids:"):
        return False

    if set(text) == {"*"}:
        return False

    words = text.lower().split()

    if len(words) >= 10:
        chunks = [
            tuple(words[i:i + 5])
            for i in range(len(words) - 4)
        ]

        if len(chunks) - len(set(chunks)) >= 3:
            return False

    return True


class FrameProcessor:
    """
    Combines tracking, telemetry and VLM results.

    Returns FrameObservation objects.
    Does NOT write individual frames to Qdrant.
    """

    def __init__(
        self,
        tracker: Any,
        sampler: Any,
        vlm_provider: Any,
        telemetry_simulator: TelemetrySimulator,
        run_id: UUID,
        camera_id: str,
        recording_start_utc: datetime,
    ) -> None:

        if (
            recording_start_utc.tzinfo is None
            or recording_start_utc.utcoffset() is None
        ):
            raise ValueError(
                "recording_start_utc must be timezone-aware"
            )

        if not camera_id:
            raise ValueError("camera_id cannot be empty")

        self.tracker = tracker
        self.sampler = sampler
        self.vlm_provider = vlm_provider
        self.telemetry_simulator = telemetry_simulator

        self.run_id = run_id
        self.camera_id = camera_id

        self.recording_start_utc = (
            recording_start_utc.astimezone(timezone.utc)
        )

    def process(
        self,
        packet: VideoFrame,
    ) -> FrameObservation:

        # 1. Frame time relative to the recording start.
        event_time = (
            self.recording_start_utc
            + timedelta(
                milliseconds=packet.video_offset_ms
            )
        )

        # Unix milliseconds, useful for time filtering.
        event_time_ms = round(
            event_time.timestamp() * 1000
        )

        height, width = packet.image.shape[:2]

        # 2. YOLO + ByteTrack.
        detections = self.tracker.track(
            packet.image
        )

        # 3. Simulated drone telemetry.
        telemetry = self.telemetry_simulator.generate(
            event_time_utc=event_time,
            video_offset_ms=packet.video_offset_ms,
        )

        # 4. Check if VLM should analyze this frame.
        needs_vlm = self.sampler.should_sample(
            packet.video_offset_ms
        )

        model_name = getattr(
            self.vlm_provider,
            "model_name",
            "mock",
        )

        vlm_result = VLMDescription(
            status="pending" if needs_vlm else "skipped",
            description=None,
            model=model_name,
        )

        # 5. Call local Moondream on selected frames only.
        if needs_vlm:
            try:
                vlm_result = self.vlm_provider.describe(
                    packet.image
                )

                if (
                    vlm_result.status == "completed"
                    and not usable_caption(
                        vlm_result.description
                    )
                ):
                    vlm_result = VLMDescription(
                        status="failed",
                        description=None,
                        model=model_name,
                    )

            except Exception:
                vlm_result = VLMDescription(
                    status="failed",
                    description=None,
                    model=model_name,
                )

        # 6. Combine everything into one observation.
        observation = FrameObservation(
            run_id=self.run_id,
            camera_id=self.camera_id,

            frame_id=packet.frame_id,
            source_frame_number=packet.source_frame_number,

            event_time_utc=event_time,
            event_time_ms=event_time_ms,
            video_offset_ms=packet.video_offset_ms,
            processed_at_utc=datetime.now(timezone.utc),

            image_width=width,
            image_height=height,
            snapshot_url=None,

            detections=detections,
            vlm=vlm_result,
            telemetry=telemetry,
            source_mode="simulation",
        )

        # No repository.save() call.
        # The caller receives this observation.
        return observation
