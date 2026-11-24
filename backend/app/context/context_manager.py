
from collections import Counter
from datetime import timedelta
from typing import Any

from app.schemas.context import (
    CaptionRecord,
    ContextWindow,
    TrackSummary,
)


def as_dict(value: Any) -> dict:
    """Convert a Pydantic object or dictionary to a dict."""
    if isinstance(value, dict):
        return value

    if hasattr(value, "model_dump"):
        return value.model_dump()

    raise TypeError("Expected a Pydantic model or dictionary")


class ContextManager:
    """
    Collects FrameObservations into event-time windows.

    Each run/camera pair has its own RAM buffer.
    No LLM or database calls occur here.
    """

    def __init__(self, window_seconds: int = 300):
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")

        self.window_ms = window_seconds * 1000
        self._buffers: dict[tuple[str, str], list[dict]] = {}

    def add(self, observation: Any) -> list[ContextWindow]:
        """
        Add one FrameObservation.

        Return completed windows, if any.
        Most calls return an empty list.
        """
        item = as_dict(observation)

        key = (
            str(item["run_id"]),
            str(item["camera_id"]),
        )

        offset_ms = int(item["video_offset_ms"])
        if offset_ms < 0:
            raise ValueError("video_offset_ms cannot be negative")

        buffer = self._buffers.setdefault(key, [])

        if buffer:
            last_offset = int(buffer[-1]["video_offset_ms"])

            if offset_ms < last_offset:
                raise ValueError("Observations must be time-ordered")

        completed = []

        if buffer:
            old_window = (
                int(buffer[0]["video_offset_ms"]) // self.window_ms
            )
            new_window = offset_ms // self.window_ms

            if new_window > old_window:
                completed.append(
                    self._aggregate(buffer, is_partial=False)
                )
                self._buffers[key] = []
                buffer = self._buffers[key]

        buffer.append(item)
        return completed

    def flush(
        self,
        run_id: str,
        camera_id: str,
    ) -> list[ContextWindow]:
        """Flush remaining observations at video EOF."""

        key = (str(run_id), str(camera_id))
        buffer = self._buffers.pop(key, [])

        if not buffer:
            return []

        return [
            self._aggregate(buffer, is_partial=True)
        ]

    def _aggregate(
        self,
        observations: list[dict],
        is_partial: bool,
    ) -> ContextWindow:
        """Compress observations into one context window."""

        first = observations[0]
        last = observations[-1]

        first_offset = int(first["video_offset_ms"])
        last_offset = int(last["video_offset_ms"])

        bucket_start = (
            first_offset // self.window_ms
        ) * self.window_ms

        # event_time_utc is the timestamp provided
        # by our existing FrameProcessor.
        first_time = first["event_time_utc"]

        if isinstance(first_time, str):
            from datetime import datetime
            first_time = datetime.fromisoformat(first_time)

        start_utc = first_time - timedelta(
            milliseconds=first_offset - bucket_start
        )

        if is_partial:
            end_offset = last_offset

            end_utc = last["event_time_utc"]
            if isinstance(end_utc, str):
                from datetime import datetime
                end_utc = datetime.fromisoformat(end_utc)
        else:
            end_offset = bucket_start + self.window_ms
            end_utc = start_utc + timedelta(
                milliseconds=self.window_ms
            )

        object_counts = Counter()
        tracks: dict[tuple[str, int], TrackSummary] = {}
        captions = []
        batteries = []
        total_detections = 0

        for item in observations:
            offset = int(item["video_offset_ms"])

            # Support the common FrameObservation
            # detection field names.
            detections = (
                item.get("detections")
                or item.get("objects")
                or []
            )

            for raw_detection in detections:
                det = as_dict(raw_detection)

                name = str(
                    det.get("class_name")
                    or det.get("label")
                    or det.get("object_class")
                    or "unknown"
                )

                confidence = float(
                    det.get("confidence", 0.0)
                )

                object_counts[name] += 1
                total_detections += 1

                track_id = det.get("track_id")

                if track_id is None:
                    continue

                track_id = int(track_id)
                track_key = (name, track_id)

                if track_key not in tracks:
                    tracks[track_key] = TrackSummary(
                        track_id=track_id,
                        object_class=name,
                        first_seen_ms=offset,
                        last_seen_ms=offset,
                    )

                track = tracks[track_key]
                track.last_seen_ms = offset
                track.detection_count += 1
                track.max_confidence = max(
                    track.max_confidence,
                    confidence,
                )

            # VLM descriptions are already sampled.
            vlm = item.get("vlm_description")

            if vlm is None:
                vlm = item.get("vlm")

            if vlm is not None:
                data = as_dict(vlm)

                if (
                    data.get("status") == "completed"
                    and data.get("description")
                ):
                    captions.append(
                        CaptionRecord(
                            video_offset_ms=offset,
                            description=data["description"],
                        )
                    )

            # Aggregate useful simulated telemetry.
            telemetry = item.get("telemetry")

            if telemetry is not None:
                data = as_dict(telemetry)
                battery = data.get("battery_percent")

                if battery is not None:
                    batteries.append(float(battery))

        telemetry_summary = {}

        if batteries:
            telemetry_summary = {
                "battery_start": batteries[0],
                "battery_end": batteries[-1],
                "battery_min": min(batteries),
                "battery_max": max(batteries),
            }

        return ContextWindow(
            run_id=str(first["run_id"]),
            camera_id=str(first["camera_id"]),
            window_id=(
                f"{first['run_id']}:"
                f"{first['camera_id']}:{bucket_start}"
            ),
            window_start_utc=start_utc,
            window_end_utc=end_utc,
            video_start_offset_ms=bucket_start,
            video_end_offset_ms=end_offset,
            is_partial=is_partial,
            frame_count=len(observations),
            total_detections=total_detections,
            object_counts=dict(object_counts),
            tracks=list(tracks.values()),
            vlm_captions=captions,
            telemetry_summary=telemetry_summary,
        )
