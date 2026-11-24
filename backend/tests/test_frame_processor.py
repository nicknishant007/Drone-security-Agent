
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import numpy as np
import pytest

from app.ingestion.video_source import VideoFrame
from app.pipeline.frame_processor import (
    FrameProcessor,
    usable_caption,
)
from app.schemas.observations import VLMDescription
from app.simulation.telemetry import TelemetrySimulator
from app.vision.vlm_scheduler import VLMSampler


START_TIME = datetime(
    2026, 11, 24, 14, 0, 0,
    tzinfo=timezone.utc,
)


class FakeTracker:
    """
    Fake tracker for testing without running YOLO.
    """

    def track(self, frame):
        return []


class FakeVLM:
    """
    Fake VLM for testing without running Ollama.
    """

    model_name = "test-vlm"

    def __init__(self):
        self.calls = 0

    def describe(self, frame):
        self.calls += 1

        return VLMDescription(
            status="completed",
            description="A person is standing near a bicycle.",
            model=self.model_name,
            generated_at_utc=datetime.now(timezone.utc),
        )


class RepetitiveVLM:
    model_name = "repetitive-vlm"

    def describe(self, frame):
        return VLMDescription(
            status="completed",
            description="person near bicycle " * 30,
            model=self.model_name,
            generated_at_utc=datetime.now(timezone.utc),
        )


def make_processor(vlm_provider=None):
    if vlm_provider is None:
        vlm_provider = FakeVLM()

    return FrameProcessor(
        tracker=FakeTracker(),
        sampler=VLMSampler(
            interval_seconds=30,
            min_gap_seconds=10,
        ),
        vlm_provider=vlm_provider,
        telemetry_simulator=TelemetrySimulator(),
        run_id=uuid4(),
        camera_id="dock-camera-01",
        recording_start_utc=START_TIME,
    )


def make_packet(
    frame_id: int,
    video_offset_ms: int,
) -> VideoFrame:

    return VideoFrame(
        frame_id=frame_id,
        source_frame_number=frame_id,
        video_offset_ms=video_offset_ms,
        image=np.zeros(
            (240, 320, 3),
            dtype=np.uint8,
        ),
    )


def test_combined_frame_observation():
    processor = make_processor()

    observation = processor.process(
        make_packet(0, 0)
    )

    assert observation.frame_id == 0
    assert observation.camera_id == "dock-camera-01"

    assert observation.image_width == 320
    assert observation.image_height == 240

    assert observation.detections == []

    assert observation.telemetry.battery_pct == 100
    assert observation.telemetry.altitude_m == 0
    assert observation.telemetry.speed_mps == 0

    assert observation.vlm.status == "completed"
    assert observation.vlm.description == (
        "A person is standing near a bicycle."
    )


def test_vlm_sampling_every_30_seconds():
    fake_vlm = FakeVLM()

    processor = make_processor(
        vlm_provider=fake_vlm
    )

    first = processor.process(
        make_packet(0, 0)
    )

    second = processor.process(
        make_packet(1, 1000)
    )

    third = processor.process(
        make_packet(2, 30000)
    )

    assert first.vlm.status == "completed"
    assert second.vlm.status == "skipped"
    assert third.vlm.status == "completed"

    # The VLM was called only for frames at 0s and 30s.
    assert fake_vlm.calls == 2


def test_utc_timestamp_and_video_offset():
    processor = make_processor()

    observation = processor.process(
        make_packet(10, 15000)
    )

    expected = START_TIME + timedelta(
        seconds=15
    )

    assert observation.event_time_utc == expected

    assert observation.video_offset_ms == 15000

    assert observation.event_time_ms == round(
        expected.timestamp() * 1000
    )


def test_run_and_camera_metadata():
    processor = make_processor()

    first = processor.process(
        make_packet(0, 0)
    )

    second = processor.process(
        make_packet(1, 1000)
    )

    assert first.run_id == second.run_id
    assert first.camera_id == second.camera_id

    assert second.event_time_ms > first.event_time_ms


def test_simulated_telemetry():
    simulator = TelemetrySimulator()

    initial = simulator.generate(
        event_time_utc=START_TIME,
        video_offset_ms=0,
    )

    later = simulator.generate(
        event_time_utc=START_TIME + timedelta(minutes=5),
        video_offset_ms=300000,
    )

    assert initial.battery_pct == 100
    assert later.battery_pct == pytest.approx(99.5)

    assert later.altitude_m == 0
    assert later.speed_mps == 0


def test_repetitive_caption_is_rejected():
    assert usable_caption(
        "person walking with bicycle " * 15
    ) is False

    assert usable_caption(
        "A person is standing near the gate."
    ) is True


def test_repetitive_vlm_marks_frame_failed():
    processor = make_processor(
        vlm_provider=RepetitiveVLM()
    )

    observation = processor.process(
        make_packet(0, 0)
    )

    assert observation.vlm.status == "failed"
    assert observation.vlm.description is None


def test_frame_processor_does_not_use_qdrant():
    processor = make_processor()

    assert not hasattr(processor, "repository")

    observation = processor.process(
        make_packet(0, 0)
    )

    assert observation is not None
    assert observation.run_id == processor.run_id


def test_frame_time_filtering():
    """
    Verify that observations can be filtered by
    their numeric UTC timestamps.
    """

    processor = make_processor()

    observations = [
        processor.process(make_packet(0, 0)),
        processor.process(make_packet(1, 5000)),
        processor.process(make_packet(2, 10000)),
        processor.process(make_packet(3, 15000)),
    ]

    query_start = round(
        (START_TIME + timedelta(seconds=5)).timestamp()
        * 1000
    )

    query_end = round(
        (START_TIME + timedelta(seconds=15)).timestamp()
        * 1000
    )

    filtered = [
        obs
        for obs in observations
        if query_start <= obs.event_time_ms < query_end
    ]

    assert len(filtered) == 2

    assert [
        obs.video_offset_ms
        for obs in filtered
    ] == [5000, 10000]
