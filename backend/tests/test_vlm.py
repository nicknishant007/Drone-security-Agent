
from types import SimpleNamespace

import numpy as np
import pytest

from app.vision.vlm_provider import (
    LocalOllamaVLMProvider,
    MockVLMProvider,
)
from app.vision.vlm_scheduler import VLMSampler


class FakeOllamaClient:
    """No Ollama server needed for this unit test."""

    def __init__(self):
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)

        return SimpleNamespace(
            message=SimpleNamespace(
                content="A person is near the entrance."
            )
        )


def test_local_vlm_caption():
    fake_client = FakeOllamaClient()

    provider = LocalOllamaVLMProvider(
        model_name="moondream:1.8b",
        client=fake_client,
    )

    frame = np.zeros(
        (240, 320, 3),
        dtype=np.uint8,
    )

    result = provider.describe(frame)

    assert result.status == "completed"
    assert result.description == (
        "A person is near the entrance."
    )

    request = fake_client.calls[0]

    assert request["model"] == "moondream:1.8b"

    # Confirm our frame was encoded to valid JPEG bytes.
    image_bytes = request["messages"][0]["images"][0]

    assert image_bytes[:2] == b"\xff\xd8"


def test_mock_provider():
    provider = MockVLMProvider()

    frame = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    result = provider.describe(frame)

    assert result.status == "skipped"
    assert result.description is None


def test_periodic_sampling():
    sampler = VLMSampler(
        interval_seconds=30,
        min_gap_seconds=10,
    )

    assert sampler.should_sample(0) is True
    assert sampler.should_sample(5000) is False
    assert sampler.should_sample(30000) is True


def test_invalid_frame():
    provider = LocalOllamaVLMProvider(
        client=FakeOllamaClient(),
    )

    with pytest.raises(ValueError):
        provider.describe(
            np.zeros((100, 100), dtype=np.uint8)
        )
