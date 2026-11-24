from types import SimpleNamespace

import numpy as np
import pytest

from app.vision.vlm_provider import (
    LocalOllamaVLMProvider,
    MockVLMProvider,
)
from app.vision.vlm_scheduler import VLMSampler


class FakeOllamaClient:

    def __init__(self, caption="Six drones are flying in the sky."):
        self.caption = caption
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)

        return SimpleNamespace(
            response=self.caption,
            done_reason="stop",
        )


def test_local_vlm_caption():
    fake = FakeOllamaClient()

    provider = LocalOllamaVLMProvider(
        model_name="moondream:latest",
        client=fake,
    )

    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    result = provider.describe(frame)

    assert result.status == "completed"
    assert result.description == "Six drones are flying in the sky."

    request = fake.calls[0]

    assert request["model"] == "moondream:latest"
    assert request["prompt"] == "What can you see in this picture?"
    assert request["options"]["num_predict"] == 100
    assert request["images"][0][:2] == b"\xff\xd8"


def test_mock_provider():
    provider = MockVLMProvider()

    frame = np.zeros((100, 100, 3), dtype=np.uint8)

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


@pytest.mark.parametrize(
    "caption",
    [
        "",
        "ids: [0.31, 0.56, 0.64]",
        "***************",
    ],
)
def test_bad_caption(caption):
    provider = LocalOllamaVLMProvider(
        client=FakeOllamaClient(caption=caption),
    )

    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    result = provider.describe(frame)

    assert result.status == "failed"
    assert result.description is None