
from datetime import datetime, timezone
from typing import Any, Protocol

import cv2
import numpy as np
from ollama import Client

from app.schemas.observations import VLMDescription


VLM_PROMPT = (
    "Describe what is visible in this security camera image "
    "in one short sentence. Mention people, vehicles and "
    "their visible positions or actions. "
    "Do not guess identities or criminal intentions."
)


class VLMProvider(Protocol):
    """Common interface for vision models."""

    def describe(
        self,
        frame: np.ndarray,
    ) -> VLMDescription:
        ...


class MockVLMProvider:
    """Fallback that does not pretend to analyze images."""

    def describe(
        self,
        frame: np.ndarray,
    ) -> VLMDescription:
        return VLMDescription(
            status="skipped",
            description=None,
            model="mock",
        )


class LocalOllamaVLMProvider:
    """Generate image captions using a local Ollama VLM."""

    def __init__(
        self,
        model_name: str = "moondream:1.8b",
        host: str = "http://127.0.0.1:11434",
        timeout: float = 120.0,
        client: Any = None,
    ) -> None:

        if not model_name:
            raise ValueError("model_name cannot be empty")

        if timeout <= 0:
            raise ValueError("timeout must be positive")

        self.model_name = model_name

        # Allow a fake client in unit tests.
        self.client = (
            client
            if client is not None
            else Client(host=host, timeout=timeout)
        )

    def describe(
        self,
        frame: np.ndarray,
    ) -> VLMDescription:
        """
        Send one selected OpenCV frame to the local model.

        The returned caption is treated as an observation,
        not guaranteed ground truth.
        """

        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
        ):
            raise ValueError(
                "Expected a BGR uint8 frame (H, W, 3)"
            )

        # Convert the NumPy frame into compressed JPEG bytes.
        success, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 75],
        )

        if not success:
            raise RuntimeError("JPEG encoding failed")

        try:
            # The Ollama Python SDK accepts raw image bytes.
            response = self.client.chat(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": VLM_PROMPT,
                        "images": [encoded.tobytes()],
                    }
                ],
                options={"temperature": 0},
            )

            # SDK responses expose the assistant message.
            description = (
                response.message.content or ""
            ).strip()

            if not description:
                raise ValueError("Empty caption returned")

            return VLMDescription(
                status="completed",
                description=description,
                model=self.model_name,
                generated_at_utc=datetime.now(
                    timezone.utc
                ),
            )

        except Exception as exc:
            # Never invent a caption after a failed request.
            print(
                f"Local VLM inference failed: "
                f"{type(exc).__name__}: {exc}"
            )

            return VLMDescription(
                status="failed",
                description=None,
                model=self.model_name,
            )
