
from datetime import datetime, timezone
from typing import Any, Protocol

import cv2
import numpy as np
from ollama import Client

from app.schemas.observations import VLMDescription


VLM_PROMPT = (
    "What can you tell me about this image? "
    "If a person or object come around the drone means it a danger situation"
)


class VLMProvider(Protocol):
    def describe(
        self,
        frame: np.ndarray,
    ) -> VLMDescription:
        ...


class MockVLMProvider:
    model_name = "mock"

    def describe(
        self,
        frame: np.ndarray,
    ) -> VLMDescription:
        return VLMDescription(
            status="skipped",
            description=None,
            model=self.model_name,
        )


class LocalOllamaVLMProvider:
    """
    Local Moondream image understanding via Ollama.
    """

    def __init__(
        self,
        model_name: str = "moondream:latest",
        host: str = "http://127.0.0.1:11434",
        timeout: float = 120.0,
        client: Any = None,
    ) -> None:

        if not model_name:
            raise ValueError(
                "model_name cannot be empty"
            )

        if timeout <= 0:
            raise ValueError(
                "timeout must be positive"
            )

        self.model_name = model_name

        self.client = (
            client
            if client is not None
            else Client(
                host=host,
                timeout=timeout,
            )
        )

    def describe(
        self,
        frame: np.ndarray,
    ) -> VLMDescription:

        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
        ):
            raise ValueError(
                "Expected BGR uint8 frame "
                "with shape (H, W, 3)"
            )

        success, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 75],
        )

        if not success:
            raise RuntimeError(
                "JPEG encoding failed"
            )

        try:
            response = self.client.generate(
                model=self.model_name,
                prompt=VLM_PROMPT,
                images=[encoded.tobytes()],
                options={
                    "temperature": 0,
                    "num_predict": 100,
                },
            )

            description = (
                response.response or ""
            ).strip()

            if not description:
                print(
                    "[VLM DEBUG]",
                    "model=", self.model_name,
                    "done_reason=",
                    getattr(response, "done_reason", None),
                    "eval_count=",
                    getattr(response, "eval_count", None),
                )

                raise ValueError(
                    "Empty caption"
                )

            if description.lower().startswith("ids:"):
                raise ValueError(
                    "Malformed caption"
                )

            if set(description) == {"*"}:
                raise ValueError(
                    "Invalid caption"
                )

            # Avoid storing excessively long captions.
            description = description[:500]

            return VLMDescription(
                status="completed",
                description=description,
                model=self.model_name,
                generated_at_utc=datetime.now(timezone.utc),
            )

        except Exception as exc:
            print(
                f"VLM error: "
                f"{type(exc).__name__}: {exc}"
            )

            return VLMDescription(
                status="failed",
                description=None,
                model=self.model_name,
            )
