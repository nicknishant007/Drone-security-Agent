
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterator

import cv2
import numpy as np


@dataclass
class VideoFrame:
    """
    One sampled frame and its metadata.

    image contains actual pixel data, not JSON.
    """

    frame_id: int
    source_frame_number: int
    video_offset_ms: int
    image: np.ndarray


class VideoSource:
    """
    Reads a recorded video sequentially using OpenCV.

    Only selected frames are returned to the caller.
    """

    def __init__(
        self,
        video_path: str | Path,
        process_fps: float = 3.0,
    ) -> None:

        self.video_path = Path(video_path)

        if not self.video_path.is_file():
            raise FileNotFoundError(
                f"Video not found: {self.video_path}"
            )

        if process_fps <= 0:
            raise ValueError("process_fps must be positive")

        self.capture = cv2.VideoCapture(
            str(self.video_path)
        )

        if not self.capture.isOpened():
            raise RuntimeError(
                f"Cannot open video: {self.video_path}"
            )

        self.source_fps = self.capture.get(
            cv2.CAP_PROP_FPS
        )

        # This basic reader requires known source FPS.
        if not np.isfinite(self.source_fps) or self.source_fps <= 0:
            self.capture.release()
            raise ValueError("Video has invalid FPS metadata")

        # Never request a sampling rate above source FPS.
        self.process_fps = min(
            process_fps,
            self.source_fps,
        )

        self.width = int(
            self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        self.height = int(
            self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        self.total_frames = int(
            self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

    def frames(self) -> Iterator[VideoFrame]:
        """
        Yield frames at approximately process_fps.

        Uses the source frame number and FPS for
        estimated video-relative timestamps.
        """

        source_index = 0
        processed_id = 0

        # Time between two sampled frames, in seconds.
        sample_interval = 1.0 / self.process_fps
        next_sample_time = 0.0

        while True:
            success, image = self.capture.read()

            if not success:
                break

            # First source frame occurs at time 0.
            current_time = source_index / self.source_fps

            if current_time + 1e-9 >= next_sample_time:
                yield VideoFrame(
                    frame_id=processed_id,
                    source_frame_number=source_index,
                    video_offset_ms=round(
                        current_time * 1000
                    ),
                    image=image,
                )

                processed_id += 1

                # Move forward one sampling interval.
                next_sample_time += sample_interval

            source_index += 1

    def close(self) -> None:
        """Release the underlying video capture."""
        self.capture.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
