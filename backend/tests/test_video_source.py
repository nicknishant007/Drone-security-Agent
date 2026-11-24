
import cv2
import numpy as np
import pytest

from app.ingestion.video_source import VideoSource


def test_video_frame_sampling(tmp_path):
    # A temporary AVI video for reproducible testing.
    video_path = tmp_path / "sample.avi"

    width = 320
    height = 240
    source_fps = 10
    total_frames = 20

    codec = cv2.VideoWriter_fourcc(*"MJPG")

    writer = cv2.VideoWriter(
        str(video_path),
        codec,
        source_fps,
        (width, height),
    )

    if not writer.isOpened():
        pytest.skip("MJPG encoder unavailable on this system")

    try:
        for index in range(total_frames):
            # Synthetic image; no real camera required.
            image = np.full(
                (height, width, 3),
                index * 10,
                dtype=np.uint8,
            )

            writer.write(image)
    finally:
        writer.release()

    with VideoSource(
        video_path=video_path,
        process_fps=2,
    ) as source:

        frames = list(source.frames())

    # 20 frames at 10 FPS = 2 seconds.
    # Sampling 2 frames/sec = 4 frames.
    assert len(frames) == 4

    assert [f.frame_id for f in frames] == [
        0, 1, 2, 3
    ]

    assert [f.source_frame_number for f in frames] == [
        0, 5, 10, 15
    ]

    assert [f.video_offset_ms for f in frames] == [
        0, 500, 1000, 1500
    ]

    assert frames[0].image.shape == (
        240, 320, 3
    )


def test_invalid_video_path(tmp_path):
    invalid_path = tmp_path / "missing.mp4"

    with pytest.raises(FileNotFoundError):
        VideoSource(invalid_path)


def test_invalid_processing_fps(tmp_path):
    video_path = tmp_path / "dummy.mp4"
    video_path.touch()

    with pytest.raises(ValueError):
        VideoSource(video_path, process_fps=0)
