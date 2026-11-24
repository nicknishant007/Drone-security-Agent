
import argparse

from app.core.config import settings
from app.ingestion.video_source import VideoSource
from app.vision.tracker import YoloByteTracker
from app.vision.vlm_provider import (
    MockVLMProvider,
    LocalOllamaVLMProvider,
)
from app.vision.vlm_scheduler import VLMSampler


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run tracking and local VLM captioning"
    )

    parser.add_argument("video_path")
    parser.add_argument("--fps", type=float, default=3.0)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=90,
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=settings.VLM_INTERVAL_SECONDS,
    )

    args = parser.parse_args()

    if args.max_frames <= 0:
        parser.error("--max-frames must be positive")

    # YOLO + ByteTrack loads once.
    tracker = YoloByteTracker()

    sampler = VLMSampler(
        interval_seconds=args.interval,
        min_gap_seconds=settings.VLM_MIN_GAP_SECONDS,
    )

    # Select the provider once for this processing session.
    if settings.VLM_PROVIDER == "ollama":
        provider = LocalOllamaVLMProvider(
            model_name=settings.VLM_MODEL,
            host=settings.OLLAMA_URL,
            timeout=settings.VLM_TIMEOUT_SECONDS,
        )

    elif settings.VLM_PROVIDER == "mock":
        provider = MockVLMProvider()

    else:
        raise ValueError("Unsupported VLM provider")

    with VideoSource(
        video_path=args.video_path,
        process_fps=args.fps,
    ) as source:

        for packet in source.frames():
            # Detect and track every selected processing frame.
            detections = tracker.track(packet.image)

            print(
                f"Frame {packet.frame_id} | "
                f"Time {packet.video_offset_ms} ms | "
                f"Detections {len(detections)}"
            )

            # Caption only periodically selected frames.
            if sampler.should_sample(
                packet.video_offset_ms
            ):
                result = provider.describe(packet.image)

                print(f"  VLM status: {result.status}")

                if result.description:
                    print(f"  Caption: {result.description}")

            if packet.frame_id + 1 >= args.max_frames:
                break


if __name__ == "__main__":
    main()
