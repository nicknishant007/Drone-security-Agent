import argparse

from app.ingestion.video_source import VideoSource
from app.vision.vlm_provider import LocalOllamaVLMProvider
from app.vision.vlm_scheduler import VLMSampler


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("video_path")
    parser.add_argument(
        "--fps",
        type=float,
        default=3.0,
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=30.0,
    )

    args = parser.parse_args()

    vlm = LocalOllamaVLMProvider(
        model_name="moondream:latest",
    )

    # For a short video, we can reduce the interval.
    sampler = VLMSampler(
        interval_seconds=args.interval,
        min_gap_seconds=0,
    )

    with VideoSource(
        video_path=args.video_path,
        process_fps=args.fps,
    ) as source:

        for packet in source.frames():

            if not sampler.should_sample(
                packet.video_offset_ms
            ):
                continue

            print(
                f"\nAnalyzing video at "
                f"{packet.video_offset_ms / 1000:.2f}s"
            )

            result = vlm.describe(packet.image)

            print(f"Status: {result.status}")
            print(f"Description: {result.description}")


if __name__ == "__main__":
    main()