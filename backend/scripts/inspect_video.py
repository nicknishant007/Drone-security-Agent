
import argparse

from app.ingestion.video_source import VideoSource


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect a video using OpenCV"
    )

    parser.add_argument(
        "video_path",
        help="Path to the input video file",
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=3.0,
        help="Desired processing FPS (default: 3)",
    )

    args = parser.parse_args()

    with VideoSource(
        video_path=args.video_path,
        process_fps=args.fps,
    ) as source:

        print(f"Source FPS: {source.source_fps}")
        print(f"Processing FPS: {source.process_fps}")
        print(f"Resolution: {source.width}x{source.height}")
        print(f"Reported frames: {source.total_frames}")

        count = 0

        for packet in source.frames():
            print(
                f"Frame ID: {packet.frame_id} | "
                f"Source frame: {packet.source_frame_number} | "
                f"Video time: {packet.video_offset_ms} ms | "
                f"Shape: {packet.image.shape}"
            )

            count += 1

        print(f"Total processed frames: {count}")


if __name__ == "__main__":
    main()
