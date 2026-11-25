import argparse
from uuid import UUID

from app.core.config import settings
from app.storage.frame_index import SQLiteFrameIndex


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search frame-by-frame drone-security records"
    )

    parser.add_argument(
        "--run-id",
        required=True,
        type=UUID,
    )

    parser.add_argument(
        "--camera-id",
        default="dock-camera-01",
    )

    parser.add_argument(
        "--class-name",
        default=None,
    )

    parser.add_argument(
        "--track-id",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--start",
        type=float,
        default=None,
        help="Video start in seconds, inclusive",
    )

    parser.add_argument(
        "--end",
        type=float,
        default=None,
        help="Video end in seconds, exclusive",
    )

    args = parser.parse_args()

    index = SQLiteFrameIndex(settings.FRAME_INDEX_DB_URL)

    frames = index.search_frames(
        run_id=args.run_id,
        camera_id=args.camera_id,
        class_name=args.class_name,
        track_id=args.track_id,
        video_start_ms=(
            round(args.start * 1000)
            if args.start is not None
            else None
        ),
        video_end_ms=(
            round(args.end * 1000)
            if args.end is not None
            else None
        ),
    )

    print("\n" + "=" * 70)
    print("SQLITE FRAME SEARCH")
    print("=" * 70)

    print(f"Database: {index.path}")
    print(f"Run ID: {args.run_id}")
    print(f"Camera ID: {args.camera_id}")
    print(f"Matching frames: {len(frames)}")

    for frame in frames:
        print("\n" + "-" * 60)

        print(f"Frame ID: {frame.frame_id}")
        print(
            f"Video time: {frame.video_offset_ms / 1000:.2f}s"
        )
        print(f"Event timestamp: {frame.event_time_ms}")
        print(f"Detections: {len(frame.detections)}")

        for detection in frame.detections:
            print(
                f"  YOLO: {detection.class_name} | "
                f"Track: {detection.track_id} | "
                f"Confidence: {detection.confidence:.3f} | "
                f"Zone: {detection.zone_id}"
            )

        print(f"VLM status: {frame.vlm.status}")

        if frame.vlm.status == "completed":
            print(f"VLM caption: {frame.vlm.description}")

    print("\nQUERY COMPLETE")


if __name__ == "__main__":
    main()
