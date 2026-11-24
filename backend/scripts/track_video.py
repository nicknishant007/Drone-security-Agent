
import argparse
from pathlib import Path

import cv2

from app.ingestion.video_source import VideoSource
from app.vision.tracker import YoloByteTracker


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Track objects using YOLO and ByteTrack"
    )

    parser.add_argument("video_path")
    parser.add_argument("--fps", type=float, default=3.0)
    parser.add_argument("--max-frames", type=int, default=90)

    args = parser.parse_args()

    if args.max_frames <= 0:
        parser.error("--max-frames must be positive")

    # One tracker for one continuous video session.
    tracker = YoloByteTracker(
        model_path="yolo11n.pt",
        confidence=0.10,
        image_size=640,
        device="cpu",
        tracker_config="bytetrack.yaml",
    )

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "tracked_video.mp4"

    writer = None

    try:
        with VideoSource(
            video_path=args.video_path,
            process_fps=args.fps,
        ) as source:

            # Save only frames selected by our VideoSource.
            # Their approximate playback FPS is process_fps.
            codec = cv2.VideoWriter_fourcc(*"mp4v")

            writer = cv2.VideoWriter(
                str(output_path),
                codec,
                source.process_fps,
                (source.width, source.height),
            )

            if not writer.isOpened():
                raise RuntimeError("VideoWriter could not open")

            for packet in source.frames():
                detections = tracker.track(packet.image)

                annotated = packet.image.copy()

                print(
                    f"Frame={packet.frame_id}, "
                    f"time={packet.video_offset_ms}ms"
                )

                for detection in detections:
                    x1, y1, x2, y2 = detection.bbox_xyxy

                    track_label = (
                        str(detection.track_id)
                        if detection.track_id is not None
                        else "untracked"
                    )

                    label = (
                        f"{detection.class_name} "
                        f"ID:{track_label} "
                        f"{detection.confidence:.2f}"
                    )

                    print(f"  {label}")

                    # Draw the detector's coordinates.
                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2,
                    )

                    cv2.putText(
                        annotated,
                        label,
                        (x1, max(15, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                    )

                writer.write(annotated)

                if packet.frame_id + 1 >= args.max_frames:
                    break
    finally:
        if writer is not None:
            writer.release()

    print(f"\nTracking completed: {output_path}")


if __name__ == "__main__":
    main()
