
import argparse
from pathlib import Path

import cv2

from app.ingestion.video_source import VideoSource
from app.vision.detector import YoloDetector


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run YOLO on a recorded video"
    )

    parser.add_argument(
        "video_path",
        help="Path to input video",
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=3.0,
        help="Frames processed per video second",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=30,
        help="Maximum number of sampled frames to process",
    )

    args = parser.parse_args()

    if args.max_frames <= 0:
        parser.error("--max-frames must be positive")

    detector = YoloDetector(
        model_path="yolo11n.pt",
        confidence=0.35,
        image_size=640,
        device="cpu",
    )

    output_dir = Path("outputs")
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with VideoSource(
        video_path=args.video_path,
        process_fps=args.fps,
    ) as source:

        for packet in source.frames():
            # packet.image is the NumPy frame from OpenCV.
            detections = detector.detect(packet.image)

            print(
                f"\nFrame: {packet.frame_id} | "
                f"Time: {packet.video_offset_ms} ms"
            )

            annotated = packet.image.copy()

            for detection in detections:
                print(
                    f"  {detection.class_name}: "
                    f"{detection.confidence:.2f} | "
                    f"bbox={detection.bbox_xyxy}"
                )

                x1, y1, x2, y2 = detection.bbox_xyxy

                # Draw YOLO's bounding box on a copy.
                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2,
                )

                label = (
                    f"{detection.class_name} "
                    f"{detection.confidence:.2f}"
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

            # Save a visual example from the first frame.
            if packet.frame_id == 0:
                path = output_dir / "detected_frame.jpg"

                if not cv2.imwrite(str(path), annotated):
                    raise RuntimeError(
                        "Could not save annotated frame"
                    )

            if packet.frame_id + 1 >= args.max_frames:
                break

    print("\nYOLO processing complete.")


if __name__ == "__main__":
    main()
