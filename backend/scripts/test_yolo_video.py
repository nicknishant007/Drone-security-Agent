from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

from app.ingestion.video_source import VideoSource


VIDEO_PATH = "../data/videos/sample.mp4"
PROCESS_FPS = 3.0

model = YOLO("yolo11n.pt")

output_dir = Path("outputs/yolo_frames")
output_dir.mkdir(parents=True, exist_ok=True)

total_frames = 0
total_detections = 0
class_counts = Counter()

with VideoSource(
    video_path=VIDEO_PATH,
    process_fps=PROCESS_FPS,
) as source:

    print(f"Source FPS: {source.source_fps}")
    print(f"Processing FPS: {source.process_fps}")
    print(f"Source frames: {source.total_frames}")

    for packet in source.frames():

        # YOLO inference on one sampled NumPy frame.
        result = model.predict(
            source=packet.image,
            conf=0.10,
            imgsz=640,
            device="cpu",
            verbose=False,
        )[0]

        total_frames += 1
        frame_detections = len(result.boxes)
        total_detections += frame_detections

        print(
            f"Frame={packet.frame_id} | "
            f"Time={packet.video_offset_ms / 1000:.2f}s | "
            f"Detections={frame_detections}"
        )

        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = result.names[class_id]
            confidence = float(box.conf.item())

            class_counts[class_name] += 1

            print(
                f"  {class_name}: {confidence:.2f}"
            )

        # Save an annotated image approximately every 5 seconds.
        if packet.frame_id % 15 == 0:
            output_path = (
                output_dir / f"frame_{packet.frame_id:03d}.jpg"
            )

            cv2.imwrite(
                str(output_path),
                result.plot(),
            )

print("\n" + "=" * 45)
print("YOLO VIDEO TEST SUMMARY")
print("=" * 45)

print(f"Frames processed: {total_frames}")
print(f"Total detections: {total_detections}")

for class_name, count in class_counts.items():
    print(f"{class_name}: {count}")