from pathlib import Path

import cv2

video_path = Path("../data/videos/sample.mp4")
output_dir = Path("../data/images/video_frames")
output_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Cannot open video")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    cap.release()
    raise RuntimeError("Invalid video FPS")

for seconds in (0, 5, 10):
    frame_number = round(seconds * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    success, frame = cap.read()

    if success:
        output = output_dir / f"frame_{seconds}s.jpg"
        cv2.imwrite(str(output), frame)
        print(f"Saved: {output}")

cap.release()