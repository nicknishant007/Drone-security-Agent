import argparse
from datetime import UTC, datetime
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

import os
from dotenv import load_dotenv

from app.context.context_manager import ContextManager
from app.agents.summarizer_agent import SummarizerAgent
from app.llm.ollama_provider import OllamaLLMProvider
from app.core.config import settings
from app.ingestion.video_source import VideoSource
from app.pipeline.frame_processor import FrameProcessor
from app.rules.rule_engine import SecurityRuleEngine
from app.simulation.telemetry import TelemetrySimulator
from app.storage.frame_index import SQLiteFrameIndex
from app.vision.tracker import YoloByteTracker
from app.vision.vlm_provider import (
    LocalOllamaVLMProvider,
    MockVLMProvider,
)
from app.vision.vlm_scheduler import VLMSampler


def main() -> None:
    parser = argparse.ArgumentParser(description="Process a drone-security video")

    parser.add_argument(
        "video_path",
        help="Path to the input video",
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=3.0,
        help="Number of frames to process per video second",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=60,
        help="Maximum number of sampled frames to process",
    )
    parser.add_argument(
        "--run-id",
        help="Optional stable UUID. By default, the input file identity determines the run ID.",
    )

    args = parser.parse_args()

    if args.max_frames <= 0:
        parser.error("--max-frames must be positive")

    if args.fps <= 0:
        parser.error("--fps must be positive")

    camera_id = "dock-camera-01"
    video_path = Path(args.video_path).resolve()
    video_stat = video_path.stat()
    stable_identity = f"{video_path}:{video_stat.st_size}:{video_stat.st_mtime_ns}:{camera_id}"
    run_id = UUID(args.run_id) if args.run_id else uuid5(NAMESPACE_URL, stable_identity)

    # This is a simulated recording start time.
    # It is NOT the actual recording time of the video.
    recording_start = datetime.now(UTC)

    # YOLO + ByteTrack.
    # Load the model only once.
    tracker = YoloByteTracker(
        model_path="yolo11n.pt",
        confidence=0.10,
        image_size=640,
        device="cpu",
    )

    # Decide which frames are sent to Moondream.
    sampler = VLMSampler(
        interval_seconds=settings.VLM_INTERVAL_SECONDS,
        min_gap_seconds=settings.VLM_MIN_GAP_SECONDS,
    )

    # Select the configured local VLM provider.
    if settings.VLM_PROVIDER == "ollama":
        vlm = LocalOllamaVLMProvider(
            model_name=settings.VLM_MODEL,
            host=settings.OLLAMA_URL,
            timeout=settings.VLM_TIMEOUT_SECONDS,
        )

    elif settings.VLM_PROVIDER == "mock":
        vlm = MockVLMProvider()

    else:
        raise ValueError(f"Unsupported VLM provider: {settings.VLM_PROVIDER}")

    # Simulated drone telemetry.
    telemetry = TelemetrySimulator(
        initial_battery_pct=100.0,
        battery_drain_per_minute=0.1,
    )

    # FrameProcessor combines the data.
    # It does not save individual frames in Qdrant.
    processor = FrameProcessor(
        tracker=tracker,
        sampler=sampler,
        vlm_provider=vlm,
        telemetry_simulator=telemetry,
        run_id=run_id,
        camera_id=camera_id,
        recording_start_utc=recording_start,
    )

    context = ContextManager(settings.CONTEXT_WINDOW_SECONDS)
    frame_index = SQLiteFrameIndex(settings.FRAME_INDEX_DB_URL)
    rule_engine = SecurityRuleEngine(
        low_battery_pct=settings.LOW_BATTERY_ALERT_PCT,
        restricted_zones=set(settings.RESTRICTED_ZONES),
    )
    observations = 0
    windows = 0
    workflow_errors = 0

    print("\nStarting Drone Security Video Processing")
    print(f"Run ID: {run_id}")
    print(f"Camera ID: {camera_id}")
    print(f"Recording start (simulated): {recording_start}")
    print(f"VLM provider: {settings.VLM_PROVIDER}")
    print("-" * 60)

    with VideoSource(
        video_path=args.video_path,
        process_fps=args.fps,
    ) as source:
        print(f"Source FPS: {source.source_fps}")
        print(f"Processing FPS: {source.process_fps}")
        print(f"Resolution: {source.width}x{source.height}")
        print("-" * 60)

        for packet in source.frames():
            # Combine YOLO, tracking, telemetry and VLM.
            observation = processor.process(packet)

            # Persist frame metadata and feed the context window.
            observations += 1
            frame_index.save_frame(observation)
            events = rule_engine.evaluate(observation)
            for event in events:
                frame_index.save_event(event)
                print(f"RULE ALERT {event.severity}: {event.description}")
            event_payloads = [
                event.model_dump(mode="json")
                | {"video_offset_ms": observation.video_offset_ms}
                for event in events
            ]
            for window in context.add(observation, events=event_payloads):
                windows += 1
                result = execute_window(window)
                workflow_errors += len(result.get("errors", []))
                print(
                    f"Closed window {window.window_id} status={result.get('status')} storage={result.get('storage_result')}"
                )

            print(
                f"Frame={observation.frame_id} | "
                f"Video time={observation.video_offset_ms}ms | "
                f"Detections={len(observation.detections)} | "
                f"Battery={observation.telemetry.battery_pct}% | "
                f"VLM={observation.vlm.status}"
            )

            # Display detected objects and their track IDs.
            for detection in observation.detections:
                print(
                    f"  Object: {detection.class_name} | "
                    f"Confidence: {detection.confidence:.2f} | "
                    f"Track ID: {detection.track_id}"
                )

            # Print only usable VLM captions.
            if observation.vlm.description:
                print(f"  VLM Caption: {observation.vlm.description}")

            if observations >= args.max_frames:
                break

    # Explicit EOF flush creates the short-video partial window.
    for window in context.flush(run_id=run_id, camera_id=camera_id):
        windows += 1
        result = execute_window(window)
        workflow_errors += len(result.get("errors", []))
        print(
            f"Flushed partial window {window.window_id} status={result.get('status')} storage={result.get('storage_result')}"
        )

    print("\n" + "=" * 60)
    print("VIDEO PROCESSING SUMMARY")
    print("=" * 60)

    print(f"Processed observations indexed in SQLite: {observations}")

    print(f"Run ID: {run_id}")
    print(f"Camera ID: {camera_id}")
    print(f"Context windows processed: {windows}")
    print(f"Workflow errors: {workflow_errors}")
    print(f"Frame index DB: {settings.FRAME_INDEX_DB_URL}")


if __name__ == "__main__":
    main()
