import argparse
from datetime import UTC, datetime
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

from app.context.context_manager import ContextManager
from app.core.config import settings
from app.ingestion.video_source import VideoSource
from app.pipeline.frame_processor import FrameProcessor
from app.pipeline.window_workflow import WindowWorkflow
from app.simulation.telemetry import TelemetrySimulator
from app.storage.frame_index import SQLiteFrameIndex
from app.vision.tracker import YoloByteTracker
from app.vision.vlm_provider import (
    LocalOllamaVLMProvider,
    MockVLMProvider,
)
from app.vision.vlm_scheduler import VLMSampler


def display_context_window(window, window_number: int) -> None:
    """Print the aggregated observations in a completed window."""

    print("\n" + "=" * 70)
    print(f"CONTEXT WINDOW #{window_number}")
    print("=" * 70)

    print(f"Window ID: {window.window_id}")
    print(f"Run ID: {window.run_id}")
    print(f"Camera ID: {window.camera_id}")

    print(
        f"Video interval: "
        f"{window.video_start_offset_ms / 1000:.1f}s "
        f"to {window.video_end_offset_ms / 1000:.1f}s"
    )

    print(f"Start UTC: {window.window_start_utc}")
    print(f"End UTC: {window.window_end_utc}")
    print(f"Partial window: {window.is_partial}")

    print(f"\nFrames processed: {window.frame_count}")
    print(f"Total detections: {window.total_detections}")
    print(f"Object counts: {window.object_counts}")
    print(f"Tracked objects: {len(window.tracks)}")
    print(f"VLM captions: {len(window.vlm_captions)}")

    print("\nTELEMETRY SUMMARY:")
    print(window.telemetry_summary)

    print("\nTRACK SUMMARIES:")
    for track in window.tracks[:10]:
        print(
            f"  Track ID: {track.track_id} | "
            f"Class: {track.object_class} | "
            f"First: {track.first_seen_ms}ms | "
            f"Last: {track.last_seen_ms}ms | "
            f"Detections: {track.detection_count}"
        )

    if len(window.tracks) > 10:
        print(
            f"  ... and {len(window.tracks) - 10} more tracks"
        )

    print("\nVLM DESCRIPTIONS:")
    for caption in window.vlm_captions:
        print(
            f"  [{caption.video_offset_ms / 1000:.1f}s] "
            f"{caption.description}"
        )

    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Process and analyze a drone-security video"
    )

    parser.add_argument(
        "video_path",
        help="Path to the input video",
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=3.0,
        help="Sampled frames per video second",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame limit. Omit for full video.",
    )

    parser.add_argument(
        "--window-seconds",
        type=int,
        default=None,
        help="Context window size; overrides settings.",
    )

    parser.add_argument(
        "--run-id",
        help="Optional run UUID",
    )

    args = parser.parse_args()

    if args.fps <= 0:
        parser.error("--fps must be positive")

    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")

    window_seconds = (
        args.window_seconds
        if args.window_seconds is not None
        else settings.CONTEXT_WINDOW_SECONDS
    )

    if window_seconds <= 0:
        parser.error("--window-seconds must be positive")

    camera_id = "dock-camera-01"
    video_path = Path(args.video_path).resolve()

    if not video_path.is_file():
        parser.error(f"Video file not found: {video_path}")

    video_stat = video_path.stat()

    stable_identity = (
        f"{video_path}:"
        f"{video_stat.st_size}:"
        f"{video_stat.st_mtime_ns}:"
        f"{camera_id}"
    )

    run_id = (
        UUID(args.run_id)
        if args.run_id
        else uuid5(NAMESPACE_URL, stable_identity)
    )

    # Simulated start time, not actual video recording time.
    recording_start = datetime.now(UTC)

    # ---------------------------------------------------
    # STEP 1: Initialize computer-vision components
    # ---------------------------------------------------

    tracker = YoloByteTracker(
        model_path="yolo11n.pt",
        confidence=0.10,
        image_size=640,
        device="cpu",
    )

    sampler = VLMSampler(
        interval_seconds=settings.VLM_INTERVAL_SECONDS,
        min_gap_seconds=settings.VLM_MIN_GAP_SECONDS,
    )

    if settings.VLM_PROVIDER == "ollama":
        vlm = LocalOllamaVLMProvider(
            model_name=settings.VLM_MODEL,
            host=settings.OLLAMA_URL,
            timeout=settings.VLM_TIMEOUT_SECONDS,
        )

    elif settings.VLM_PROVIDER == "mock":
        vlm = MockVLMProvider()

    else:
        raise ValueError(
            f"Unsupported VLM provider: {settings.VLM_PROVIDER}"
        )

    telemetry = TelemetrySimulator(
        initial_battery_pct=100.0,
        battery_drain_per_minute=0.1,
    )

    processor = FrameProcessor(
        tracker=tracker,
        sampler=sampler,
        vlm_provider=vlm,
        telemetry_simulator=telemetry,
        run_id=run_id,
        camera_id=camera_id,
        recording_start_utc=recording_start,
    )

    # ---------------------------------------------------
    # STEP 2: Initialize context and storage components
    # ---------------------------------------------------

    context = ContextManager(
        window_seconds=window_seconds
    )

    frame_index = SQLiteFrameIndex(
        settings.FRAME_INDEX_DB_URL
    )

    # ---------------------------------------------------
    # STEP 3: Initialize LangGraph exactly once
    # ---------------------------------------------------

    workflow = WindowWorkflow()

    observations = 0
    windows = 0
    total_window_frames = 0
    workflow_successes = 0
    workflow_failures = 0
    storage_saved = 0
    storage_failed = 0

    def process_completed_window(window) -> None:
        """
        Execute the graph for one completed window.
        Used for both regular and EOF-flushed windows.
        """
        nonlocal windows
        nonlocal total_window_frames
        nonlocal workflow_successes
        nonlocal workflow_failures
        nonlocal storage_saved
        nonlocal storage_failed

        windows += 1
        total_window_frames += window.frame_count

        display_context_window(
            window,
            window_number=windows,
        )

        try:
            final_state = workflow.execute(window)
            workflow_successes += 1

            storage_result = final_state.get(
                "storage_result"
            ) or {}

            storage_status = storage_result.get(
                "status",
                "unknown",
            )

            if storage_status == "saved":
                storage_saved += 1
            else:
                storage_failed += 1

            print(
                f"[GRAPH COMPLETED] "
                f"window={window.window_id} "
                f"status={final_state.get('status')} "
                f"storage={storage_status}"
            )

            if storage_status != "saved":
                print(
                    "[STORAGE WARNING]",
                    storage_result,
                )

        except Exception as exc:
            workflow_failures += 1

            print(
                f"[GRAPH FAILED] "
                f"window={window.window_id} "
                f"error={type(exc).__name__}: {exc}"
            )

    # ---------------------------------------------------
    # STEP 4: Process the video frame by frame
    # ---------------------------------------------------

    print("\n" + "=" * 70)
    print("DRONE SECURITY - END-TO-END PIPELINE")
    print("=" * 70)

    print(f"Video: {video_path}")
    print(f"Run ID: {run_id}")
    print(f"Camera ID: {camera_id}")
    print(f"Recording start (simulated): {recording_start}")
    print(f"Processing FPS: {args.fps}")
    print(f"Context window: {window_seconds} seconds")
    print(f"Max frames: {args.max_frames or 'Entire video'}")
    print(f"VLM provider: {settings.VLM_PROVIDER}")
    print("=" * 70)

    with VideoSource(
        video_path=str(video_path),
        process_fps=args.fps,
    ) as source:

        print(f"Source FPS: {source.source_fps}")
        print(f"Resolution: {source.width}x{source.height}")

        for packet in source.frames():

            # OpenCV -> YOLO -> VLM -> Telemetry.
            observation = processor.process(packet)

            observations += 1

            # Save searchable frame observations to SQLite.
            frame_index.save_frame(observation)

            # Add current observation to its context window.
            completed_windows = context.add(observation)

            # Run LangGraph when a window is completed.
            for window in completed_windows:
                process_completed_window(window)

            # Lightweight progress logging.
            if observations % 30 == 0:
                print(
                    f"[PROGRESS] "
                    f"Frames={observations} | "
                    f"Video={observation.video_offset_ms / 1000:.1f}s | "
                    f"Detections={len(observation.detections)} | "
                    f"VLM={observation.vlm.status}"
                )

            if (
                args.max_frames is not None
                and observations >= args.max_frames
            ):
                print("\nFrame limit reached.")
                break

    # ---------------------------------------------------
    # STEP 5: Flush final partial window
    # ---------------------------------------------------

    remaining_windows = context.flush(
        run_id=run_id,
        camera_id=camera_id,
    )

    for window in remaining_windows:
        process_completed_window(window)

    # ---------------------------------------------------
    # STEP 6: Final verification
    # ---------------------------------------------------

    print("\n" + "=" * 70)
    print("VIDEO PROCESSING SUMMARY")
    print("=" * 70)

    print(f"Run ID: {run_id}")
    print(f"Camera ID: {camera_id}")

    print(f"Processed observations: {observations}")
    print(f"Frames in context windows: {total_window_frames}")
    print(f"Context windows processed: {windows}")

    print(f"Graph executions succeeded: {workflow_successes}")
    print(f"Graph executions failed: {workflow_failures}")

    print(f"Qdrant summaries saved: {storage_saved}")
    print(f"Qdrant storage unsuccessful: {storage_failed}")

    print(f"SQLite database: {frame_index.path}")

    if observations == total_window_frames:
        print("PASS: Every processed frame was included.")
    else:
        print(
            "FAIL: Frame count mismatch! "
            f"Difference={observations - total_window_frames}"
        )

    if windows == workflow_successes and storage_saved == windows:
        print("PASS: All windows summarized and stored.")
    else:
        print(
            "WARNING: Some windows were not "
            "summarized or stored successfully."
        )

    print("=" * 70)


if __name__ == "__main__":
    main()
