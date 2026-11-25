import argparse
from statistics import mean
from time import perf_counter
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


def display_context_window(window, number: int) -> None:
    print("\n" + "=" * 70)
    print(f"CONTEXT WINDOW #{number}")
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

    print("\nVLM DESCRIPTIONS:")
    for caption in window.vlm_captions:
        print(
            f"  [{caption.video_offset_ms / 1000:.1f}s] "
            f"{caption.description}"
        )

    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Process drone-security video"
    )

    parser.add_argument("video_path")

    parser.add_argument(
        "--fps",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--window-seconds",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--run-id",
        type=UUID,
        default=None,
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
        args.run_id
        if args.run_id is not None
        else uuid5(NAMESPACE_URL, stable_identity)
    )

    recording_start = datetime.now(UTC)
    run_started = perf_counter()

    # -------------------------------------------
    # 1. Vision components
    # -------------------------------------------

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

    # -------------------------------------------
    # 2. Frame index and Context Manager
    # -------------------------------------------

    frame_index = SQLiteFrameIndex(
        settings.FRAME_INDEX_DB_URL
    )

    context = ContextManager(
        window_seconds=window_seconds
    )

    # -------------------------------------------
    # 3. LangGraph enabled automatically for every completed window
    # -------------------------------------------

    workflow = WindowWorkflow()

    # -------------------------------------------
    # 4. Counters
    # -------------------------------------------

    observations = 0
    total_detections = 0

    vlm_completed = 0
    vlm_failed = 0
    vlm_skipped = 0

    windows = 0
    total_window_frames = 0

    workflow_successes = 0
    workflow_failures = 0
    storage_saved = 0
    storage_failed = 0

    # Wall-clock duration samples (seconds).
    frame_processing_times = []
    sqlite_save_times = []
    context_add_times = []
    graph_execution_times = []

    # -------------------------------------------
    # 5. Context window handler
    # -------------------------------------------

    def process_completed_window(window) -> None:
        nonlocal windows
        nonlocal total_window_frames
        nonlocal workflow_successes
        nonlocal workflow_failures
        nonlocal storage_saved
        nonlocal storage_failed

        windows += 1
        total_window_frames += window.frame_count

        display_context_window(window, windows)

        graph_started = perf_counter()
        try:
            final_state = workflow.execute(window)
            workflow_successes += 1

            storage_result = (
                final_state.get("storage_result") or {}
            )

            storage_status = storage_result.get(
                "status", "unknown"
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

        except Exception as exc:
            workflow_failures += 1

            print(
                f"[GRAPH FAILED] "
                f"window={window.window_id} "
                f"error={type(exc).__name__}: {exc}"
            )
        finally:
            elapsed = perf_counter() - graph_started
            graph_execution_times.append(elapsed)
            print(f"[LATENCY] LangGraph + downstream work: {elapsed:.3f}s")

    # -------------------------------------------
    # 6. Process video
    # -------------------------------------------

    print("\n" + "=" * 70)
    print("DRONE SECURITY - VIDEO PIPELINE")
    print("=" * 70)
    print(f"Video: {video_path}")
    print(f"Run ID: {run_id}")
    print(f"Camera ID: {camera_id}")
    print(f"Recording start (simulated): {recording_start}")
    print(f"Processing FPS: {args.fps}")
    print(f"Context window: {window_seconds}s")
    print(f"VLM interval: {settings.VLM_INTERVAL_SECONDS}s")
    print(f"Max frames: {args.max_frames or 'Entire video'}")
    print(f"VLM provider: {settings.VLM_PROVIDER}")
    print("LangGraph: ENABLED (automatic)")
    print("=" * 70)

    with VideoSource(
        video_path=str(video_path),
        process_fps=args.fps,
    ) as source:

        print(f"Source FPS: {source.source_fps}")
        print(f"Resolution: {source.width}x{source.height}")

        for packet in source.frames():

            # Measures YOLO + tracking + sampled VLM + telemetry, together.
            frame_started = perf_counter()
            observation = processor.process(packet)
            frame_processing_times.append(perf_counter() - frame_started)

            observations += 1
            total_detections += len(observation.detections)

            if observation.vlm.status == "completed":
                vlm_completed += 1

                if observation.vlm.description:
                    print(
                        f"\n[VLM CAPTION] "
                        f"{observation.video_offset_ms / 1000:.1f}s: "
                        f"{observation.vlm.description}"
                    )

            elif observation.vlm.status == "failed":
                vlm_failed += 1

            else:
                vlm_skipped += 1

            # BRANCH A: Save full observation to SQLite.
            # Includes YOLO detections, ByteTrack IDs, VLM and telemetry.
            sqlite_started = perf_counter()
            frame_index.save_frame(observation)
            sqlite_save_times.append(perf_counter() - sqlite_started)

            # BRANCH B: Aggregate the same observation for LangGraph.
            context_started = perf_counter()
            completed_windows = context.add(observation)
            context_add_times.append(perf_counter() - context_started)

            for window in completed_windows:
                process_completed_window(window)

            if observations % 10 == 0:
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

    # -------------------------------------------
    # 7. Flush remaining context
    # -------------------------------------------

    remaining_windows = context.flush(
        run_id=run_id,
        camera_id=camera_id,
    )

    for window in remaining_windows:
        process_completed_window(window)

    # -------------------------------------------
    # 8. Verify SQLite storage
    # -------------------------------------------

    with frame_index._connect() as db:
        persisted_frames = db.execute(
            """
            SELECT COUNT(*)
            FROM frames
            WHERE run_id = ? AND camera_id = ?
            """,
            (str(run_id), camera_id),
        ).fetchone()[0]

        persisted_detections = db.execute(
            """
            SELECT COUNT(*)
            FROM detections
            WHERE run_id = ? AND camera_id = ?
            """,
            (str(run_id), camera_id),
        ).fetchone()[0]

        persisted_captions = db.execute(
            """
            SELECT COUNT(*)
            FROM frames
            WHERE run_id = ? AND camera_id = ?
              AND json_extract(
                  payload, '$.vlm.status'
              ) = 'completed'
            """,
            (str(run_id), camera_id),
        ).fetchone()[0]

    # -------------------------------------------
    # 9. Final summary
    # -------------------------------------------

    print("\n" + "=" * 70)
    print("VIDEO PROCESSING SUMMARY")
    print("=" * 70)

    print(f"Run ID: {run_id}")
    print(f"Processed observations: {observations}")
    print(f"Total YOLO detections: {total_detections}")
    print(f"VLM completed: {vlm_completed}")
    print(f"VLM failed: {vlm_failed}")
    print(f"VLM skipped: {vlm_skipped}")

    print(f"SQLite frames stored: {persisted_frames}")
    print(f"SQLite detections stored: {persisted_detections}")
    print(f"SQLite VLM captions stored: {persisted_captions}")

    print(f"Context windows processed: {windows}")
    print(f"Frames in context windows: {total_window_frames}")

    if workflow is not None:
        print(f"Graph executions succeeded: {workflow_successes}")
        print(f"Graph executions failed: {workflow_failures}")
        print(f"Qdrant summaries saved: {storage_saved}")
        print(f"Qdrant storage unsuccessful: {storage_failed}")

    print(f"SQLite database: {frame_index.path}")

    if observations == total_window_frames:
        print("PASS: Every frame included in context windows.")
    else:
        print("FAIL: Context frame accounting mismatch.")

    # This comparison assumes a fresh run ID.
    if persisted_frames == observations:
        print("PASS: SQLite frame count matches processed frames.")
    else:
        print(
            "WARNING: SQLite frame count differs. "
            "The run ID may contain previous processing results."
        )

    if persisted_detections == total_detections:
        print("PASS: SQLite detection count matches.")
    else:
        print(
            "WARNING: Detection count differs. "
            "Check duplicate tracking IDs or reused run IDs."
        )

    if persisted_captions == vlm_completed:
        print("PASS: SQLite VLM captions match.")
    else:
        print("WARNING: SQLite VLM count differs.")

    print("=" * 70)

    # Wall-clock measurements, NOT simulated video time or live alert SLA.
    total_wall = perf_counter() - run_started
    video_span_seconds = (
        observation.video_offset_ms / 1000
        if observations else 0.0
    )
    print("\n" + "=" * 70)
    print("WALL-CLOCK LATENCY REPORT")
    print("=" * 70)

    def report(name: str, samples: list[float]) -> None:
        if not samples:
            print(f"{name}: no samples")
            return
        ordered = sorted(samples)
        p95 = ordered[max(0, (95 * len(ordered) + 99) // 100 - 1)]
        print(
            f"{name}: count={len(samples)} "
            f"avg={mean(samples):.3f}s "
            f"p95={p95:.3f}s "
            f"max={max(samples):.3f}s "
            f"total={sum(samples):.3f}s"
        )

    report("Frame processor (YOLO + sampled VLM)", frame_processing_times)
    report("SQLite save per frame", sqlite_save_times)
    report("Context add per frame", context_add_times)
    report("LangGraph + alert/storage per window", graph_execution_times)
    print(f"Total script wall time: {total_wall:.3f}s")
    print(f"Last sampled video offset: {video_span_seconds:.3f}s")
    print(
        "NOTE: This measures processing time on your PC. "
        "It is NOT a live incident-to-alert latency measurement."
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
