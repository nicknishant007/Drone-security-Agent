
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from app.schemas.observations import FrameObservation


class SQLiteFrameIndex:
    """SQLite index for frame observations, detections, and events."""

    def __init__(
        self,
        database_url: str = "sqlite:///../data/drone_security.db",
    ):
        path = database_url.removeprefix("sqlite:///")
        self.path = Path(path)

        if not self.path.is_absolute():
            self.path = (
                Path(__file__).resolve().parents[2] / self.path
            ).resolve()

        self.path.parent.mkdir(parents=True, exist_ok=True)

        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS frames (
                    run_id TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    frame_id INTEGER NOT NULL,
                    event_time_ms INTEGER NOT NULL,
                    video_offset_ms INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (run_id, camera_id, frame_id)
                );

                CREATE TABLE IF NOT EXISTS detections (
                    run_id TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    frame_id INTEGER NOT NULL,
                    class_name TEXT NOT NULL,
                    track_id INTEGER,
                    zone_id TEXT,
                    confidence REAL NOT NULL,
                    PRIMARY KEY (
                        run_id, camera_id, frame_id,
                        class_name, track_id
                    )
                );

                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    started_at_utc TEXT NOT NULL,
                    triggered_at_utc TEXT NOT NULL,
                    payload TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_frames_time
                ON frames(event_time_ms);

                CREATE INDEX IF NOT EXISTS idx_frames_run_offset
                ON frames(run_id, camera_id, video_offset_ms);

                CREATE INDEX IF NOT EXISTS idx_detections_class
                ON detections(class_name);

                CREATE INDEX IF NOT EXISTS idx_detections_track
                ON detections(track_id);
                """
            )

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(str(self.path), timeout=10)
        db.row_factory = sqlite3.Row

        try:
            with db:
                yield db
        finally:
            db.close()

    def save_frame(self, frame: FrameObservation) -> None:
        """Save the complete frame and its searchable YOLO detections."""

        run_id = str(frame.run_id)
        camera_id = frame.camera_id
        frame_id = frame.frame_id

        with self._connect() as db:
            db.execute(
                """
                INSERT OR REPLACE INTO frames (
                    run_id, camera_id, frame_id,
                    event_time_ms, video_offset_ms, payload
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    camera_id,
                    frame_id,
                    frame.event_time_ms,
                    frame.video_offset_ms,
                    frame.model_dump_json(),
                ),
            )

            # Refresh detections when this frame is reprocessed.
            db.execute(
                """
                DELETE FROM detections
                WHERE run_id = ?
                  AND camera_id = ?
                  AND frame_id = ?
                """,
                (run_id, camera_id, frame_id),
            )

            detection_rows = [
                (
                    run_id,
                    camera_id,
                    frame_id,
                    d.class_name,
                    d.track_id,
                    d.zone_id,
                    d.confidence,
                )
                for d in frame.detections
            ]

            if detection_rows:
                db.executemany(
                    """
                    INSERT INTO detections (
                        run_id, camera_id, frame_id,
                        class_name, track_id, zone_id, confidence
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    detection_rows,
                )

    def get_frame(
        self,
        run_id: UUID,
        camera_id: str,
        frame_id: int,
    ) -> FrameObservation | None:
        with self._connect() as db:
            row = db.execute(
                """
                SELECT payload FROM frames
                WHERE run_id = ?
                  AND camera_id = ?
                  AND frame_id = ?
                """,
                (str(run_id), camera_id, frame_id),
            ).fetchone()

        return (
            FrameObservation.model_validate_json(row["payload"])
            if row
            else None
        )

    def search_frames(
        self,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
        video_start_ms: int | None = None,
        video_end_ms: int | None = None,
        class_name: str | None = None,
        run_id: UUID | None = None,
        camera_id: str | None = None,
        track_id: int | None = None,
    ) -> list[FrameObservation]:
        """
        Search frames using absolute UTC time, video-relative time,
        object class, and/or tracking ID.

        All end boundaries are exclusive.
        """
        clauses = []
        params = []

        filters = (
            ("event_time_ms", start_ms, ">="),
            ("event_time_ms", end_ms, "<"),
            ("video_offset_ms", video_start_ms, ">="),
            ("video_offset_ms", video_end_ms, "<"),
            ("run_id", str(run_id) if run_id else None, "="),
            ("camera_id", camera_id, "="),
        )

        for column, value, operator in filters:
            if value is not None:
                clauses.append(f"f.{column} {operator} ?")
                params.append(value)

        join = ""

        if class_name is not None or track_id is not None:
            join = """
                JOIN detections d
                  ON d.run_id = f.run_id
                 AND d.camera_id = f.camera_id
                 AND d.frame_id = f.frame_id
            """

            if class_name is not None:
                clauses.append("d.class_name = ?")
                params.append(class_name)

            if track_id is not None:
                clauses.append("d.track_id = ?")
                params.append(track_id)

        query = (
            "SELECT DISTINCT f.payload FROM frames f"
            + join
            + (
                " WHERE " + " AND ".join(clauses)
                if clauses else ""
            )
            + " ORDER BY f.video_offset_ms, f.frame_id"
        )

        with self._connect() as db:
            rows = db.execute(query, params).fetchall()

        return [
            FrameObservation.model_validate_json(row["payload"])
            for row in rows
        ]

    def save_event(self, event) -> None:
        """Save separately generated rule-based security events."""
        with self._connect() as db:
            db.execute(
                """
                INSERT OR REPLACE INTO events (
                    event_id, run_id, camera_id,
                    event_type, severity,
                    started_at_utc, triggered_at_utc, payload
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(event.event_id),
                    str(event.run_id),
                    event.camera_id,
                    event.event_type,
                    event.severity,
                    event.started_at_utc.isoformat(),
                    event.triggered_at_utc.isoformat(),
                    event.model_dump_json(),
                ),
            )

    def search_events(
        self,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
        event_type: str | None = None,
        severity: str | None = None,
        run_id: UUID | None = None,
        camera_id: str | None = None,
    ) -> list[dict]:
        clauses = []
        params = []

        for column, value in (
            ("event_type", event_type),
            ("severity", severity),
            ("run_id", str(run_id) if run_id else None),
            ("camera_id", camera_id),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)

        if start_ms is not None:
            clauses.append("triggered_at_utc >= ?")
            params.append(
                datetime.fromtimestamp(
                    start_ms / 1000, tz=timezone.utc
                ).isoformat()
            )

        if end_ms is not None:
            clauses.append("triggered_at_utc < ?")
            params.append(
                datetime.fromtimestamp(
                    end_ms / 1000, tz=timezone.utc
                ).isoformat()
            )

        query = (
            "SELECT payload FROM events"
            + (
                " WHERE " + " AND ".join(clauses)
                if clauses else ""
            )
            + " ORDER BY triggered_at_utc"
        )

        with self._connect() as db:
            rows = db.execute(query, params).fetchall()

        return [json.loads(row["payload"]) for row in rows]
