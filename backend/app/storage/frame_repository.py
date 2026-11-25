import json
import sqlite3
from pathlib import Path
from uuid import UUID

from app.schemas.observations import FrameObservation


class SQLiteFrameIndex:
    """Parameterized, idempotent frame/event metadata index."""

    def __init__(self, database_url: str = "sqlite:///../data/drone_security.db"):
        path = database_url.removeprefix("sqlite:///")
        self.path = Path(path)
        if not self.path.is_absolute():
            self.path = Path(__file__).resolve().parents[2] / self.path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS frames (
                  run_id TEXT NOT NULL, camera_id TEXT NOT NULL, frame_id INTEGER NOT NULL,
                  event_time_ms INTEGER NOT NULL, video_offset_ms INTEGER NOT NULL,
                  payload TEXT NOT NULL, PRIMARY KEY(run_id,camera_id,frame_id));
                CREATE INDEX IF NOT EXISTS idx_frames_time ON frames(event_time_ms);
                CREATE TABLE IF NOT EXISTS detections (
                  run_id TEXT NOT NULL,camera_id TEXT NOT NULL,frame_id INTEGER NOT NULL,
                  class_name TEXT NOT NULL,track_id INTEGER,zone_id TEXT,confidence REAL NOT NULL,
                  PRIMARY KEY(run_id,camera_id,frame_id,class_name,track_id));
                CREATE INDEX IF NOT EXISTS idx_detections_class ON detections(class_name);
                CREATE INDEX IF NOT EXISTS idx_detections_track ON detections(track_id);
                CREATE TABLE IF NOT EXISTS events (
                  event_id TEXT PRIMARY KEY,run_id TEXT NOT NULL,camera_id TEXT NOT NULL,
                  event_type TEXT NOT NULL,severity TEXT NOT NULL,started_at_utc TEXT NOT NULL,
                  triggered_at_utc TEXT NOT NULL,payload TEXT NOT NULL);
            """)

    def _connect(self):
        db = sqlite3.connect(str(self.path), timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def save_frame(self, frame: FrameObservation) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO frames VALUES(?,?,?,?,?,?)",
                (
                    str(frame.run_id),
                    frame.camera_id,
                    frame.frame_id,
                    frame.event_time_ms,
                    frame.video_offset_ms,
                    frame.model_dump_json(),
                ),
            )
            db.execute(
                "DELETE FROM detections WHERE run_id=? AND camera_id=? AND frame_id=?",
                (str(frame.run_id), frame.camera_id, frame.frame_id),
            )
            db.executemany(
                "INSERT INTO detections VALUES(?,?,?,?,?,?,?)",
                [
                    (
                        str(frame.run_id),
                        frame.camera_id,
                        frame.frame_id,
                        d.class_name,
                        d.track_id,
                        d.zone_id,
                        d.confidence,
                    )
                    for d in frame.detections
                ],
            )

    def get_frame(
        self, run_id: UUID, camera_id: str, frame_id: int
    ) -> FrameObservation | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT payload FROM frames WHERE run_id=? AND camera_id=? AND frame_id=?",
                (str(run_id), camera_id, frame_id),
            ).fetchone()
        return FrameObservation.model_validate_json(row[0]) if row else None

    def save_event(self, event) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO events VALUES(?,?,?,?,?,?,?,?)",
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
        clauses, params = [], []
        for field, value in (
            ("event_type", event_type),
            ("severity", severity),
            ("run_id", str(run_id) if run_id else None),
            ("camera_id", camera_id),
        ):
            if value is not None:
                clauses.append(f"{field}=?")
                params.append(value)
        if start_ms is not None:
            clauses.append("triggered_at_utc>=?")
            params.append(
                __import__("datetime")
                .datetime.fromtimestamp(
                    start_ms / 1000, __import__("datetime").timezone.utc
                )
                .isoformat()
            )
        if end_ms is not None:
            clauses.append("triggered_at_utc<?")
            params.append(
                __import__("datetime")
                .datetime.fromtimestamp(
                    end_ms / 1000, __import__("datetime").timezone.utc
                )
                .isoformat()
            )
        query = (
            "SELECT payload FROM events"
            + (" WHERE " + " AND ".join(clauses) if clauses else "")
            + " ORDER BY triggered_at_utc"
        )
        with self._connect() as db:
            rows = db.execute(query, params).fetchall()
        return [json.loads(row[0]) for row in rows]

    def search_frames(
        self,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
        class_name: str | None = None,
        run_id: UUID | None = None,
        camera_id: str | None = None,
        track_id: int | None = None,
    ) -> list[FrameObservation]:
        clauses, params = [], []
        for field, value, op in (
            ("event_time_ms", start_ms, ">="),
            ("event_time_ms", end_ms, "<"),
            ("run_id", str(run_id) if run_id else None, "="),
            ("camera_id", camera_id, "="),
        ):
            if value is not None:
                clauses.append(f"f.{field}{op}?")
                params.append(value)
        join = ""
        if class_name is not None or track_id is not None:
            join = " JOIN detections d ON d.run_id=f.run_id AND d.camera_id=f.camera_id AND d.frame_id=f.frame_id"
            if class_name is not None:
                clauses.append("d.class_name=?")
                params.append(class_name)
            if track_id is not None:
                clauses.append("d.track_id=?")
                params.append(track_id)
        query = (
            "SELECT DISTINCT f.payload FROM frames f"
            + join
            + (" WHERE " + " AND ".join(clauses) if clauses else "")
            + " ORDER BY f.event_time_ms"
        )
        with self._connect() as db:
            rows = db.execute(query, params).fetchall()
        return [FrameObservation.model_validate_json(row[0]) for row in rows]
