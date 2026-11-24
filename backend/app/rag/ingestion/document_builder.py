from datetime import datetime, timezone
from typing import Any


def parse_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )

    if dt.tzinfo is None:
        raise ValueError("UTC timestamp must have timezone")

    return dt.astimezone(timezone.utc)


class DocumentBuilder:
    """Prepare one context summary for vector storage."""

    def build(
        self,
        summary_json: dict[str, Any],
        metadata: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:

        summary = str(
            summary_json.get("summary", "")
        ).strip()

        if not summary:
            raise ValueError("Summary cannot be empty")

        for required in (
            "window_id",
            "run_id",
            "camera_id",
            "window_start_utc",
            "window_end_utc",
        ):
            if not metadata.get(required):
                raise ValueError(
                    f"Missing metadata field: {required}"
                )

        start = parse_utc(metadata["window_start_utc"])
        end = parse_utc(metadata["window_end_utc"])

        if end < start:
            raise ValueError(
                "Window end cannot precede start"
            )

        events = summary_json.get("events", [])
        recommendations = summary_json.get(
            "recommendations", []
        )

        object_classes = sorted({
            str(name).lower().strip()
            for name in metadata.get("object_classes", [])
            if str(name).strip()
        })

        event_types = sorted({
            str(event["event_type"])
            for event in events
            if event.get("event_type")
        })

        track_ids = sorted({
            int(track_id)
            for event in events
            for track_id in event.get("track_ids", [])
        })

        # This text is embedded and preserved for BM25.
        parts = [
            f"Security observation: {summary}",
            f"Observed object classes: "
            f"{', '.join(object_classes) or 'none'}",
        ]

        for event in events:
            parts.append(
                f"Event: {event.get('event_type', 'unknown')}. "
                f"{event.get('description', '')}"
            )

        for recommendation in recommendations:
            parts.append(
                f"Recommendation: {recommendation}"
            )

        document_text = "\n".join(parts)

        # Exact-match and numeric fields for Qdrant.
        payload = {
            **metadata,

            "summary_json": summary_json,
            "text": document_text,

            "object_classes": object_classes,
            "event_types": event_types,
            "track_ids": track_ids,

            "status": metadata.get(
                "status", "REVIEW"
            ),
            "suggested_status": summary_json.get(
                "suggested_status"
            ),
            "risk_level": summary_json.get(
                "risk_level"
            ),

            "window_start_utc": start.isoformat(),
            "window_end_utc": end.isoformat(),

            "window_start_ms": int(
                start.timestamp() * 1000
            ),
            "window_end_ms": int(
                end.timestamp() * 1000
            ),

            "event_date_utc": start.date().isoformat(),
            "event_year": start.year,
            "event_month": start.month,
        }

        return document_text, payload
