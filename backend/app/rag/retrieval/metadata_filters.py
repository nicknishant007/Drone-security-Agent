from datetime import datetime, timezone

from qdrant_client import models

from app.rag.retrieval.query_parser import SearchQuery


def iso_to_utc_ms(value: str) -> int:
    dt = datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )

    if dt.tzinfo is None:
        raise ValueError(
            "Query timestamp must include timezone offset"
        )

    return int(
        dt.astimezone(timezone.utc).timestamp() * 1000
    )


def build_metadata_filter(
    query: SearchQuery,
) -> models.Filter | None:
    conditions = []

    keyword_filters = {
        "object_classes": query.object_class,
        "camera_id": query.camera_id,
        "run_id": query.run_id,
        "status": query.status,
    }

    for key, value in keyword_filters.items():
        if value is not None:
            conditions.append(
                models.FieldCondition(
                    key=key,
                    match=models.MatchValue(value=value),
                )
            )

    start_ms = (
        iso_to_utc_ms(query.start_local)
        if query.start_local else None
    )
    end_ms = (
        iso_to_utc_ms(query.end_local)
        if query.end_local else None
    )

    if (
        start_ms is not None
        and end_ms is not None
        and start_ms >= end_ms
    ):
        raise ValueError("Invalid time interval")

    # Window overlaps the requested time interval.
    if start_ms is not None:
        conditions.append(
            models.FieldCondition(
                key="window_end_ms",
                range=models.Range(gte=start_ms),
            )
        )

    if end_ms is not None:
        conditions.append(
            models.FieldCondition(
                key="window_start_ms",
                range=models.Range(lt=end_ms),
            )
        )

    if not conditions:
        return None

    return models.Filter(must=conditions)
