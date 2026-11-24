
from datetime import datetime, timezone

import pytest

from app.agents.graph import build_agent_graph
from app.agents.alert_agent import AlertAgent
from app.agents.storage_agent import StorageAgent

from app.schemas.context import ContextWindow
from app.schemas.summary import SummaryResult, SecurityEvent


class FakeSummarizerAgent:
    def __init__(self, status: str):
        self.status = status
        self.calls = 0

    def run(self, state: dict) -> dict:
        self.calls += 1

        events = []

        if self.status == "ALERT":
            events = [
                SecurityEvent(
                    event_type="dock_obstruction",
                    description="Test obstruction event.",
                    track_ids=[1],
                    start_offset_ms=0,
                    end_offset_ms=1000,
                )
            ]

        result = SummaryResult(
            summary="Test security activity.",
            suggested_status=self.status,
            risk_level=(
                "high" if self.status == "ALERT" else "low"
            ),
            events=events,
            recommendations=["Review footage."],
        )

        # Mimic the same state update contract
        # as the real SummarizerAgent.
        return {
            "summary_result": result,
            "suggested_status": result.suggested_status,
            "status": result.suggested_status,
        }


def make_window():
    now = datetime.now(timezone.utc)

    return ContextWindow(
        window_id="test-window-001",
        run_id="test-run",
        camera_id="dock-camera-01",
        window_start_utc=now,
        window_end_utc=now,
        video_start_offset_ms=0,
        video_end_offset_ms=1000,
        is_partial=True,
        frame_count=3,
    )


@pytest.mark.parametrize(
    "status, expected_alerts",
    [
        ("NORMAL", 0),
        ("REVIEW", 0),
        ("ALERT", 1),
    ],
)
def test_agent_routing(status, expected_alerts):
    notifications = []
    saved_documents = []

    def fake_notifier(title, message):
        notifications.append((title, message))

    def fake_storage_tool(summary_json, metadata):
        saved_documents.append(
            (summary_json, metadata)
        )
        return {
            "status": "saved",
            "window_id": metadata["window_id"],
        }

    summarizer = FakeSummarizerAgent(status)

    graph = build_agent_graph(
        summarizer_agent=summarizer,
        alert_agent=AlertAgent(
            notifier=fake_notifier
        ),
        storage_agent=StorageAgent(
            storage_tool=fake_storage_tool
        ),
    )

    result = graph.invoke({
        "context_window": make_window(),
    })

    assert summarizer.calls == 1
    assert len(notifications) == expected_alerts

    # Storage must always execute exactly once.
    assert len(saved_documents) == 1
    assert result["storage_result"]["status"] == "saved"

    if status == "ALERT":
        assert result["alert_result"]["status"] == "sent"
    else:
        assert "alert_result" not in result


def test_alert_failure_does_not_stop_storage():
    saved_documents = []

    def failing_notifier(title, message):
        raise RuntimeError("Desktop unavailable")

    def fake_storage_tool(summary_json, metadata):
        saved_documents.append(metadata)
        return {"status": "saved"}

    graph = build_agent_graph(
        summarizer_agent=FakeSummarizerAgent("ALERT"),
        alert_agent=AlertAgent(
            notifier=failing_notifier
        ),
        storage_agent=StorageAgent(
            storage_tool=fake_storage_tool
        ),
    )

    result = graph.invoke({
        "context_window": make_window(),
    })

    assert result["alert_result"]["status"] == "failed"
    assert result["storage_result"]["status"] == "saved"
    assert len(saved_documents) == 1


def test_storage_pending_without_tool():
    graph = build_agent_graph(
        summarizer_agent=FakeSummarizerAgent("NORMAL"),
        alert_agent=AlertAgent(
            notifier=lambda title, message: None
        ),
        storage_agent=StorageAgent(),
    )

    result = graph.invoke({
        "context_window": make_window(),
    })

    assert result["storage_result"]["status"] == "pending"
