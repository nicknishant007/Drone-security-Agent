
from typing import Callable

from app.agents.state import AgentState


def send_desktop_alert(title: str, message: str) -> None:
    """Display a Windows desktop toast notification."""
    from winotify import Notification, audio

    toast = Notification(
        app_id="Drone Security Analyst",
        title=title,
        msg=message,
        duration="long",
    )

    toast.set_audio(audio.Default, loop=False)
    toast.show()


class AlertAgent:
    """
    Handles contextual drone-security alerts from LangGraph.

    Runs for ALERT status.
    Does not make additional LLM calls.
    """

    def __init__(
        self,
        notifier: Callable[[str, str], None] = send_desktop_alert,
    ):
        self.notifier = notifier
        self._notified_windows = set()

    def run(self, state: AgentState) -> dict:
        if state.get("status") != "ALERT":
            return {
                "alert_result": {
                    "status": "skipped",
                }
            }

        summary = state["summary_result"]
        window = state["context_window"]

        # Prevent duplicate alerts for the same window.
        if window.window_id in self._notified_windows:
            return {
                "alert_result": {
                    "status": "skipped",
                    "reason": "Already notified for this window",
                    "window_id": window.window_id,
                }
            }

        incident = (
            summary.events[0]
            if summary.events
            else None
        )

        if incident:
            incident_type = incident.event_type
            video_time = (
                f"{incident.start_offset_ms / 1000:.1f}s"
                f" - {incident.end_offset_ms / 1000:.1f}s"
            )
            description = incident.description
        else:
            incident_type = "Security activity"
            video_time = (
                f"{window.video_start_offset_ms / 1000:.1f}s"
                f" - {window.video_end_offset_ms / 1000:.1f}s"
            )
            description = summary.summary

        recommendation = (
            summary.recommendations[0]
            if summary.recommendations
            else "Review the corresponding video footage."
        )

        title = (
            f"DRONE SECURITY | "
            f"{str(summary.risk_level).upper()} RISK"
        )

        message = (
            f"Camera: {window.camera_id}\n"
            f"Event: {incident_type}\n"
            f"Video: {video_time}\n"
            f"{description[:130]}\n"
            f"Action: {recommendation[:90]}\n"
            "AI assessment - unverified"
        )

        try:
            self.notifier(title, message)
            self._notified_windows.add(window.window_id)

            print(f"\n[DRONE SECURITY ALERT] {title}")
            print(message)

            return {
                "alert_result": {
                    "status": "sent",
                    "channel": "desktop",
                    "window_id": window.window_id,
                    "message": message,
                    "verified": False,
                }
            }

        except Exception as exc:
            print(f"Desktop notification failed: {exc}")

            return {
                "alert_result": {
                    "status": "failed",
                    "channel": "desktop",
                    "window_id": window.window_id,
                    "error": str(exc),
                }
            }
