
from typing import Callable

from app.agents.state import AgentState


def send_desktop_alert(title: str, message: str) -> None:
    """Display a Windows toast notification."""
    from winotify import Notification

    toast = Notification(
        app_id="Drone Security Analyst",
        title=title,
        msg=message,
        duration="long",
    )
    toast.show()


class AlertAgent:
    """
    Runs only when status == ALERT.

    No LLM call. No email. No external alert API.
    """

    def __init__(
        self,
        notifier: Callable[[str, str], None] = send_desktop_alert,
    ):
        self.notifier = notifier

    def run(self, state: AgentState) -> dict:
        if state.get("status") != "ALERT":
            return {
                "alert_result": {
                    "status": "skipped",
                }
            }

        summary = state["summary_result"]
        window = state["context_window"]

        title = "Drone Security - Potential Alert"

        message = (
            f"Camera: {window.camera_id}\n"
            f"Risk: {summary.risk_level}\n"
            f"{summary.summary[:180]}\n"
            "Unverified AI assessment"
        )

        try:
            self.notifier(title, message)

            print(f"\n[DESKTOP ALERT] {title}")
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
                    "error": str(exc),
                }
            }
