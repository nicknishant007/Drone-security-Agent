
from typing import Any, Callable

from app.agents.state import AgentState


class StorageAgent:
    """
    Always executes after summarization.

    Will use the RAG ingestion tool in the next step.
    """

    def __init__(
        self,
        storage_tool: Callable[..., Any] | None = None,
    ):
        self.storage_tool = storage_tool

    def run(self, state: AgentState) -> dict:
        summary = state["summary_result"]
        window = state["context_window"]

        # The JSON that will eventually be stored.
        summary_json = summary.model_dump(
            mode="json"
        )

        # Metadata is constructed from actual context.
        metadata = {
            "window_id": window.window_id,
            "run_id": window.run_id,
            "camera_id": window.camera_id,
            "status": state["status"],
            "suggested_status": state["suggested_status"],
            "risk_level": summary.risk_level,
            "window_start_utc": (
                window.window_start_utc.isoformat()
            ),
            "window_end_utc": (
                window.window_end_utc.isoformat()
            ),
            "video_start_offset_ms": (
                window.video_start_offset_ms
            ),
            "video_end_offset_ms": (
                window.video_end_offset_ms
            ),
            "object_classes": list(
                window.object_counts.keys()
            ),
            "is_partial": window.is_partial,
        }

        # No persistence yet. Never report success
        # when the storage tool is not connected.
        if self.storage_tool is None:
            return {
                "storage_result": {
                    "status": "pending",
                    "reason": "RAG ingestion tool not connected",
                    "window_id": window.window_id,
                }
            }

        try:
            result = self.storage_tool(
                summary_json=summary_json,
                metadata=metadata,
            )

            # The tool must acknowledge success explicitly.
            if (
                not isinstance(result, dict)
                or result.get("status") != "saved"
            ):
                raise RuntimeError(
                    "Storage tool did not confirm persistence"
                )

            return {
                "storage_result": result
            }

        except Exception as exc:
            return {
                "storage_result": {
                    "status": "failed",
                    "window_id": window.window_id,
                    "error": str(exc),
                }
            }
