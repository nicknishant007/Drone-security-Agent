
from typing import Any, TypedDict

from app.schemas.context import ContextWindow
from app.schemas.summary import SummaryResult


class AgentState(TypedDict, total=False):
    # Input
    context_window: ContextWindow

    # Summarizer Agent output
    summary_result: SummaryResult

    # LLM-proposed status
    suggested_status: str

    # Backend-confirmed status
    status: str

    # Outputs from later agents
    alert_result: dict[str, Any] | None
    storage_result: dict[str, Any] | None
