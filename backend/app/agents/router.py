
from typing import Literal

from app.agents.state import AgentState


def route_after_summary(
    state: AgentState,
) -> list[Literal["alert", "storage"]]:
    """
    Decide which agents execute next.

    ALERT  -> Alert and Storage, in parallel.
    Others -> Storage only.
    """

    if state["status"] == "ALERT":
        return ["alert", "storage"]

    return ["storage"]
