
from langgraph.graph import StateGraph, START, END

from app.agents.state import AgentState
from app.agents.router import route_after_summary

from app.agents.summarizer_agent import SummarizerAgent
from app.agents.alert_agent import AlertAgent
from app.agents.storage_agent import StorageAgent


def build_agent_graph(
    summarizer_agent: SummarizerAgent,
    alert_agent: AlertAgent,
    storage_agent: StorageAgent,
):
    """Build the complete three-agent workflow."""

    builder = StateGraph(AgentState)

    # Register each agent's run() method directly.
    builder.add_node(
        "summarizer",
        summarizer_agent.run,
    )

    builder.add_node(
        "alert",
        alert_agent.run,
    )

    builder.add_node(
        "storage",
        storage_agent.run,
    )

    # Summarizer always executes first.
    builder.add_edge(START, "summarizer")

    # The router may return one or both agents.
    builder.add_conditional_edges(
        "summarizer",
        route_after_summary,
        {
            "alert": "alert",
            "storage": "storage",
        },
    )

    # Both branches finish independently.
    builder.add_edge("alert", END)
    builder.add_edge("storage", END)

    return builder.compile()
