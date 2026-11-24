import json
from typing import Any

from pydantic import ValidationError

from app.agents.prompts.summarizer_prompt import (
    SUMMARIZER_SYSTEM_PROMPT
)
from app.agents.state import AgentState
from app.llm.base import LLMProvider
from app.schemas.context import ContextWindow
from app.schemas.summary import SummaryResult


class SummarizerAgent:
    """
    One LLM call per completed context window.

    Produces a Pydantic-validated JSON security summary.
    """

    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def summarize(self, window: ContextWindow) -> SummaryResult:
        context_data = window.model_dump(
            mode="json"
        )

        user_prompt = (
            "Analyze the following context window.\n"
            "Return a JSON security assessment.\n\n"
            + json.dumps(
                context_data,
                ensure_ascii=False,
            )
        )

        raw_output = self.llm.generate_json(
            system_prompt=SUMMARIZER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            json_schema=SummaryResult.model_json_schema(),
        )

        try:
            result = SummaryResult.model_validate_json(
                raw_output
            )
        except ValidationError as exc:
            raise ValueError(
                "LLM returned invalid summary schema"
            ) from exc

        # Validate that the LLM did not invent track IDs.
        valid_track_ids = {
            track.track_id
            for track in window.tracks
        }

        for event in result.events:
            unknown_ids = (
                set(event.track_ids) - valid_track_ids
            )

            if unknown_ids:
                raise ValueError(
                    f"LLM invented track IDs: {unknown_ids}"
                )

            if (
                event.start_offset_ms
                > event.end_offset_ms
            ):
                raise ValueError(
                    "Event start time exceeds end time"
                )

            if not (
                window.video_start_offset_ms
                <= event.start_offset_ms
                <= event.end_offset_ms
                <= window.video_end_offset_ms
            ):
                raise ValueError(
                    "Event timestamps outside context window"
                )

        return result


    def run(self, state: AgentState) -> dict:
        """
        LangGraph node function.

        Receives AgentState and returns only
        the fields this agent updates.
        """
        window = state["context_window"]

        # Existing LLM summarization logic.
        result = self.summarize(window)

        # The LLM proposes the status.
        suggested_status = result.suggested_status

        # Do not route an unsupported ALERT.
        # This is a minimal demo guard, NOT
        # a complete security-rule validator.
        status = suggested_status

        if status == "ALERT" and not result.events:
            status = "REVIEW"

        return {
            "summary_result": result,
            "suggested_status": suggested_status,
            "status": status,
        }

