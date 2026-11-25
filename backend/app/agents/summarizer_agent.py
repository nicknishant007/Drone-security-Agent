import json

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from app.agents.prompts.summarizer_prompt import (
    SUMMARIZER_SYSTEM_PROMPT,
)
from app.agents.state import AgentState
from app.core.config import settings
from app.schemas.context import ContextWindow
from app.schemas.summary import SummaryResult


class SummarizerAgent:
    """
    One Gemini call per completed context window.

    Sends compact aggregated evidence rather than
    the entire ContextWindow to the model.
    """

    def __init__(self):
        self.model = init_chat_model(
            model=settings.GEMINI_MODEL,
            model_provider="google_genai",
            api_key=settings.GEMINI_API_KEY,
            temperature=0,
            max_retries=1,
        )

    def summarize(
        self,
        window: ContextWindow,
    ) -> SummaryResult:

        # Keep the actual tracked-object IDs.
        # Limit the number of records sent to the model.
        selected_tracks = sorted(
            window.tracks,
            key=lambda t: t.detection_count,
            reverse=True,
        )[:12]

        # Sample captions if there are many.
        captions = window.vlm_captions

        if len(captions) > 8:
            indices = [
                round(i * (len(captions) - 1) / 7)
                for i in range(8)
            ]
            captions = [captions[i] for i in indices]

        compact_context = {
            "window_id": window.window_id,
            "video_start_offset_ms": (
                window.video_start_offset_ms
            ),
            "video_end_offset_ms": (
                window.video_end_offset_ms
            ),
            "frame_count": window.frame_count,
            "total_detections": window.total_detections,
            "object_counts": window.object_counts,
            "tracks": [
                {
                    "track_id": track.track_id,
                    "class": track.object_class,
                    "first_seen_ms": track.first_seen_ms,
                    "last_seen_ms": track.last_seen_ms,
                    "detection_count": track.detection_count,
                }
                for track in selected_tracks
            ],
            "vlm_captions": [
                {
                    "time_ms": caption.video_offset_ms,
                    "description": caption.description[:160],
                }
                for caption in captions
                if caption.description
            ],
            "telemetry": window.telemetry_summary,
        }

        user_prompt = (
            "Analyze the following drone security observations.\n"
            "Return a concise factual security assessment.\n"
            "Detection counts represent repeated observations, "
            "NOT unique people or vehicles.\n"
            "Use only supplied evidence. Do not invent identities, "
            "intentions, threats, objects, track IDs or timestamps.\n"
            "If no specific security incident is supported, "
            "leave events empty.\n\n"
            + json.dumps(
                compact_context,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )

        print(
            "[SUMMARIZER] Prompt characters:",
            len(user_prompt),
        )

        # Gemini call, same logic as before.
        system = (
            f"{SUMMARIZER_SYSTEM_PROMPT}\n\n"
            "Return only a JSON object matching this schema:\n"
            f"{json.dumps(SummaryResult.model_json_schema())}"
        )

        response = self.model.invoke([
            SystemMessage(content=system),
            HumanMessage(content=user_prompt),
        ])

        content = response.content

        if isinstance(content, list):
            content = "".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict)
            )

        raw_output = (
            content.strip()
            .removeprefix("```json")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )

        # Fail here if Gemini did not return valid JSON.
        json.loads(raw_output)

        try:
            result = SummaryResult.model_validate_json(
                raw_output
            )
        except (ValidationError, ValueError, TypeError) as exc:
            raise ValueError(
                "Summarizer returned invalid SummaryResult JSON"
            ) from exc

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
                    f"LLM invented track IDs: "
                    f"{sorted(unknown_ids)}"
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
        LangGraph summarizer node.
        """

        window = state["context_window"]

        result = self.summarize(window)

        suggested_status = result.suggested_status
        status = suggested_status

        # Do not issue an unsupported model-based alert.
        if status == "ALERT" and not result.events:
            status = "REVIEW"

        return {
            "summary_result": result,
            "suggested_status": suggested_status,
            "status": status,
        }