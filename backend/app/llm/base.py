from typing import Any, Protocol


class LLMProvider(Protocol):
    """Interface shared by local LLM providers."""

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> str:
        ...
