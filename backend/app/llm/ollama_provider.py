
import json
from typing import Any

from ollama import Client


class OllamaLLMProvider:
    """
    Local Ollama provider for structured text generation.

    Uses generate() with a JSON schema.
    """

    def __init__(
        self,
        model_name: str,
        host: str = "http://127.0.0.1:11434",
        timeout: float = 180.0,
        client: Any = None,
    ):
        if not model_name:
            raise ValueError("LLM model name is required")

        if timeout <= 0:
            raise ValueError("timeout must be positive")

        self.model_name = model_name

        self.client = (
            client
            if client is not None
            else Client(
                host=host,
                timeout=timeout,
            )
        )

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> str:

        prompt = (
            f"{system_prompt}\n\n"
            "TASK:\n"
            f"{user_prompt}\n\n"
            "Return only a valid JSON object matching "
            "the required schema. "
            "No Markdown or additional explanation."
        )

        response = self.client.generate(
            model=self.model_name,
            prompt=prompt,
            format=json_schema,
            options={
                "temperature": 0,
                "num_ctx": 8192,
                "num_predict": 768,
            },
        )

        content = (
            response.response or ""
        ).strip()

        if not content:
            raise ValueError(
                "Summarizer LLM returned empty output"
            )

        try:
            parsed = json.loads(content)

        except json.JSONDecodeError as exc:
            print(
                "[LLM ERROR] Invalid output:",
                content[:500],
            )

            raise ValueError(
                "Summarizer LLM returned invalid JSON"
            ) from exc

        if not isinstance(parsed, dict):
            raise ValueError(
                "Summarizer output must be a JSON object"
            )

        return content
