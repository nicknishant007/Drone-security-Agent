
import json
from typing import Any

from ollama import Client


class OllamaLLMProvider:
    """
    Local Ollama text LLM provider.

    Generates JSON using an explicitly supplied schema.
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

        self.model_name = model_name

        self.client = client or Client(
            host=host,
            timeout=timeout,
        )

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> str:

        response = self.client.chat(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            format=json_schema,
            options={
                "temperature": 0,
                "num_predict": 1024,
            },
        )

        content = response.message.content

        if not content or not content.strip():
            raise ValueError("LLM returned empty output")

        # Check that the response is valid JSON.
        json.loads(content)

        return content
