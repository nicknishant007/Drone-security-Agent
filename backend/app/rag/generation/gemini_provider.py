from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
)
from pydantic import BaseModel

from app.core.config import settings


class GeminiProvider:
    def __init__(self, model=None):
        self.model = model or init_chat_model(
            model=settings.GEMINI_MODEL,
            model_provider="google_genai",
            api_key=settings.GEMINI_API_KEY,
            temperature=0,
            max_retry=1,
            max_token=4000
            )

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[BaseModel],
    ) -> BaseModel:

        structured_llm = self.model.with_structured_output(
            response_schema,
            method="json_schema",
        )

        return structured_llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:

        response = self.model.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])

        content = response.content

        if isinstance(content, str):
            return content.strip()

        # Some models return structured content blocks.
        if isinstance(content, list):
            return "\n".join(
                block["text"]
                for block in content
                if (
                    isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                )
            ).strip()

        raise RuntimeError("Unexpected Gemini response")
