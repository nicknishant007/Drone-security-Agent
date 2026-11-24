from datetime import datetime
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from app.rag.generation.prompts import QUERY_PARSER_PROMPT


class SearchQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    semantic_search_query: str = Field(min_length=1)
    object_class: str | None = None
    start_local: str | None = None
    end_local: str | None = None
    camera_id: str | None = None
    run_id: str | None = None
    status: str | None = None


class QueryParser:
    def __init__(
        self,
        llm,
        timezone: str = "Asia/Kolkata",
    ):
        self.llm = llm
        self.timezone = timezone
        self.zone = ZoneInfo(timezone)

    def parse(self, question: str) -> SearchQuery:
        if not question.strip():
            raise ValueError("Question cannot be empty")

        current_time = datetime.now(
            self.zone
        ).isoformat()

        user_prompt = (
            f"Current local datetime: {current_time}\n"
            f"Timezone: {self.timezone}\n"
            f"Question: {question}"
        )

        result = self.llm.generate_json(
            system_prompt=QUERY_PARSER_PROMPT,
            user_prompt=user_prompt,
            response_schema=SearchQuery,
        )

        if isinstance(result, dict):
            result = SearchQuery.model_validate(result)

        if not isinstance(result, SearchQuery):
            raise TypeError(
                "Query parser returned an invalid result"
            )

        if result.status is not None:
            result.status = result.status.upper()
            if result.status not in (
                "NORMAL", "REVIEW", "ALERT"
            ):
                raise ValueError(
                    "Invalid security status filter"
                )

        if result.object_class:
            result.object_class = (
                result.object_class.lower().strip()
            )

        return result
