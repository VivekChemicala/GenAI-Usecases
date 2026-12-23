"""Thin wrapper around the OpenAI chat model for structured outputs."""

from __future__ import annotations

from typing import Protocol, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from banking_support.config import Settings

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLM(Protocol):
    model: str

    def structured(self, schema: type[SchemaT], system: str, user: str) -> tuple[SchemaT, int]:
        """Return the parsed response and the total tokens used."""
        ...


class OpenAILLM:
    def __init__(self, settings: Settings, model: str | None = None) -> None:
        self.model = model or settings.openai_model
        self._chat = ChatOpenAI(
            model=self.model,
            api_key=settings.openai_api_key,
            timeout=settings.api_timeout_seconds,
            max_retries=settings.max_retries,
        )

    def structured(self, schema: type[SchemaT], system: str, user: str) -> tuple[SchemaT, int]:
        runnable = self._chat.with_structured_output(schema, method="json_schema", include_raw=True)
        result = runnable.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        if result["parsed"] is None:
            raise ValueError(f"Model returned no valid {schema.__name__}: {result['parsing_error']}")
        usage = result["raw"].usage_metadata or {}
        return result["parsed"], usage.get("total_tokens", 0)


def build_llm(settings: Settings) -> OpenAILLM | None:
    return OpenAILLM(settings) if settings.has_openai else None


def build_judge(settings: Settings) -> OpenAILLM | None:
    return OpenAILLM(settings, settings.openai_judge_model) if settings.has_openai else None
