from __future__ import annotations

import time
from typing import Any

from healthcare_assistant.config import Settings
from healthcare_assistant.models import PlanOutput, PromptTrace


class HealthcareLLMClient:
    """Thin OpenAI/LangChain client with structured planning and automatic offline fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._chat_model: Any = None
        if settings.has_openai_key:
            try:
                from langchain_openai import ChatOpenAI

                self._chat_model = ChatOpenAI(
                    api_key=settings.openai_api_key,
                    model=settings.openai_model,
                    temperature=0.1,
                    timeout=settings.api_timeout_seconds,
                    max_retries=2,
                )
            except Exception:
                self._chat_model = None

    @property
    def is_live(self) -> bool:
        return self._chat_model is not None

    def plan_structured(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[PlanOutput | None, PromptTrace]:
        t0 = time.perf_counter()
        if not self.is_live:
            return None, PromptTrace(
                stage="planner",
                model="rule-based-planner",
                mode="offline",
                prompt_preview=user_prompt[:300],
                response_preview="Offline mode: delegating to deterministic rule-based planner.",
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )
        try:
            structured = self._chat_model.with_structured_output(
                PlanOutput, method="function_calling"
            )
            plan: PlanOutput = structured.invoke(
                [
                    ("system", system_prompt),
                    ("human", user_prompt),
                ]
            )
            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            return plan, PromptTrace(
                stage="planner",
                model=self.settings.openai_model,
                mode="llm",
                prompt_preview=user_prompt[:300],
                response_preview=plan.model_dump_json()[:400],
                latency_ms=elapsed,
            )
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            return None, PromptTrace(
                stage="planner",
                model=self.settings.openai_model,
                mode="offline",
                prompt_preview=user_prompt[:300],
                response_preview=f"LLM planning fallback triggered: {exc}",
                latency_ms=elapsed,
            )

    def generate_text(
        self, stage: str, system_prompt: str, user_prompt: str
    ) -> tuple[str | None, PromptTrace]:
        t0 = time.perf_counter()
        if not self.is_live:
            return None, PromptTrace(
                stage=stage,
                model="offline-template",
                mode="offline",
                prompt_preview=user_prompt[:300],
                response_preview="Offline mode: using deterministic synthesis.",
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )
        try:
            resp = self._chat_model.invoke(
                [
                    ("system", system_prompt),
                    ("human", user_prompt),
                ]
            )
            content = str(resp.content).strip()
            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            return content, PromptTrace(
                stage=stage,
                model=self.settings.openai_model,
                mode="llm",
                prompt_preview=user_prompt[:300],
                response_preview=content[:400],
                latency_ms=elapsed,
            )
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            return None, PromptTrace(
                stage=stage,
                model=self.settings.openai_model,
                mode="offline",
                prompt_preview=user_prompt[:300],
                response_preview=f"LLM synthesis fallback triggered: {exc}",
                latency_ms=elapsed,
            )
