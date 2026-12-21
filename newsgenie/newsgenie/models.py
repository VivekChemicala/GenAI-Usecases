"""Data models for NewsGenie workflow, articles, web results, and traces."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

QueryIntent = Literal["news", "general", "hybrid", "clarify"]
NewsCategory = Literal["technology", "finance", "sports", "general"]
CredibilityTier = Literal["Tier 1 - Verified", "Tier 2 - Established", "Tier 3 - Unverified", "Flagged - Low"]


class ClassificationResult(BaseModel):
    """Structured output from the query differentiation node."""

    intent: QueryIntent = Field(
        description="news: latest headlines/updates; general: evergreen knowledge/Q&A; "
        "hybrid: conceptual/general question needing current news context; clarify: too ambiguous."
    )
    category: NewsCategory = Field(
        default="general",
        description="Primary news category: technology, finance, sports, or general.",
    )
    search_query: str = Field(
        default="",
        description="Clean, focused search query extracted from the user message.",
    )
    needs_web_search: bool = Field(
        default=False,
        description="True when a general or hybrid query benefits from live external web search.",
    )
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    reasoning: str = Field(default="")
    classifier_mode: Literal["llm", "rule_based"] = Field(default="llm")


class Article(BaseModel):
    """Normalized news article with source credibility metadata."""

    title: str
    url: str
    source: str
    domain: str = ""
    category: NewsCategory = "general"
    published_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    summary: str = ""
    provider: str = "rss"
    credibility_score: float = Field(default=0.7, ge=0.0, le=1.0)
    credibility_tier: CredibilityTier = "Tier 3 - Unverified"
    credibility_flags: list[str] = Field(default_factory=list)


class WebResult(BaseModel):
    """Normalized external web search result."""

    title: str
    url: str
    snippet: str = ""
    domain: str = ""
    provider: str = "duckduckgo"
    credibility_score: float = Field(default=0.65, ge=0.0, le=1.0)
    credibility_tier: CredibilityTier = "Tier 3 - Unverified"


class ProviderTrace(BaseModel):
    """Execution telemetry for each external API / provider call."""

    provider: str
    status: Literal["ok", "empty", "error", "cached", "skipped"]
    latency_ms: float = 0.0
    item_count: int = 0
    error: str | None = None


class WorkflowOutput(BaseModel):
    """Complete structured output returned by NewsGenieWorkflow.invoke()."""

    answer: str
    intent: QueryIntent
    category: NewsCategory
    search_query: str = ""
    articles: list[Article] = Field(default_factory=list)
    filtered_out_count: int = 0
    web_results: list[WebResult] = Field(default_factory=list)
    fallback_used: bool = False
    fallback_reason: str | None = None
    provider_traces: list[ProviderTrace] = Field(default_factory=list)
    node_path: list[str] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    classifier_mode: str = "llm"
    llm_mode: str = "openai"
