"""Configuration and provider health management for NewsGenie."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()

SUPPORTED_CATEGORIES = ("technology", "finance", "sports", "general")


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")

    newsapi_key: str | None = Field(default=None, alias="NEWSAPI_KEY")
    gnews_api_key: str | None = Field(default=None, alias="GNEWS_API_KEY")
    tavily_api_key: str | None = Field(default=None, alias="TAVILY_API_KEY")

    news_cache_ttl_seconds: int = Field(default=300, alias="NEWS_CACHE_TTL_SECONDS")
    search_cache_ttl_seconds: int = Field(default=300, alias="SEARCH_CACHE_TTL_SECONDS")
    api_timeout_seconds: float = Field(default=8.0, alias="API_TIMEOUT_SECONDS")
    max_retries: int = Field(default=2, alias="MAX_RETRIES")

    @property
    def has_openai(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.strip())

    @property
    def has_newsapi(self) -> bool:
        return bool(self.newsapi_key and self.newsapi_key.strip())

    @property
    def has_gnews(self) -> bool:
        return bool(self.gnews_api_key and self.gnews_api_key.strip())

    @property
    def has_tavily(self) -> bool:
        return bool(self.tavily_api_key and self.tavily_api_key.strip())

    def get_provider_status(self) -> dict[str, dict[str, Any]]:
        """Return readiness summary for UI status panel and diagnostics."""
        return {
            "openai_llm": {
                "configured": self.has_openai,
                "mode": f"OpenAI ({self.openai_model})" if self.has_openai else "Deterministic Fallback (No API Key)",
                "required": False,
            },
            "newsapi": {
                "configured": self.has_newsapi,
                "mode": "Active (Primary)" if self.has_newsapi else "Not configured (using Live RSS)",
                "required": False,
            },
            "gnews": {
                "configured": self.has_gnews,
                "mode": "Active (Secondary)" if self.has_gnews else "Not configured (using Live RSS)",
                "required": False,
            },
            "trusted_rss": {
                "configured": True,
                "mode": "Active (Zero-Key Real-Time Feeds)",
                "required": False,
            },
            "web_search": {
                "configured": True,
                "mode": "Tavily + DuckDuckGo" if self.has_tavily else "DuckDuckGo Search (Zero-Key)",
                "required": False,
            },
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()


def refresh_settings() -> Settings:
    """Clear cached settings and reload from environment."""
    get_settings.cache_clear()
    load_dotenv(override=True)
    return get_settings()
