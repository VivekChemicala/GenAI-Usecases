"""Dynamic Web Search Service using Tavily (optional) and DuckDuckGo Search."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import httpx
from ddgs import DDGS

from newsgenie.cache import TTLCache
from newsgenie.config import Settings, get_settings
from newsgenie.credibility import extract_domain, score_web_result
from newsgenie.models import Article, NewsCategory, ProviderTrace, WebResult


class SearchService:
    """Resilient web search & news-fallback service with TTL caching."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.cache = TTLCache(default_ttl=self.settings.search_cache_ttl_seconds)

    def web_search(
        self,
        query: str,
        max_results: int = 5,
        simulate_failure: bool = False,
        use_cache: bool = True,
    ) -> tuple[list[WebResult], list[ProviderTrace]]:
        """Run dynamic web search via Tavily (if configured) -> DuckDuckGo."""
        traces: list[ProviderTrace] = []
        clean_query = (query or "").strip()
        if not clean_query:
            return [], traces

        if simulate_failure:
            traces.append(
                ProviderTrace(
                    provider="web_search",
                    status="error",
                    latency_ms=1.0,
                    item_count=0,
                    error="Simulated Web Search outage (fallback demonstration).",
                )
            )
            return [], traces

        cache_key = f"web:{clean_query.lower()}:{max_results}"
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                traces.append(
                    ProviderTrace(
                        provider="search_cache",
                        status="cached",
                        latency_ms=0.2,
                        item_count=len(cached),
                    )
                )
                return cached, traces

        results: list[WebResult] = []
        if self.settings.has_tavily:
            t_res, t_trace = self._search_tavily(clean_query, max_results)
            traces.append(t_trace)
            results.extend(t_res)

        if not results:
            d_res, d_trace = self._search_ddg_text(clean_query, max_results)
            traces.append(d_trace)
            results.extend(d_res)

        scored = [score_web_result(r) for r in results]
        scored.sort(key=lambda r: r.credibility_score, reverse=True)

        if scored and use_cache:
            self.cache.set(cache_key, scored)

        return scored[:max_results], traces

    def search_news_fallback(
        self,
        query: str,
        category: NewsCategory = "general",
        max_results: int = 6,
        simulate_failure: bool = False,
    ) -> tuple[list[Article], list[ProviderTrace]]:
        """Fallback news retrieval via DuckDuckGo News search when primary news feeds fail or miss niche topics."""
        traces: list[ProviderTrace] = []
        if simulate_failure:
            traces.append(
                ProviderTrace(
                    provider="ddg_news_fallback",
                    status="error",
                    latency_ms=1.0,
                    item_count=0,
                    error="Simulated DuckDuckGo News fallback outage.",
                )
            )
            return [], traces

        effective_query = (query or f"latest {category} news").strip()
        if category != "general" and category not in effective_query.lower():
            effective_query = f"{effective_query} {category}"

        t0 = time.perf_counter()
        try:
            raw_items = list(DDGS().news(effective_query, max_results=max_results))
            articles: list[Article] = []
            for item in raw_items:
                title = (item.get("title") or "").strip()
                url = (item.get("url") or "").strip()
                if not title or not url:
                    continue
                articles.append(
                    Article(
                        title=title,
                        url=url,
                        source=(item.get("source") or extract_domain(url) or "Web News"),
                        domain=extract_domain(url),
                        category=category,
                        published_at=item.get("date") or datetime.now(timezone.utc).isoformat(),
                        summary=(item.get("body") or "")[:280],
                        provider="ddg_news_fallback",
                    )
                )
            latency = round((time.perf_counter() - t0) * 1000, 1)
            traces.append(
                ProviderTrace(
                    provider="ddg_news_fallback",
                    status="ok" if articles else "empty",
                    latency_ms=latency,
                    item_count=len(articles),
                )
            )
            return articles, traces
        except Exception as exc:
            latency = round((time.perf_counter() - t0) * 1000, 1)
            traces.append(
                ProviderTrace(
                    provider="ddg_news_fallback",
                    status="error",
                    latency_ms=latency,
                    item_count=0,
                    error=str(exc),
                )
            )
            return [], traces

    def _search_tavily(
        self, query: str, max_results: int
    ) -> tuple[list[WebResult], ProviderTrace]:
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=self.settings.api_timeout_seconds) as client:
                resp = client.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": self.settings.tavily_api_key,
                        "query": query,
                        "max_results": max_results,
                        "search_depth": "basic",
                    },
                )
                resp.raise_for_status()
                payload = resp.json()
            results = [
                WebResult(
                    title=(item.get("title") or "").strip(),
                    url=(item.get("url") or "").strip(),
                    snippet=(item.get("content") or "")[:320],
                    domain=extract_domain(item.get("url") or ""),
                    provider="tavily",
                )
                for item in payload.get("results", [])
                if item.get("title") and item.get("url")
            ]
            latency = round((time.perf_counter() - t0) * 1000, 1)
            return results, ProviderTrace(
                provider="tavily",
                status="ok" if results else "empty",
                latency_ms=latency,
                item_count=len(results),
            )
        except Exception as exc:
            latency = round((time.perf_counter() - t0) * 1000, 1)
            return [], ProviderTrace(
                provider="tavily",
                status="error",
                latency_ms=latency,
                item_count=0,
                error=str(exc),
            )

    def _search_ddg_text(
        self, query: str, max_results: int
    ) -> tuple[list[WebResult], ProviderTrace]:
        t0 = time.perf_counter()
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                raw_items = list(DDGS().text(query, max_results=max_results))
                results: list[WebResult] = []
                for item in raw_items:
                    title = (item.get("title") or "").strip()
                    url = (item.get("href") or item.get("link") or item.get("url") or "").strip()
                    if not title or not url:
                        continue
                    results.append(
                        WebResult(
                            title=title,
                            url=url,
                            snippet=(item.get("body") or item.get("snippet") or "")[:320],
                            domain=extract_domain(url),
                            provider="duckduckgo",
                        )
                    )
                latency = round((time.perf_counter() - t0) * 1000, 1)
                return results, ProviderTrace(
                    provider="duckduckgo",
                    status="ok" if results else "empty",
                    latency_ms=latency,
                    item_count=len(results),
                )
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.5)
        latency = round((time.perf_counter() - t0) * 1000, 1)
        return [], ProviderTrace(
            provider="duckduckgo",
            status="error",
            latency_ms=latency,
            item_count=0,
            error=str(last_exc) if last_exc else "Unknown DuckDuckGo search error",
        )
