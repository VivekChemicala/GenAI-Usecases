"""Multi-tier real-time News Service with NewsAPI, GNews, and Verified RSS feeds."""

from __future__ import annotations

import html
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import feedparser
import httpx

from newsgenie.cache import TTLCache
from newsgenie.config import Settings, get_settings
from newsgenie.credibility import extract_domain
from newsgenie.models import Article, NewsCategory, ProviderTrace

RSS_FEEDS: dict[NewsCategory, list[tuple[str, str]]] = {
    "technology": [
        ("TechCrunch", "https://techcrunch.com/feed/"),
        ("Ars Technica", "https://feeds.arstechnica.com/arstechnica/technology-lab"),
        ("BBC Technology", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
        ("The Verge", "https://www.theverge.com/rss/index.xml"),
    ],
    "finance": [
        ("CNBC Finance", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664"),
        ("CNBC Top News", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114"),
        ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml"),
        ("MarketWatch", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
    ],
    "sports": [
        ("ESPN", "https://www.espn.com/espn/rss/news"),
        ("BBC Sport", "https://feeds.bbci.co.uk/sport/rss.xml"),
        ("CBS Sports", "https://www.cbssports.com/rss/headlines/"),
    ],
    "general": [
        ("BBC News", "https://feeds.bbci.co.uk/news/rss.xml"),
        ("NPR News", "https://feeds.npr.org/1001/rss.xml"),
    ],
}

GENERIC_NEWS_TERMS = {
    "news", "latest", "today", "recent", "headlines", "updates", "top", "breaking",
    "stories", "current", "trending", "technology", "tech", "finance", "financial",
    "markets", "market", "business", "sports", "sport", "general", "world", "me",
    "give", "show", "get", "what", "whats", "happening", "about", "the", "in", "of",
    "verified", "reliable", "trusted", "biggest", "major", "summary", "briefing",
}

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


def _clean_html(raw: str, max_len: int = 280) -> str:
    text = html.unescape(TAG_RE.sub(" ", raw or ""))
    text = WS_RE.sub(" ", text).strip()
    if len(text) > max_len:
        return text[: max_len - 1].rsplit(" ", 1)[0] + "…"
    return text


def _normalize_date(raw: str | None) -> str:
    if not raw:
        return datetime.now(timezone.utc).isoformat()
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        return raw


def _extract_topic_keywords(query: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9]{2,}", (query or "").lower())
    return [t for t in tokens if t not in GENERIC_NEWS_TERMS]


class NewsService:
    """Resilient real-time news fetcher with caching, retries, and provider fallback."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.cache = TTLCache(default_ttl=self.settings.news_cache_ttl_seconds)

    def fetch_news(
        self,
        category: NewsCategory = "general",
        query: str = "",
        max_results: int = 8,
        simulate_failure: bool = False,
        use_cache: bool = True,
    ) -> tuple[list[Article], list[ProviderTrace]]:
        """Fetch real-time news using NewsAPI -> GNews -> Live Verified RSS."""
        traces: list[ProviderTrace] = []

        if simulate_failure:
            traces.append(
                ProviderTrace(
                    provider="news_pipeline",
                    status="error",
                    latency_ms=1.0,
                    item_count=0,
                    error="Simulated primary News API and RSS outage (fallback demonstration).",
                )
            )
            return [], traces

        cache_key = f"news:{category}:{query.strip().lower()}:{max_results}"
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                traces.append(
                    ProviderTrace(
                        provider="news_cache",
                        status="cached",
                        latency_ms=0.2,
                        item_count=len(cached),
                    )
                )
                return cached, traces

        articles: list[Article] = []

        # Tier 1a: NewsAPI.org (if key configured)
        if self.settings.has_newsapi:
            na_articles, na_trace = self._fetch_newsapi(category, query, max_results)
            traces.append(na_trace)
            if na_articles:
                articles.extend(na_articles)

        # Tier 1b: GNews API (if key configured and still need results)
        if not articles and self.settings.has_gnews:
            gn_articles, gn_trace = self._fetch_gnews(category, query, max_results)
            traces.append(gn_trace)
            if gn_articles:
                articles.extend(gn_articles)

        # Tier 2: Verified Live RSS Feeds (zero-key real-time provider / fallback)
        if not articles:
            rss_articles, rss_traces = self._fetch_rss_category(category, query, max_results)
            traces.extend(rss_traces)
            articles.extend(rss_articles)

        if articles and use_cache:
            self.cache.set(cache_key, articles)

        return articles[: max_results * 2], traces

    def _request_with_retry(
        self,
        url: str,
        params: dict[str, str | int] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        last_exc: Exception | None = None
        req_headers = {
            "User-Agent": "NewsGenie/1.0 (+https://github.com/newsgenie; AI News Assistant)",
            **(headers or {}),
        }
        attempts = self.settings.max_retries + 1
        for attempt in range(attempts):
            try:
                with httpx.Client(
                    timeout=self.settings.api_timeout_seconds,
                    follow_redirects=True,
                ) as client:
                    resp = client.get(url, params=params, headers=req_headers)
                    resp.raise_for_status()
                    return resp
            except Exception as exc:
                last_exc = exc
                if attempt < attempts - 1:
                    time.sleep(0.4 * (2**attempt))
        assert last_exc is not None
        raise last_exc

    def _fetch_newsapi(
        self, category: NewsCategory, query: str, max_results: int
    ) -> tuple[list[Article], ProviderTrace]:
        t0 = time.perf_counter()
        api_cat = "business" if category == "finance" else category
        keywords = _extract_topic_keywords(query)
        try:
            if keywords:
                url = "https://newsapi.org/v2/everything"
                params: dict[str, str | int] = {
                    "q": " ".join(keywords),
                    "language": "en",
                    "sortBy": "publishedAt",
                    "pageSize": max_results,
                    "apiKey": self.settings.newsapi_key or "",
                }
            else:
                url = "https://newsapi.org/v2/top-headlines"
                params = {
                    "category": api_cat,
                    "language": "en",
                    "pageSize": max_results,
                    "apiKey": self.settings.newsapi_key or "",
                }
            resp = self._request_with_retry(url, params=params)
            payload = resp.json()
            raw_items = payload.get("articles", [])
            articles = [
                Article(
                    title=(item.get("title") or "").strip(),
                    url=item.get("url") or "",
                    source=(item.get("source") or {}).get("name") or "NewsAPI",
                    domain=extract_domain(item.get("url") or ""),
                    category=category,
                    published_at=item.get("publishedAt") or datetime.now(timezone.utc).isoformat(),
                    summary=_clean_html(item.get("description") or item.get("content") or ""),
                    provider="newsapi",
                )
                for item in raw_items
                if item.get("title") and item.get("url") and "[Removed]" not in (item.get("title") or "")
            ]
            latency = round((time.perf_counter() - t0) * 1000, 1)
            return articles, ProviderTrace(
                provider="newsapi",
                status="ok" if articles else "empty",
                latency_ms=latency,
                item_count=len(articles),
            )
        except Exception as exc:
            latency = round((time.perf_counter() - t0) * 1000, 1)
            return [], ProviderTrace(
                provider="newsapi",
                status="error",
                latency_ms=latency,
                item_count=0,
                error=str(exc),
            )

    def _fetch_gnews(
        self, category: NewsCategory, query: str, max_results: int
    ) -> tuple[list[Article], ProviderTrace]:
        t0 = time.perf_counter()
        api_cat = "business" if category == "finance" else category
        keywords = _extract_topic_keywords(query)
        try:
            if keywords:
                url = "https://gnews.io/api/v4/search"
                params: dict[str, str | int] = {
                    "q": " ".join(keywords),
                    "lang": "en",
                    "max": max_results,
                    "apikey": self.settings.gnews_api_key or "",
                }
            else:
                url = "https://gnews.io/api/v4/top-headlines"
                params = {
                    "category": api_cat,
                    "lang": "en",
                    "max": max_results,
                    "apikey": self.settings.gnews_api_key or "",
                }
            resp = self._request_with_retry(url, params=params)
            payload = resp.json()
            raw_items = payload.get("articles", [])
            articles = [
                Article(
                    title=(item.get("title") or "").strip(),
                    url=item.get("url") or "",
                    source=(item.get("source") or {}).get("name") or "GNews",
                    domain=extract_domain(item.get("url") or ""),
                    category=category,
                    published_at=item.get("publishedAt") or datetime.now(timezone.utc).isoformat(),
                    summary=_clean_html(item.get("description") or ""),
                    provider="gnews",
                )
                for item in raw_items
                if item.get("title") and item.get("url")
            ]
            latency = round((time.perf_counter() - t0) * 1000, 1)
            return articles, ProviderTrace(
                provider="gnews",
                status="ok" if articles else "empty",
                latency_ms=latency,
                item_count=len(articles),
            )
        except Exception as exc:
            latency = round((time.perf_counter() - t0) * 1000, 1)
            return [], ProviderTrace(
                provider="gnews",
                status="error",
                latency_ms=latency,
                item_count=0,
                error=str(exc),
            )

    def _fetch_single_rss(
        self, source_name: str, feed_url: str, category: NewsCategory
    ) -> tuple[list[Article], ProviderTrace]:
        t0 = time.perf_counter()
        try:
            resp = self._request_with_retry(feed_url)
            parsed = feedparser.parse(resp.text)
            items: list[Article] = []
            for entry in parsed.entries[:10]:
                title = (entry.get("title") or "").strip()
                link = (entry.get("link") or "").strip()
                if not title or not link:
                    continue
                summary = _clean_html(entry.get("summary") or entry.get("description") or "")
                published = _normalize_date(entry.get("published") or entry.get("updated"))
                items.append(
                    Article(
                        title=title,
                        url=link,
                        source=source_name,
                        domain=extract_domain(link),
                        category=category,
                        published_at=published,
                        summary=summary,
                        provider=f"rss:{source_name}",
                    )
                )
            latency = round((time.perf_counter() - t0) * 1000, 1)
            return items, ProviderTrace(
                provider=f"rss:{source_name}",
                status="ok" if items else "empty",
                latency_ms=latency,
                item_count=len(items),
            )
        except Exception as exc:
            latency = round((time.perf_counter() - t0) * 1000, 1)
            return [], ProviderTrace(
                provider=f"rss:{source_name}",
                status="error",
                latency_ms=latency,
                item_count=0,
                error=str(exc),
            )

    def _fetch_rss_category(
        self, category: NewsCategory, query: str, max_results: int
    ) -> tuple[list[Article], list[ProviderTrace]]:
        feeds = RSS_FEEDS.get(category, RSS_FEEDS["general"])
        feed_buckets: list[list[Article]] = []
        traces: list[ProviderTrace] = []

        with ThreadPoolExecutor(max_workers=len(feeds)) as pool:
            futures = {
                pool.submit(self._fetch_single_rss, name, url, category): name
                for name, url in feeds
            }
            for fut in as_completed(futures):
                items, trace = fut.result()
                traces.append(trace)
                if items:
                    feed_buckets.append(items)

        # Round-robin interleave across feeds for source diversity
        all_items: list[Article] = []
        max_bucket = max((len(b) for b in feed_buckets), default=0)
        for idx in range(max_bucket):
            for bucket in feed_buckets:
                if idx < len(bucket):
                    all_items.append(bucket[idx])

        keywords = _extract_topic_keywords(query)
        if keywords:
            matched: list[tuple[int, Article]] = []
            for art in all_items:
                haystack = f"{art.title} {art.summary}".lower()
                hits = sum(1 for kw in keywords if kw in haystack)
                if hits > 0:
                    matched.append((hits, art))
            matched.sort(key=lambda pair: pair[0], reverse=True)
            if matched:
                return [art for _, art in matched[: max_results * 2]], traces
            # No RSS item matched specific topic keywords -> return empty so web-news fallback can run
            return [], traces

        # Interleave feeds so no single publisher dominates the top headlines
        return all_items[: max_results * 2], traces
