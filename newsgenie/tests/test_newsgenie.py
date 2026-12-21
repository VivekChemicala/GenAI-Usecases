"""Unit and integration tests for NewsGenie."""

from __future__ import annotations

import time
from unittest.mock import MagicMock

import pytest

from newsgenie.cache import TTLCache
from newsgenie.config import Settings
from newsgenie.credibility import score_article, verify_and_filter_articles
from newsgenie.graph import NewsGenieWorkflow, rule_based_classify
from newsgenie.models import Article, ProviderTrace, WebResult
from newsgenie.news_service import NewsService
from newsgenie.search_service import SearchService


# -------------------- Query Differentiation Tests --------------------


def test_classify_news_categories():
    tech = rule_based_classify("Show me the latest AI and semiconductor news")
    assert tech.intent == "news"
    assert tech.category == "technology"

    fin = rule_based_classify("Latest stock market and Federal Reserve news today")
    assert fin.intent == "news"
    assert fin.category == "finance"

    sports = rule_based_classify("Give me today's NBA and NFL sports headlines")
    assert sports.intent == "news"
    assert sports.category == "sports"


def test_classify_general_and_hybrid_and_clarify():
    gen = rule_based_classify("Explain how inflation affects bond yields")
    assert gen.intent == "general"

    hyb = rule_based_classify("Explain how tariffs work and give me the latest finance news today")
    assert hyb.intent == "hybrid"
    assert hyb.needs_web_search is True

    clarify = rule_based_classify("?")
    assert clarify.intent == "clarify"


def test_classify_respects_explicit_category_override():
    res = rule_based_classify("Latest updates today", selected_category="finance")
    assert res.intent == "news"
    assert res.category == "finance"


# -------------------- Credibility & Misinformation Guard Tests --------------------


def test_credibility_filters_flagged_and_clickbait_and_deduplicates():
    articles = [
        Article(
            title="Federal Reserve holds interest rates steady amid cooling inflation",
            url="https://www.reuters.com/markets/fed-holds-rates-2026",
            source="Reuters",
            category="finance",
            summary="The Federal Reserve left benchmark rates unchanged.",
        ),
        Article(
            title="Federal Reserve holds interest rates steady amid cooling inflation today",
            url="https://www.forbes.com/markets/fed-holds-rates-duplicate",
            source="Forbes",
            category="finance",
            summary="Duplicate story from lower-tier source.",
        ),
        Article(
            title="YOU WON'T BELIEVE THIS SHOCKING SECRET ABOUT STOCKS!!!",
            url="https://www.infowars.com/fake-stock-secret",
            source="InfoWars",
            category="finance",
            summary="Clickbait misinformation.",
        ),
        Article(
            title="Satirical CEO Buys Moon With Meme Coin",
            url="https://www.theonion.com/ceo-buys-moon",
            source="The Onion",
            category="finance",
            summary="Satire article.",
        ),
    ]

    verified, filtered_out = verify_and_filter_articles(articles, min_credibility=0.50, max_items=6)
    assert filtered_out == 2
    assert len(verified) == 1
    assert verified[0].source == "Reuters"
    assert verified[0].credibility_tier == "Tier 1 - Verified"
    assert verified[0].credibility_score >= 0.90


def test_clickbait_penalty_applied():
    art = Article(
        title="SHOCKING SECRET!! YOU WON'T BELIEVE WHAT HAPPENED NEXT!!!",
        url="https://unknown-blog-example.xyz/post",
        source="Unknown",
        category="technology",
    )
    scored = score_article(art)
    assert scored.credibility_score < 0.40
    assert "sensationalist_headline" in scored.credibility_flags
    assert scored.credibility_tier == "Flagged - Low"


# -------------------- TTL Cache Tests --------------------


def test_ttl_cache_hit_miss_and_expiry():
    cache = TTLCache(default_ttl=1, max_size=4)
    assert cache.get("missing") is None
    cache.set("k1", ["a", "b"], ttl=1)
    assert cache.get("k1") == ["a", "b"]
    stats = cache.stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    time.sleep(1.05)
    assert cache.get("k1") is None


# -------------------- LangGraph Workflow & Fallback Tests --------------------


def _keyless_settings() -> Settings:
    return Settings(
        OPENAI_API_KEY=None,
        NEWSAPI_KEY=None,
        GNEWS_API_KEY=None,
        TAVILY_API_KEY=None,
    )


def _sample_tech_article() -> Article:
    return Article(
        title="Next-Generation AI Accelerators Enter Mass Production",
        url="https://techcrunch.com/2026/12/20/next-gen-ai-accelerators",
        source="TechCrunch",
        domain="techcrunch.com",
        category="technology",
        summary="Major chipmakers announced new high-efficiency AI inference silicon.",
        provider="rss:TechCrunch",
    )


def test_workflow_news_happy_path_keyless_degradation():
    news_svc = MagicMock(spec=NewsService)
    news_svc.fetch_news.return_value = (
        [_sample_tech_article()],
        [ProviderTrace(provider="rss:TechCrunch", status="ok", latency_ms=120.0, item_count=1)],
    )
    search_svc = MagicMock(spec=SearchService)

    wf = NewsGenieWorkflow(settings=_keyless_settings(), news_service=news_svc, search_service=search_svc)
    out = wf.invoke("Show me the latest technology news", thread_id="t-news")

    assert out.intent == "news"
    assert out.category == "technology"
    assert out.node_path == ["classify_query", "fetch_news", "verify_and_filter", "generate_response"]
    assert len(out.articles) == 1
    assert out.fallback_used is False
    assert out.llm_mode == "deterministic_fallback"
    assert "TechCrunch" in out.answer


def test_workflow_tier3_web_news_fallback_on_primary_failure():
    news_svc = MagicMock(spec=NewsService)
    news_svc.fetch_news.return_value = (
        [],
        [ProviderTrace(provider="news_pipeline", status="error", latency_ms=5.0, item_count=0, error="timeout")],
    )
    search_svc = MagicMock(spec=SearchService)
    search_svc.search_news_fallback.return_value = (
        [_sample_tech_article().model_copy(update={"provider": "ddg_news_fallback"})],
        [ProviderTrace(provider="ddg_news_fallback", status="ok", latency_ms=210.0, item_count=1)],
    )

    wf = NewsGenieWorkflow(settings=_keyless_settings(), news_service=news_svc, search_service=search_svc)
    out = wf.invoke("Latest technology news", thread_id="t-fb-tier3")

    assert out.fallback_used is True
    assert len(out.articles) == 1
    assert out.node_path == ["classify_query", "fetch_news", "verify_and_filter", "generate_response"]
    assert "Fallback Notice" in out.answer


def test_workflow_total_outage_routes_to_handle_fallback():
    news_svc = MagicMock(spec=NewsService)
    news_svc.fetch_news.return_value = (
        [],
        [ProviderTrace(provider="news_pipeline", status="error", latency_ms=1.0, item_count=0, error="outage")],
    )
    search_svc = MagicMock(spec=SearchService)
    search_svc.search_news_fallback.return_value = (
        [],
        [ProviderTrace(provider="ddg_news_fallback", status="error", latency_ms=1.0, item_count=0, error="outage")],
    )

    wf = NewsGenieWorkflow(settings=_keyless_settings(), news_service=news_svc, search_service=search_svc)
    out = wf.invoke("Latest sports headlines", thread_id="t-outage")

    assert out.fallback_used is True
    assert out.articles == []
    assert out.node_path == ["classify_query", "fetch_news", "handle_fallback", "generate_response"]
    assert out.llm_mode == "safe_fallback"
    assert "Temporarily Unavailable" in out.answer


def test_workflow_hybrid_query_combines_news_and_web_search():
    news_svc = MagicMock(spec=NewsService)
    news_svc.fetch_news.return_value = (
        [_sample_tech_article()],
        [ProviderTrace(provider="rss:TechCrunch", status="ok", latency_ms=90.0, item_count=1)],
    )
    search_svc = MagicMock(spec=SearchService)
    search_svc.web_search.return_value = (
        [
            WebResult(
                title="AI Accelerator Architecture Overview",
                url="https://en.wikipedia.org/wiki/AI_accelerator",
                snippet="Specialized hardware designed to accelerate neural network inference.",
                domain="wikipedia.org",
                provider="duckduckgo",
                credibility_score=0.82,
                credibility_tier="Tier 2 - Established",
            )
        ],
        [ProviderTrace(provider="duckduckgo", status="ok", latency_ms=180.0, item_count=1)],
    )

    wf = NewsGenieWorkflow(settings=_keyless_settings(), news_service=news_svc, search_service=search_svc)
    out = wf.invoke(
        "Explain how AI accelerators work and give me the latest technology news today",
        thread_id="t-hybrid",
    )

    assert out.intent == "hybrid"
    assert out.node_path == ["classify_query", "fetch_news", "web_search", "verify_and_filter", "generate_response"]
    assert len(out.articles) == 1
    assert len(out.web_results) == 1


def test_workflow_session_memory_isolation():
    news_svc = MagicMock(spec=NewsService)
    search_svc = MagicMock(spec=SearchService)
    wf = NewsGenieWorkflow(settings=_keyless_settings(), news_service=news_svc, search_service=search_svc)

    wf.invoke("hello", thread_id="session-A")
    wf.invoke("?", thread_id="session-B")

    state_a = wf.graph.get_state({"configurable": {"thread_id": "session-A"}}).values
    state_b = wf.graph.get_state({"configurable": {"thread_id": "session-B"}}).values
    assert len(state_a["messages"]) == 2
    assert len(state_b["messages"]) == 2
    assert state_a["messages"][0].content == "hello"
    assert state_b["messages"][0].content == "?"


def test_mermaid_export_contains_all_nodes():
    wf = NewsGenieWorkflow(settings=_keyless_settings())
    mermaid = wf.export_mermaid()
    for node in (
        "classify_query",
        "fetch_news",
        "web_search",
        "verify_and_filter",
        "handle_fallback",
        "generate_response",
    ):
        assert node in mermaid
