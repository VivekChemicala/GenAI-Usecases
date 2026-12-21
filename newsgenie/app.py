"""NewsGenie – Streamlit Web Application."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

import streamlit as st

from newsgenie.config import get_settings
from newsgenie.graph import NewsGenieWorkflow
from newsgenie.models import Article, WorkflowOutput

st.set_page_config(
    page_title="NewsGenie – AI Information & News Assistant",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
    color: #ffffff;
    padding: 1.25rem 1.5rem;
    border-radius: 12px;
    margin-bottom: 1rem;
}
.hero-banner h1 {
    margin: 0 0 0.25rem 0;
    font-size: 1.75rem;
    font-weight: 700;
    color: #ffffff;
}
.hero-banner p {
    margin: 0;
    font-size: 0.95rem;
    color: #dbeafe;
}
.article-card {
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.65rem;
    background-color: #ffffff;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.article-title {
    font-weight: 600;
    font-size: 0.98rem;
    margin-bottom: 0.3rem;
}
.article-title a {
    color: #0f172a;
    text-decoration: none;
}
.article-title a:hover {
    color: #1d4ed8;
    text-decoration: underline;
}
.article-meta {
    font-size: 0.8rem;
    color: #475569;
    margin-bottom: 0.35rem;
}
.article-summary {
    font-size: 0.88rem;
    color: #334155;
    margin: 0;
}
.badge {
    display: inline-block;
    padding: 0.12rem 0.5rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    margin-right: 0.4rem;
}
.badge-tier1 { background: #dcfce7; color: #166534; }
.badge-tier2 { background: #dbeafe; color: #1e40af; }
.badge-tier3 { background: #fef3c7; color: #92400e; }
.badge-flagged { background: #fee2e2; color: #991b1b; }
.badge-intent { background: #ede9fe; color: #5b21b6; }
.badge-fallback { background: #ffedd5; color: #9a3412; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_workflow() -> NewsGenieWorkflow:
    return NewsGenieWorkflow(settings=get_settings())


def _init_session_state() -> None:
    if "sessions" not in st.session_state:
        first_id = f"session-{uuid.uuid4().hex[:8]}"
        st.session_state.sessions = {
            first_id: {
                "title": "Session 1",
                "created_at": datetime.now(timezone.utc).strftime("%H:%M UTC"),
                "history": [],
            }
        }
        st.session_state.active_session_id = first_id
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _badge_class(tier: str) -> str:
    if tier.startswith("Tier 1"):
        return "badge-tier1"
    if tier.startswith("Tier 2"):
        return "badge-tier2"
    if tier.startswith("Tier 3"):
        return "badge-tier3"
    return "badge-flagged"


def _render_article_cards(articles: list[Article]) -> None:
    if not articles:
        return
    st.markdown(f"**Verified Sources ({len(articles)})**")
    cols = st.columns(2)
    for idx, art in enumerate(articles):
        bcls = _badge_class(art.credibility_tier)
        pub = art.published_at[:16].replace("T", " ") if art.published_at else ""
        card_html = f"""
        <div class="article-card">
            <div class="article-title"><a href="{art.url}" target="_blank" rel="noopener">{art.title}</a></div>
            <div class="article-meta">
                <span class="badge {bcls}">{art.credibility_tier} ({art.credibility_score:.2f})</span>
                <strong>{art.source}</strong> · {art.category.title()} · {pub}
            </div>
            <p class="article-summary">{art.summary or "Open source link to read full article."}</p>
        </div>
        """
        with cols[idx % 2]:
            st.markdown(card_html, unsafe_allow_html=True)


def _render_trace(output: WorkflowOutput) -> None:
    intent_pill = f'<span class="badge badge-intent">Intent: {output.intent}</span>'
    cat_pill = f'<span class="badge badge-tier2">Category: {output.category}</span>'
    fb_pill = (
        '<span class="badge badge-fallback">Fallback Active</span>'
        if output.fallback_used
        else ""
    )
    st.markdown(f"{intent_pill}{cat_pill}{fb_pill}", unsafe_allow_html=True)

    with st.expander(
        f"Workflow Trace · {' → '.join(output.node_path)} · {output.total_latency_ms:.0f} ms",
        expanded=False,
    ):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Intent", output.intent.title())
        c2.metric("Category", output.category.title())
        c3.metric("Filtered Out", output.filtered_out_count)
        c4.metric("Latency", f"{output.total_latency_ms:.0f} ms")

        st.caption(
            f"Classifier: `{output.classifier_mode}` · Synthesizer: `{output.llm_mode}` · "
            f"Search query: `{output.search_query}`"
        )
        if output.warnings:
            for warn in output.warnings:
                st.warning(warn)

        if output.provider_traces:
            rows = [
                {
                    "Provider": t.provider,
                    "Status": t.status,
                    "Items": t.item_count,
                    "Latency (ms)": t.latency_ms,
                    "Error": t.error or "",
                }
                for t in output.provider_traces
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

        if output.web_results:
            st.markdown("**External Web Search Results**")
            for w in output.web_results:
                st.markdown(f"- [{w.title}]({w.url}) (`{w.domain or w.provider}` · {w.credibility_tier})")


def _run_query(
    workflow: NewsGenieWorkflow,
    prompt: str,
    selected_category: str,
    min_credibility: float,
    simulate_news_failure: bool,
    simulate_search_failure: bool,
) -> None:
    session_id = st.session_state.active_session_id
    session = st.session_state.sessions[session_id]
    session["history"].append({"role": "user", "content": prompt})

    with st.spinner("NewsGenie is routing your query and verifying live sources..."):
        output = workflow.invoke(
            query=prompt,
            thread_id=session_id,
            selected_category=selected_category,
            min_credibility=min_credibility,
            simulate_news_failure=simulate_news_failure,
            simulate_search_failure=simulate_search_failure,
        )

    session["history"].append(
        {
            "role": "assistant",
            "content": output.answer,
            "output": output.model_dump(),
        }
    )


def main() -> None:
    _init_session_state()
    workflow = get_workflow()
    settings = get_settings()

    # -------------------- Sidebar --------------------
    with st.sidebar:
        st.title("NewsGenie Controls")

        st.subheader("1. News Category")
        cat_label = st.selectbox(
            "Select focus category",
            options=["Auto-Detect", "Technology", "Finance", "Sports", "General"],
            index=0,
            help="Choose Auto-Detect to let LangGraph classify the category, or lock to a specific news vertical.",
        )
        selected_category = "auto" if cat_label == "Auto-Detect" else cat_label.lower()

        st.markdown("**Quick Live Briefings**")
        b1, b2, b3 = st.columns(3)
        if b1.button("Tech", use_container_width=True):
            st.session_state.pending_prompt = "Give me the latest verified technology news headlines today."
        if b2.button("Finance", use_container_width=True):
            st.session_state.pending_prompt = "Give me the latest verified finance and markets news today."
        if b3.button("Sports", use_container_width=True):
            st.session_state.pending_prompt = "Give me the latest verified sports news headlines today."

        st.divider()
        st.subheader("2. Misinformation Guard")
        strict_mode = st.toggle(
            "Verified Tier-1 Sources Only (>= 0.85)",
            value=False,
            help="Filters out unverified or low-credibility sources and flags sensationalist clickbait.",
        )
        min_credibility = 0.85 if strict_mode else 0.50

        st.divider()
        st.subheader("3. Session Management")
        session_ids = list(st.session_state.sessions.keys())
        active_idx = session_ids.index(st.session_state.active_session_id)
        chosen_id = st.selectbox(
            "Active conversation",
            options=session_ids,
            index=active_idx,
            format_func=lambda sid: f"{st.session_state.sessions[sid]['title']} ({st.session_state.sessions[sid]['created_at']})",
        )
        st.session_state.active_session_id = chosen_id

        s1, s2 = st.columns(2)
        if s1.button("New Session", use_container_width=True):
            new_id = f"session-{uuid.uuid4().hex[:8]}"
            n = len(st.session_state.sessions) + 1
            st.session_state.sessions[new_id] = {
                "title": f"Session {n}",
                "created_at": datetime.now(timezone.utc).strftime("%H:%M UTC"),
                "history": [],
            }
            st.session_state.active_session_id = new_id
            st.rerun()

        if s2.button("Clear Chat", use_container_width=True):
            st.session_state.sessions[chosen_id]["history"] = []
            st.rerun()

        export_payload = json.dumps(st.session_state.sessions[chosen_id], indent=2, default=str)
        st.download_button(
            "Export Session JSON",
            data=export_payload,
            file_name=f"newsgenie_{chosen_id}.json",
            mime="application/json",
            use_container_width=True,
        )

        st.divider()
        st.subheader("4. API Status & Fallbacks")
        status = settings.get_provider_status()
        for name, info in status.items():
            icon = "🟢" if info["configured"] else "🟡"
            st.caption(f"{icon} **{name}**: {info['mode']}")

        news_cache_stats = workflow.news_service.cache.stats()
        search_cache_stats = workflow.search_service.cache.stats()
        st.caption(
            f"Cache — News: {news_cache_stats['size']} items ({news_cache_stats['hit_rate_pct']}% hit) | "
            f"Search: {search_cache_stats['size']} items ({search_cache_stats['hit_rate_pct']}% hit)"
        )
        if st.button("Clear Response Caches", use_container_width=True):
            workflow.news_service.cache.clear()
            workflow.search_service.cache.clear()
            st.toast("Caches cleared.")

        with st.expander("Simulate API Outages (Demo)", expanded=False):
            simulate_news_failure = st.checkbox("Simulate News API & RSS Outage", value=False)
            simulate_search_failure = st.checkbox("Simulate Web Search Outage", value=False)

    # -------------------- Main Content --------------------
    st.markdown(
        """
        <div class="hero-banner">
            <h1>NewsGenie – AI Information &amp; News Assistant</h1>
            <p>Unified LangGraph assistant for verified real-time news (Technology, Finance, Sports) and instant general Q&amp;A with misinformation filtering and automatic fallbacks.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_chat, tab_arch = st.tabs(["Assistant & Live News", "LangGraph Architecture & Fallback Design"])

    with tab_chat:
        # Sample prompt chips when conversation is empty
        active_session = st.session_state.sessions[st.session_state.active_session_id]
        if not active_session["history"]:
            st.markdown("**Try asking NewsGenie:**")
            p1, p2, p3, p4 = st.columns(4)
            if p1.button("Latest Technology News", use_container_width=True):
                st.session_state.pending_prompt = "What are the top technology news stories today?"
            if p2.button("Finance & Market Update", use_container_width=True):
                st.session_state.pending_prompt = "Give me the latest finance and stock market updates."
            if p3.button("Sports Headlines", use_container_width=True):
                st.session_state.pending_prompt = "What are the biggest sports headlines today?"
            if p4.button("General AI Question", use_container_width=True):
                st.session_state.pending_prompt = "Explain how Retrieval-Augmented Generation (RAG) reduces AI hallucinations."

        # Execute pending quick-button prompt if set
        if st.session_state.pending_prompt:
            queued = st.session_state.pending_prompt
            st.session_state.pending_prompt = None
            _run_query(
                workflow=workflow,
                prompt=queued,
                selected_category=selected_category,
                min_credibility=min_credibility,
                simulate_news_failure=simulate_news_failure,
                simulate_search_failure=simulate_search_failure,
            )
            st.rerun()

        # Render conversation history
        for msg in active_session["history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("output"):
                    out_obj = WorkflowOutput(**msg["output"])
                    _render_article_cards(out_obj.articles)
                    _render_trace(out_obj)

        # Chat input box
        if user_prompt := st.chat_input("Ask a general question or request real-time Technology, Finance, or Sports news..."):
            _run_query(
                workflow=workflow,
                prompt=user_prompt,
                selected_category=selected_category,
                min_credibility=min_credibility,
                simulate_news_failure=simulate_news_failure,
                simulate_search_failure=simulate_search_failure,
            )
            st.rerun()

    with tab_arch:
        st.subheader("Compiled LangGraph State Machine")
        st.markdown(
            "NewsGenie routes every user message through a deterministic **LangGraph `StateGraph`** "
            "backed by `MemorySaver` checkpointing for multi-turn conversation continuity:"
        )
        st.code(workflow.export_mermaid(), language="mermaid")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                """
                **Query Differentiation (`classify_query`)**
                - **`news`**: Real-time headlines or category updates → `fetch_news` → `verify_and_filter` → `generate_response`
                - **`general`**: Evergreen Q&A or explanations → optional `web_search` → `generate_response`
                - **`hybrid`**: Conceptual question + live news context → `fetch_news` → `web_search` → `verify_and_filter` → `generate_response`
                - **`clarify`**: Ambiguous/incomplete query → concise clarifying follow-up
                """
            )
        with c2:
            st.markdown(
                """
                **4-Tier Fallback & Error Handling**
                1. **Primary News APIs**: NewsAPI.org / GNews (when API keys are provided) with retry & exponential backoff
                2. **Zero-Key Live RSS Feeds**: Parallel verified Tier-1 publishers (BBC, TechCrunch, Ars Technica, CNBC, MarketWatch, ESPN)
                3. **Dynamic Web-News Fallback**: DuckDuckGo News / Tavily search if primary feeds fail or miss niche topics
                4. **Safe Degraded Mode**: Transparent fallback response if all external sources fail or OpenAI API key is missing
                """
            )


if __name__ == "__main__":
    main()
