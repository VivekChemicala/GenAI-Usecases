"""LangGraph workflow for NewsGenie: query differentiation, real-time retrieval, credibility filtering, and fallbacks."""

from __future__ import annotations

import re
import time
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from newsgenie.config import Settings, get_settings
from newsgenie.credibility import verify_and_filter_articles
from newsgenie.models import (
    Article,
    ClassificationResult,
    NewsCategory,
    ProviderTrace,
    WebResult,
    WorkflowOutput,
)
from newsgenie.news_service import NewsService
from newsgenie.search_service import SearchService

TECH_KEYWORDS = {
    "ai", "artificial intelligence", "llm", "tech", "technology", "software", "hardware",
    "apple", "google", "microsoft", "nvidia", "openai", "anthropic", "meta", "amazon",
    "semiconductor", "chip", "chips", "cybersecurity", "cloud", "startup", "robot",
    "quantum", "iphone", "android", "linux", "gpu", "datacenter", "gadget",
}

FINANCE_KEYWORDS = {
    "finance", "financial", "stock", "stocks", "market", "markets", "economy", "economic",
    "inflation", "fed", "federal reserve", "interest rate", "earnings", "ipo", "crypto",
    "bitcoin", "wall street", "s&p", "nasdaq", "dow", "bond", "treasury", "recession",
    "bank", "banking", "gdp", "tariff", "tariffs", "invest", "investing", "portfolio",
}

SPORTS_KEYWORDS = {
    "sports", "sport", "nfl", "nba", "mlb", "nhl", "soccer", "football", "basketball",
    "baseball", "tennis", "golf", "cricket", "f1", "formula 1", "olympics", "ufc",
    "championship", "playoffs", "tournament", "match", "score", "scores", "league",
    "premier league", "world cup", "espn", "athlete", "coach", "transfer",
}

NEWS_SIGNAL_WORDS = {
    "news", "latest", "headlines", "today", "breaking", "recent", "update", "updates",
    "happening", "trending", "this week", "current", "top stories", "what happened",
    "give me", "show me", "fetch", "briefing", "roundup",
}

GENERAL_EXPLAIN_PREFIXES = (
    "what is ", "what are ", "how does ", "how do ", "why does ", "why do ",
    "explain ", "define ", "compare ", "difference between ", "who invented ",
    "summarize ", "can you explain", "tell me about ",
)

WEB_SEARCH_TRIGGERS = {
    "current", "price", "who is the", "ceo", "population", "release date", "version",
    "2025", "2026", "compare", "best", "official", "statistics", "data",
}


class NewsGenieState(TypedDict):
    """Typed state flowing through the NewsGenie LangGraph StateGraph."""

    messages: Annotated[list[BaseMessage], add_messages]
    user_query: str
    selected_category: str
    min_credibility: float
    simulate_news_failure: bool
    simulate_search_failure: bool
    classification: dict[str, Any]
    raw_articles: list[dict[str, Any]]
    verified_articles: list[dict[str, Any]]
    filtered_out_count: int
    web_results: list[dict[str, Any]]
    provider_traces: list[dict[str, Any]]
    node_path: list[str]
    fallback_used: bool
    fallback_reason: str | None
    warnings: list[str]
    answer: str
    llm_mode: str


def rule_based_classify(query: str, selected_category: str = "auto") -> ClassificationResult:
    """Deterministic fallback query classifier used when OpenAI is unconfigured or unavailable."""
    q = (query or "").strip()
    q_low = q.lower()

    if len(q) < 3 or q_low in {"hi", "hello", "hey", "help", "?"}:
        if q_low in {"hi", "hello", "hey", "help"}:
            return ClassificationResult(
                intent="general",
                category="general",
                search_query="",
                needs_web_search=False,
                confidence=0.95,
                reasoning="Greeting or help request handled directly.",
                classifier_mode="rule_based",
            )
        return ClassificationResult(
            intent="clarify",
            category="general",
            search_query="",
            needs_web_search=False,
            confidence=0.9,
            reasoning="Query is too short or ambiguous to classify reliably.",
            classifier_mode="rule_based",
        )

    # Detect category
    category: NewsCategory = "general"
    if selected_category in {"technology", "finance", "sports"}:
        category = selected_category  # type: ignore[assignment]
    else:
        tech_hits = sum(1 for kw in TECH_KEYWORDS if kw in q_low)
        fin_hits = sum(1 for kw in FINANCE_KEYWORDS if kw in q_low)
        sport_hits = sum(1 for kw in SPORTS_KEYWORDS if kw in q_low)
        best = max((tech_hits, "technology"), (fin_hits, "finance"), (sport_hits, "sports"))
        if best[0] > 0:
            category = best[1]  # type: ignore[assignment]

    has_news_signal = any(sig in q_low for sig in NEWS_SIGNAL_WORDS)
    has_general_prefix = q_low.startswith(GENERAL_EXPLAIN_PREFIXES)
    has_web_trigger = any(trig in q_low for trig in WEB_SEARCH_TRIGGERS)

    if has_news_signal and has_general_prefix:
        intent = "hybrid"
        needs_web = True
        reasoning = "Combines conceptual explanation with request for current news updates."
    elif has_news_signal or (
        selected_category in {"technology", "finance", "sports"}
        and not has_general_prefix
        and len(q.split()) <= 6
    ):
        intent = "news"
        needs_web = False
        reasoning = f"Detected real-time news intent in category '{category}'."
    elif has_general_prefix:
        intent = "general"
        needs_web = has_web_trigger
        reasoning = "Detected general knowledge or explanatory query."
    else:
        # Default heuristic: category-specific topical queries without explain prefix -> hybrid
        if category != "general" and any(w in q_low for w in ("impact", "outlook", "trend", "status")):
            intent = "hybrid"
            needs_web = True
            reasoning = "Topical query combining background analysis and current developments."
        else:
            intent = "general"
            needs_web = has_web_trigger or len(q.split()) >= 4
            reasoning = "General informational query; web search enabled for fresh context."

    return ClassificationResult(
        intent=intent,  # type: ignore[arg-type]
        category=category,
        search_query=q,
        needs_web_search=needs_web,
        confidence=0.80,
        reasoning=reasoning,
        classifier_mode="rule_based",
    )


class NewsGenieWorkflow:
    """Compiled LangGraph StateGraph orchestrating NewsGenie end-to-end."""

    def __init__(
        self,
        settings: Settings | None = None,
        news_service: NewsService | None = None,
        search_service: SearchService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.news_service = news_service or NewsService(self.settings)
        self.search_service = search_service or SearchService(self.settings)
        self.checkpointer = MemorySaver()
        self._llm: ChatOpenAI | None = None
        if self.settings.has_openai:
            self._llm = ChatOpenAI(
                model=self.settings.openai_model,
                api_key=self.settings.openai_api_key,
                temperature=0.2,
                timeout=20,
                max_retries=1,
            )
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(NewsGenieState)

        builder.add_node("classify_query", self._node_classify_query)
        builder.add_node("fetch_news", self._node_fetch_news)
        builder.add_node("web_search", self._node_web_search)
        builder.add_node("verify_and_filter", self._node_verify_and_filter)
        builder.add_node("handle_fallback", self._node_handle_fallback)
        builder.add_node("generate_response", self._node_generate_response)

        builder.add_edge(START, "classify_query")

        builder.add_conditional_edges(
            "classify_query",
            self._route_after_classify,
            {
                "fetch_news": "fetch_news",
                "web_search": "web_search",
                "generate_response": "generate_response",
            },
        )

        builder.add_conditional_edges(
            "fetch_news",
            self._route_after_news,
            {
                "web_search": "web_search",
                "verify_and_filter": "verify_and_filter",
                "handle_fallback": "handle_fallback",
            },
        )

        builder.add_conditional_edges(
            "web_search",
            self._route_after_web_search,
            {
                "verify_and_filter": "verify_and_filter",
                "handle_fallback": "handle_fallback",
                "generate_response": "generate_response",
            },
        )

        builder.add_conditional_edges(
            "verify_and_filter",
            self._route_after_verify,
            {
                "generate_response": "generate_response",
                "handle_fallback": "handle_fallback",
            },
        )

        builder.add_edge("handle_fallback", "generate_response")
        builder.add_edge("generate_response", END)

        return builder.compile(checkpointer=self.checkpointer)

    def export_mermaid(self) -> str:
        """Return Mermaid diagram syntax directly from the compiled LangGraph."""
        return self.graph.get_graph().draw_mermaid()

    # -------------------- Routing functions --------------------

    @staticmethod
    def _route_after_classify(state: NewsGenieState) -> str:
        cls = state.get("classification") or {}
        intent = cls.get("intent", "general")
        if intent in {"news", "hybrid"}:
            return "fetch_news"
        if intent == "general" and cls.get("needs_web_search"):
            return "web_search"
        return "generate_response"

    @staticmethod
    def _route_after_news(state: NewsGenieState) -> str:
        cls = state.get("classification") or {}
        if cls.get("intent") == "hybrid":
            return "web_search"
        if state.get("raw_articles"):
            return "verify_and_filter"
        return "handle_fallback"

    @staticmethod
    def _route_after_web_search(state: NewsGenieState) -> str:
        cls = state.get("classification") or {}
        intent = cls.get("intent", "general")
        if state.get("raw_articles"):
            return "verify_and_filter"
        if intent == "hybrid" and not state.get("web_results"):
            return "handle_fallback"
        return "generate_response"

    @staticmethod
    def _route_after_verify(state: NewsGenieState) -> str:
        cls = state.get("classification") or {}
        intent = cls.get("intent", "general")
        if intent == "news" and not state.get("verified_articles"):
            return "handle_fallback"
        return "generate_response"

    # -------------------- Graph nodes --------------------

    def _node_classify_query(self, state: NewsGenieState) -> dict[str, Any]:
        query = state["user_query"]
        selected_category = state.get("selected_category", "auto")
        warnings = list(state.get("warnings", []))
        node_path = list(state.get("node_path", [])) + ["classify_query"]

        # Build brief conversation context from prior turns
        history_snippet = ""
        prior_msgs = state.get("messages", [])[:-1]  # exclude current turn if already appended
        if prior_msgs:
            tail = prior_msgs[-4:]
            lines = []
            for m in tail:
                role = "User" if isinstance(m, HumanMessage) else "Assistant"
                content = str(m.content)[:200]
                lines.append(f"{role}: {content}")
            history_snippet = "\n".join(lines)

        result: ClassificationResult | None = None
        if self._llm is not None:
            try:
                structured_llm = self._llm.with_structured_output(ClassificationResult)
                sys_prompt = (
                    "You are NewsGenie's query router. Classify the user's CURRENT request accurately:\n"
                    "- intent='news': user wants latest/recent headlines, current events, breaking updates, "
                    "or category news (technology, finance, sports, general).\n"
                    "- intent='general': evergreen knowledge, explanations, definitions, how-to, conceptual questions "
                    "(e.g. 'What is RAG?', 'Explain inflation'), or greetings — even if earlier turns were about news.\n"
                    "- intent='hybrid': user EXPLICITLY asks to combine conceptual analysis with current/recent news "
                    "(e.g. 'How do interest rate cuts work and what is the latest Fed news?').\n"
                    "- intent='clarify': query is too vague/incomplete to answer without clarification.\n"
                    "Set category to one of: technology, finance, sports, general.\n"
                    f"UI category selector override hint: '{selected_category}' (if not 'auto', prefer this category for news).\n"
                    "Set needs_web_search=True ONLY when a general/hybrid query benefits from live external references."
                )
                user_prompt = f"User query: {query}"
                if history_snippet:
                    user_prompt = f"Recent conversation:\n{history_snippet}\n\nCurrent user query: {query}"
                parsed = structured_llm.invoke(
                    [SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)]
                )
                if isinstance(parsed, ClassificationResult):
                    result = parsed.model_copy(update={"classifier_mode": "llm"})
            except Exception as exc:
                warnings.append(f"LLM classifier unavailable ({exc}); switched to rule-based classifier.")

        if result is None:
            result = rule_based_classify(query, selected_category=selected_category)

        # Honor explicit UI category selection when user chose a specific category for news
        if selected_category in {"technology", "finance", "sports"} and result.intent in {"news", "hybrid"}:
            result = result.model_copy(update={"category": selected_category})  # type: ignore[arg-type]

        return {
            "classification": result.model_dump(),
            "node_path": node_path,
            "warnings": warnings,
        }

    def _node_fetch_news(self, state: NewsGenieState) -> dict[str, Any]:
        cls = state["classification"]
        category: NewsCategory = cls.get("category", "general")
        search_query = cls.get("search_query") or state["user_query"]
        simulate_news_failure = state.get("simulate_news_failure", False)
        simulate_search_failure = state.get("simulate_search_failure", False)

        traces = list(state.get("provider_traces", []))
        warnings = list(state.get("warnings", []))
        node_path = list(state.get("node_path", [])) + ["fetch_news"]
        fallback_used = state.get("fallback_used", False)
        fallback_reason = state.get("fallback_reason")

        articles, news_traces = self.news_service.fetch_news(
            category=category,
            query=search_query,
            max_results=8,
            simulate_failure=simulate_news_failure,
        )
        traces.extend(t.model_dump() for t in news_traces)

        # Automatic Tier-3 fallback: if primary News API + RSS returned nothing, try DuckDuckGo News
        if not articles:
            fallback_used = True
            fallback_reason = (
                "Primary News API / RSS feeds returned no matching articles; "
                "falling back to live DuckDuckGo News search."
            )
            warnings.append(fallback_reason)
            fb_articles, fb_traces = self.search_service.search_news_fallback(
                query=search_query,
                category=category,
                max_results=6,
                simulate_failure=simulate_search_failure,
            )
            traces.extend(t.model_dump() for t in fb_traces)
            articles.extend(fb_articles)

        return {
            "raw_articles": [a.model_dump() for a in articles],
            "provider_traces": traces,
            "node_path": node_path,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "warnings": warnings,
        }

    def _node_web_search(self, state: NewsGenieState) -> dict[str, Any]:
        cls = state["classification"]
        search_query = cls.get("search_query") or state["user_query"]
        simulate_search_failure = state.get("simulate_search_failure", False)

        traces = list(state.get("provider_traces", []))
        warnings = list(state.get("warnings", []))
        node_path = list(state.get("node_path", [])) + ["web_search"]
        fallback_used = state.get("fallback_used", False)
        fallback_reason = state.get("fallback_reason")

        results, search_traces = self.search_service.web_search(
            query=search_query,
            max_results=5,
            simulate_failure=simulate_search_failure,
        )
        traces.extend(t.model_dump() for t in search_traces)

        if not results:
            fallback_used = True
            reason = "Web search returned no external results; answering with available context."
            fallback_reason = fallback_reason or reason
            warnings.append(reason)

        return {
            "web_results": [r.model_dump() for r in results],
            "provider_traces": traces,
            "node_path": node_path,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "warnings": warnings,
        }

    def _node_verify_and_filter(self, state: NewsGenieState) -> dict[str, Any]:
        node_path = list(state.get("node_path", [])) + ["verify_and_filter"]
        warnings = list(state.get("warnings", []))
        min_credibility = state.get("min_credibility", 0.50)

        raw = [Article(**a) for a in state.get("raw_articles", [])]
        verified, filtered_out = verify_and_filter_articles(
            raw,
            min_credibility=min_credibility,
            max_items=6,
        )

        if filtered_out > 0:
            warnings.append(
                f"Misinformation guard filtered out {filtered_out} low-credibility or flagged item(s)."
            )

        return {
            "verified_articles": [a.model_dump() for a in verified],
            "filtered_out_count": filtered_out,
            "node_path": node_path,
            "warnings": warnings,
        }

    def _node_handle_fallback(self, state: NewsGenieState) -> dict[str, Any]:
        node_path = list(state.get("node_path", [])) + ["handle_fallback"]
        warnings = list(state.get("warnings", []))
        cls = state.get("classification") or {}
        category = cls.get("category", "general")

        if state.get("filtered_out_count", 0) > 0 and not state.get("verified_articles"):
            reason = (
                f"All retrieved {category} items were filtered out by the misinformation & credibility guard "
                f"(threshold >= {state.get('min_credibility', 0.50):.2f})."
            )
        else:
            reason = (
                f"All real-time news providers and web-news fallback were unavailable or returned "
                f"no matching {category} articles."
            )

        warnings.append(reason)
        return {
            "node_path": node_path,
            "fallback_used": True,
            "fallback_reason": reason,
            "warnings": warnings,
        }

    def _node_generate_response(self, state: NewsGenieState) -> dict[str, Any]:
        node_path = list(state.get("node_path", [])) + ["generate_response"]
        cls = state.get("classification") or {}
        intent = cls.get("intent", "general")
        category = cls.get("category", "general")
        query = state["user_query"]
        warnings = list(state.get("warnings", []))
        verified_articles = [Article(**a) for a in state.get("verified_articles", [])]
        web_results = [WebResult(**w) for w in state.get("web_results", [])]
        fallback_used = state.get("fallback_used", False)
        fallback_reason = state.get("fallback_reason")

        # Handle clarification requests directly
        if intent == "clarify":
            answer = (
                "Could you share a bit more detail about what you're looking for? "
                "For example, you can ask for **latest Technology, Finance, or Sports news**, "
                "or ask any **general question** (e.g., *'Explain how Federal Reserve interest rates work'*)."
            )
            return {
                "answer": answer,
                "messages": [AIMessage(content=answer)],
                "node_path": node_path,
                "llm_mode": "direct_clarify",
            }

        # Handle total news outage fallback transparently
        if fallback_used and intent == "news" and not verified_articles:
            answer = (
                f"### Real-Time News Temporarily Unavailable ({category.title()})\n\n"
                f"**What happened:** {fallback_reason or 'Live news feeds could not be reached.'}\n\n"
                "**How NewsGenie protects you:** Rather than fabricating headlines or citing unverified sources, "
                "NewsGenie has switched to safe fallback mode.\n\n"
                "**Suggested next steps:**\n"
                "- Click **Refresh** or try again in a moment (cached feeds auto-recover on the next live fetch).\n"
                "- Broaden your query or switch categories (**Technology**, **Finance**, **Sports**, **General**).\n"
                "- If *Verified Sources Only* mode is enabled, try standard credibility filtering.\n"
                "- You can still ask general conceptual or evergreen questions right now!"
            )
            return {
                "answer": answer,
                "messages": [AIMessage(content=answer)],
                "node_path": node_path,
                "llm_mode": "safe_fallback",
            }

        # Synthesize with OpenAI LLM when available
        if self._llm is not None:
            try:
                context_blocks: list[str] = []
                if verified_articles:
                    art_lines = [
                        f"[{i}] {a.title} | Source: {a.source} ({a.credibility_tier}, score {a.credibility_score}) "
                        f"| Published: {a.published_at[:16]} | URL: {a.url}\n    Summary: {a.summary}"
                        for i, a in enumerate(verified_articles, 1)
                    ]
                    context_blocks.append("VERIFIED REAL-TIME NEWS ARTICLES:\n" + "\n".join(art_lines))

                if web_results:
                    web_lines = [
                        f"[W{i}] {w.title} | Domain: {w.domain} ({w.credibility_tier}) | URL: {w.url}\n"
                        f"    Snippet: {w.snippet}"
                        for i, w in enumerate(web_results, 1)
                    ]
                    context_blocks.append("EXTERNAL WEB SEARCH RESULTS:\n" + "\n".join(web_lines))

                system_prompt = (
                    "You are NewsGenie, an accurate, trustworthy AI information and news assistant.\n"
                    "Guidelines:\n"
                    "1. Ground news updates strictly in the VERIFIED REAL-TIME NEWS ARTICLES provided below. "
                    "Never invent headlines, dates, or URLs.\n"
                    "2. Cite sources inline using Markdown links or publisher names (e.g., **BBC Technology**, **CNBC**).\n"
                    "3. Present news clearly with concise bullet takeaways and highlight key themes.\n"
                    "4. For general or hybrid queries, combine clear explanation with any EXTERNAL WEB SEARCH RESULTS.\n"
                    "5. If fallback_used is true, briefly note the fallback transparency at the top without alarm.\n"
                    "6. Maintain conversational continuity using prior messages in the thread."
                )

                # Include up to last 6 conversation messages for multi-turn continuity
                convo_msgs: list[BaseMessage] = [SystemMessage(content=system_prompt)]
                prior = state.get("messages", [])[:-1]
                convo_msgs.extend(prior[-6:])

                augmented_user = f"User query: {query}\nDetected intent: {intent} | Category: {category}"
                if fallback_used and fallback_reason:
                    augmented_user += f"\nFallback note: {fallback_reason}"
                if context_blocks:
                    augmented_user += "\n\n" + "\n\n".join(context_blocks)

                convo_msgs.append(HumanMessage(content=augmented_user))
                resp = self._llm.invoke(convo_msgs)
                answer = str(resp.content).strip()
                return {
                    "answer": answer,
                    "messages": [AIMessage(content=answer)],
                    "node_path": node_path,
                    "llm_mode": f"openai:{self.settings.openai_model}",
                }
            except Exception as exc:
                warnings.append(f"OpenAI synthesis failed ({exc}); using deterministic structured formatter.")

        # Deterministic fallback response when OpenAI API key is missing or call fails
        answer = self._deterministic_synthesize(
            query=query,
            intent=intent,
            category=category,
            articles=verified_articles,
            web_results=web_results,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
        )
        return {
            "answer": answer,
            "messages": [AIMessage(content=answer)],
            "node_path": node_path,
            "warnings": warnings,
            "llm_mode": "deterministic_fallback",
        }

    @staticmethod
    def _deterministic_synthesize(
        query: str,
        intent: str,
        category: str,
        articles: list[Article],
        web_results: list[WebResult],
        fallback_used: bool,
        fallback_reason: str | None,
    ) -> str:
        parts: list[str] = []
        if fallback_used and fallback_reason:
            parts.append(f"> **Fallback Notice:** {fallback_reason}\n")

        if articles:
            parts.append(f"### Latest Verified {category.title()} News\n")
            for idx, art in enumerate(articles, 1):
                parts.append(
                    f"{idx}. **[{art.title}]({art.url})** — *{art.source}* "
                    f"(`{art.credibility_tier}`, score {art.credibility_score})\n"
                    f"   {art.summary or 'Open link for full story.'}"
                )

        if web_results:
            parts.append("\n### External Web References\n")
            for idx, res in enumerate(web_results, 1):
                parts.append(
                    f"{idx}. **[{res.title}]({res.url})** (`{res.domain or res.provider}`)\n"
                    f"   {res.snippet}"
                )

        if not articles and not web_results:
            parts.append(
                f"I received your query (*\"{query}\"*). OpenAI LLM synthesis is currently running in "
                "offline/keyless fallback mode and no live web results were retrieved. "
                "Set `OPENAI_API_KEY` in `.env` for full conversational AI synthesis, or select a "
                "live news category (**Technology**, **Finance**, **Sports**) to fetch verified real-time headlines."
            )

        return "\n\n".join(parts)

    # -------------------- Public invoke API --------------------

    def invoke(
        self,
        query: str,
        thread_id: str = "default",
        selected_category: str = "auto",
        min_credibility: float = 0.50,
        simulate_news_failure: bool = False,
        simulate_search_failure: bool = False,
    ) -> WorkflowOutput:
        """Execute one conversational turn through the compiled LangGraph workflow."""
        t0 = time.perf_counter()
        initial_state: NewsGenieState = {
            "messages": [HumanMessage(content=query)],
            "user_query": query,
            "selected_category": selected_category,
            "min_credibility": min_credibility,
            "simulate_news_failure": simulate_news_failure,
            "simulate_search_failure": simulate_search_failure,
            "classification": {},
            "raw_articles": [],
            "verified_articles": [],
            "filtered_out_count": 0,
            "web_results": [],
            "provider_traces": [],
            "node_path": [],
            "fallback_used": False,
            "fallback_reason": None,
            "warnings": [],
            "answer": "",
            "llm_mode": "unknown",
        }

        final_state = self.graph.invoke(
            initial_state,
            config={"configurable": {"thread_id": thread_id}},
        )

        total_ms = round((time.perf_counter() - t0) * 1000, 1)
        cls = final_state.get("classification") or {}

        return WorkflowOutput(
            answer=final_state.get("answer", ""),
            intent=cls.get("intent", "general"),
            category=cls.get("category", "general"),
            search_query=cls.get("search_query", query),
            articles=[Article(**a) for a in final_state.get("verified_articles", [])],
            filtered_out_count=final_state.get("filtered_out_count", 0),
            web_results=[WebResult(**w) for w in final_state.get("web_results", [])],
            fallback_used=final_state.get("fallback_used", False),
            fallback_reason=final_state.get("fallback_reason"),
            provider_traces=[ProviderTrace(**t) for t in final_state.get("provider_traces", [])],
            node_path=final_state.get("node_path", []),
            total_latency_ms=total_ms,
            warnings=final_state.get("warnings", []),
            classifier_mode=cls.get("classifier_mode", "rule_based"),
            llm_mode=final_state.get("llm_mode", "unknown"),
        )
