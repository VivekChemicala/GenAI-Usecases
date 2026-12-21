# NewsGenie – AI-Powered Information & News Assistant

NewsGenie is a unified AI assistant built with **LangGraph**, **OpenAI**, **Real-Time News APIs / Verified RSS Feeds**, **DuckDuckGo / Tavily Web Search**, and **Streamlit**. It differentiates between general knowledge queries, real-time news requests (Technology, Finance, Sports, General), and hybrid queries while filtering misinformation and handling API failures gracefully.

## Key Features

- **Query Differentiation & Conversation Memory**: LangGraph `StateGraph` with `MemorySaver` checkpointing classifies queries into `news`, `general`, `hybrid`, or `clarify` while preserving multi-turn session context.
- **Multi-Tier Real-Time News Integration**:
  - Tier 1: NewsAPI.org / GNews API (when API keys are provided)
  - Tier 2: Parallel verified live RSS feeds (BBC, TechCrunch, Ars Technica, The Verge, CNBC, MarketWatch, ESPN, CBS Sports, NPR) — works out of the box with zero news API keys
  - Tier 3: DuckDuckGo News / Tavily web-search fallback for outages or niche topics
  - Tier 4: Safe degraded fallback mode when all external sources fail or keys are missing
- **Misinformation & Source Credibility Guard**: Domain tier scoring (Tier 1 Verified → Flagged Low), sensationalist/clickbait headline detection, and URL/title deduplication.
- **Interactive Streamlit Frontend**: Category selector, quick live briefings, credibility-badged article cards, multi-session management, LangGraph execution trace viewer, cache telemetry, and simulated outage toggles.

## Quick Start

```bash
git clone <your-repo-url>
cd newsgenie
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # optional: add OPENAI_API_KEY, NEWSAPI_KEY, GNEWS_API_KEY, TAVILY_API_KEY

# Run Streamlit UI
streamlit run app.py

# Run test suite
pytest -v
```

## Project Structure

```text
newsgenie/
├── app.py                     # Streamlit frontend
├── newsgenie/
│   ├── config.py              # Settings & provider status diagnostics
│   ├── models.py              # Pydantic schemas (Article, WebResult, WorkflowOutput)
│   ├── cache.py               # Thread-safe TTL cache with hit/miss metrics
│   ├── credibility.py         # Source credibility scoring & misinformation filtering
│   ├── news_service.py        # Multi-tier NewsAPI / GNews / Verified RSS fetcher
│   ├── search_service.py      # Tavily / DuckDuckGo web search & news fallback
│   └── graph.py               # LangGraph StateGraph workflow & MemorySaver
├── tests/
│   └── test_newsgenie.py      # Unit & integration test suite
└── docs/
    ├── NewsGenie_LMS_Report.md
    └── NewsGenie_LMS_Report.pdf
```
