"""Build and execute a self-contained NewsGenie_Source_Code.ipynb for LMS submission."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(".")


def _read_src(rel_path: str) -> str:
    return (ROOT / rel_path).read_text(encoding="utf-8")


def _strip_local_imports(code: str) -> str:
    """Convert package-relative `from newsgenie...` imports for self-contained notebook execution."""
    lines = []
    skip_multiline = False
    for line in code.splitlines():
        if skip_multiline:
            if ")" in line:
                skip_multiline = False
            continue
        if line.startswith("from newsgenie."):
            if "(" in line and ")" not in line:
                skip_multiline = True
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def build_notebook() -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.10"}

    cells = []

    def md(text: str) -> None:
        cells.append(nbformat.v4.new_markdown_cell(text.strip()))

    def py(code: str) -> None:
        cells.append(nbformat.v4.new_code_cell(code.strip()))

    # Title & Overview
    md(
        """
# NewsGenie – An AI-Powered Information and News Assistant
**Course-End Project 1 – Complete Self-Contained Source Code Notebook**

This notebook implements the complete **NewsGenie** system end-to-end:
1. **Configuration & Provider Diagnostics** (`Settings`, optional API keys with zero-key fallbacks)
2. **Data Models & Thread-Safe TTL Cache** (`Article`, `WebResult`, `WorkflowOutput`, `TTLCache`)
3. **Misinformation & Source Credibility Engine** (4-tier domain registry, clickbait/ALL-CAPS detection, URL & Jaccard title deduplication)
4. **Multi-Tier Real-Time News Service** (NewsAPI / GNews / Parallel Verified Tier-1 RSS Feeds) & **Dynamic Web Search** (Tavily / DuckDuckGo)
5. **LangGraph `StateGraph` Workflow** (`classify_query`, `fetch_news`, `web_search`, `verify_and_filter`, `handle_fallback`, `generate_response`) with `MemorySaver` multi-turn session checkpointing
6. **Live Verified Demonstrations** across Technology, Finance, Sports, General, Hybrid, Multi-Turn Memory, Tier-3 Fallback, and Tier-4 Safe Mode
7. **Automated Verification Suite** (unit & integration checks)
8. **Streamlit Frontend (`app.py`)** ready to run locally via `streamlit run app.py`

> **Security note:** No API keys are hardcoded in this notebook. Set `OPENAI_API_KEY` (and optional `NEWSAPI_KEY`, `GNEWS_API_KEY`, `TAVILY_API_KEY`) in your environment or `.env` file. Without `OPENAI_API_KEY`, NewsGenie automatically degrades to deterministic rule-based classification and structured synthesis.
        """
    )

    # 1. Dependencies & Environment
    md("## 1. Setup & Dependencies")
    py(
        """
# Uncomment to install dependencies in a fresh environment:
# %pip install -q langgraph langchain-core langchain-openai openai streamlit feedparser ddgs httpx pydantic pydantic-settings python-dotenv

import os
import json
from dotenv import load_dotenv

load_dotenv()
print("Environment loaded. OpenAI configured:", bool(os.getenv("OPENAI_API_KEY")))
        """
    )

    # 2. Config
    md("## 2. Configuration & Provider Health Diagnostics (`config.py`)")
    py(_strip_local_imports(_read_src("newsgenie/config.py")) + "\n\nsettings = get_settings()\nprint(json.dumps(settings.get_provider_status(), indent=2))")

    # 3. Models & Cache
    md("## 3. Data Models (`models.py`) & Thread-Safe TTL Cache (`cache.py`)")
    py(_strip_local_imports(_read_src("newsgenie/models.py")))
    py(_strip_local_imports(_read_src("newsgenie/cache.py")))

    # 4. Credibility Engine
    md("## 4. Misinformation & Source Credibility Engine (`credibility.py`)")
    py(_strip_local_imports(_read_src("newsgenie/credibility.py")))

    # 5. News & Search Services
    md("## 5. Multi-Tier Real-Time News Service (`news_service.py`) & Web Search (`search_service.py`)")
    py(_strip_local_imports(_read_src("newsgenie/news_service.py")))
    py(_strip_local_imports(_read_src("newsgenie/search_service.py")))

    # 6. LangGraph Workflow
    md("## 6. LangGraph `StateGraph` Workflow & `MemorySaver` Checkpointing (`graph.py`)")
    py(
        _strip_local_imports(_read_src("newsgenie/graph.py"))
        + "\n\nworkflow = NewsGenieWorkflow(settings=get_settings())\n"
        + 'print("Compiled LangGraph Mermaid Topology:\\n")\n'
        + "print(workflow.export_mermaid())"
    )

    # 7. Live Demos
    md("## 7. Live Real-Time Demonstrations\n\n### 7.1 Technology, Finance, and Sports Live Briefings")
    py(
        """
def show_result(label: str, out: WorkflowOutput) -> None:
    print("=" * 80)
    print(f"[{label}] intent={out.intent} | category={out.category} | fallback={out.fallback_used} | {out.total_latency_ms} ms")
    print(f"Node path: {' -> '.join(out.node_path)}")
    print(f"Classifier: {out.classifier_mode} | Synthesizer: {out.llm_mode}")
    if out.articles:
        print(f"Verified Articles ({len(out.articles)}, filtered out {out.filtered_out_count}):")
        for i, a in enumerate(out.articles[:4], 1):
            print(f"  {i}. [{a.credibility_tier} {a.credibility_score:.2f}] {a.source}: {a.title}")
    if out.web_results:
        print(f"External Web Results ({len(out.web_results)}):")
        for i, w in enumerate(out.web_results[:3], 1):
            print(f"  W{i}. [{w.credibility_tier}] {w.title} ({w.domain})")
    print("\\nSynthesized Response:\\n")
    print(out.answer[:900] + ("..." if len(out.answer) > 900 else ""))
    print()

for label, cat, prompt in [
    ("TECHNOLOGY NEWS", "technology", "Give me the latest verified technology news headlines today."),
    ("FINANCE NEWS", "finance", "Give me the latest verified finance and stock market news today."),
    ("SPORTS NEWS", "sports", "What are the top verified sports news headlines today?"),
]:
    res = workflow.invoke(prompt, thread_id=f"nb-{cat}", selected_category=cat)
    show_result(label, res)
        """
    )

    md("### 7.2 General Query, Hybrid Query, and Multi-Turn Session Memory")
    py(
        """
# General conceptual query (routed directly without unnecessary news API calls)
gen_out = workflow.invoke(
    "Explain how Retrieval-Augmented Generation (RAG) reduces AI hallucinations.",
    thread_id="nb-convo",
)
show_result("GENERAL QUERY", gen_out)

# Follow-up in the same thread_id demonstrating MemorySaver continuity
followup_out = workflow.invoke(
    "Summarize that in 3 concise bullet points for an executive audience.",
    thread_id="nb-convo",
)
show_result("MULTI-TURN FOLLOW-UP (SAME SESSION)", followup_out)

# Hybrid query combining conceptual analysis + live finance news + web search
hyb_out = workflow.invoke(
    "How do central bank interest rate decisions affect equity markets, and what is the latest finance news today?",
    thread_id="nb-hybrid",
    selected_category="finance",
)
show_result("HYBRID QUERY (NEWS + WEB SEARCH)", hyb_out)
        """
    )

    md("### 7.3 Error Handling & Fallback Demonstrations (Tier-3 Recovery & Tier-4 Safe Mode)")
    py(
        """
# Tier-3 Fallback: Primary News API + RSS simulated outage -> automatic DuckDuckGo News recovery
tier3_out = workflow.invoke(
    "Latest technology news updates",
    thread_id="nb-tier3",
    selected_category="technology",
    simulate_news_failure=True,
    simulate_search_failure=False,
)
show_result("TIER-3 FALLBACK (PRIMARY OUTAGE -> DDG NEWS RECOVERY)", tier3_out)

# Tier-4 Safe Mode: Both News + Web Search simulated outage -> transparent safe guidance, zero hallucinations
tier4_out = workflow.invoke(
    "Latest sports news updates",
    thread_id="nb-tier4",
    selected_category="sports",
    simulate_news_failure=True,
    simulate_search_failure=True,
)
show_result("TIER-4 SAFE FALLBACK (TOTAL OUTAGE)", tier4_out)
        """
    )

    # 8. Automated Verification Suite
    md("## 8. Automated Verification Suite (Classification, Credibility Guard, Caching, & Fallbacks)")
    py(
        """
from unittest.mock import MagicMock

# 1. Query differentiation checks
assert rule_based_classify("Show me the latest AI and semiconductor news").category == "technology"
assert rule_based_classify("Latest stock market and Federal Reserve news today").category == "finance"
assert rule_based_classify("Give me today's NBA and NFL sports headlines").category == "sports"
assert rule_based_classify("Explain how inflation affects bond yields").intent == "general"
assert rule_based_classify("Explain how tariffs work and give me the latest finance news today").intent == "hybrid"
assert rule_based_classify("?").intent == "clarify"

# 2. Credibility & misinformation guard checks
sample_mix = [
    Article(title="Fed holds interest rates steady", url="https://www.reuters.com/markets/fed-rates", source="Reuters", category="finance"),
    Article(title="Fed holds interest rates steady today", url="https://www.forbes.com/markets/fed-rates-dup", source="Forbes", category="finance"),
    Article(title="YOU WON'T BELIEVE THIS SHOCKING SECRET!!!", url="https://www.infowars.com/fake", source="InfoWars", category="finance"),
    Article(title="Satirical CEO Buys Moon", url="https://www.theonion.com/moon", source="The Onion", category="finance"),
]
verified, dropped = verify_and_filter_articles(sample_mix, min_credibility=0.50, max_items=6)
assert dropped == 2 and len(verified) == 1 and verified[0].source == "Reuters"

# 3. TTL cache checks
c = TTLCache(default_ttl=60, max_size=8)
assert c.get("x") is None
c.set("x", [1, 2, 3])
assert c.get("x") == [1, 2, 3]
assert c.stats()["hits"] == 1 and c.stats()["misses"] == 1

# 4. Keyless degradation & fallback checks
keyless_wf = NewsGenieWorkflow(settings=Settings(OPENAI_API_KEY=None, NEWSAPI_KEY=None, GNEWS_API_KEY=None, TAVILY_API_KEY=None))
outage = keyless_wf.invoke("Latest sports headlines", thread_id="verify-outage", simulate_news_failure=True, simulate_search_failure=True)
assert outage.fallback_used is True and outage.llm_mode == "safe_fallback"
assert outage.node_path == ["classify_query", "fetch_news", "handle_fallback", "generate_response"]

print("ALL VERIFICATION ASSERTIONS PASSED (Classification, Credibility Guard, Dedup, Cache, Keyless & Outage Fallbacks).")
        """
    )

    # 9. Streamlit App Source
    md(
        """
## 9. Streamlit Web Application (`app.py`)

Run the cell below (uncomment `%%writefile app.py`) to write the Streamlit frontend file and launch it locally with:
```bash
streamlit run app.py
```
        """
    )
    app_src = _read_src("app.py")
    py(f"# Uncomment the magic line below to export app.py locally:\n# %%writefile app.py\n\nSTREAMLIT_APP_SOURCE = r'''\n{app_src}\n'''\nprint(f'Streamlit app.py loaded: {{len(STREAMLIT_APP_SOURCE.splitlines())}} lines')")

    nb.cells = cells
    return nb


def main() -> None:
    nb = build_notebook()
    client = NotebookClient(nb, timeout=120, kernel_name="python3")
    client.execute()
    out_path = Path("docs/NewsGenie_Source_Code.ipynb")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Executed and saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
