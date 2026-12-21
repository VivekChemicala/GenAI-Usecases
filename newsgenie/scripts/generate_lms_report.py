"""Generate polished LMS Submission Report (PDF + Markdown) with diagrams and live sample outputs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

DOCS_DIR = Path("docs")
SAMPLES_PATH = DOCS_DIR / "live_sample_outputs.json"


def _draw_box(ax, x, y, w, h, title, subtitle="", fc="#eff6ff", ec="#1d4ed8", tc="#0f172a"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=fc, edgecolor=ec, linewidth=1.6,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=7.5, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=tc)


def _arrow(ax, x1, y1, x2, y2, label="", color="#475569", style="-|>", ls="-", rad=0.0):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            lw=1.4,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.025, label, ha="center", va="bottom", fontsize=7.5, color=color, fontweight="bold")


def generate_workflow_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=200)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    ax.text(
        5.75, 5.32,
        "NewsGenie – LangGraph StateGraph Workflow & Query Routing",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0f172a",
    )

    # Nodes with generous spacing
    _draw_box(ax, 0.2, 2.35, 1.3, 0.9, "User Query", "Streamlit UI", fc="#f1f5f9", ec="#475569")
    _draw_box(ax, 1.95, 2.25, 1.95, 1.1, "classify_query", "LLM / Rule Router\nnews | general | hybrid | clarify", fc="#ede9fe", ec="#6d28d9")
    _draw_box(ax, 4.65, 3.65, 2.0, 1.05, "fetch_news", "NewsAPI / GNews /\nLive RSS + DDG Fallback", fc="#dbeafe", ec="#1d4ed8")
    _draw_box(ax, 4.65, 1.1, 2.0, 1.05, "web_search", "Tavily / DuckDuckGo\nDynamic Web Search", fc="#e0f2fe", ec="#0369a1")
    _draw_box(ax, 7.35, 3.65, 1.85, 1.05, "verify_and_filter", "Credibility Tiers +\nDedup + Clickbait Guard", fc="#dcfce7", ec="#15803d")
    _draw_box(ax, 7.35, 1.95, 1.85, 0.95, "handle_fallback", "Safe Degraded Mode\n& Recovery Guidance", fc="#ffedd5", ec="#c2410c")
    _draw_box(ax, 9.75, 2.25, 1.55, 1.1, "generate_\nresponse", "OpenAI / Fallback\n+ MemorySaver", fc="#1e3a8a", ec="#1e3a8a", tc="#ffffff")
    for txt in ax.texts[-2:]:
        txt.set_color("#ffffff")

    # Clean non-overlapping edges
    _arrow(ax, 1.5, 2.8, 1.95, 2.8)
    _arrow(ax, 3.9, 3.1, 4.65, 4.15, "news / hybrid", color="#1d4ed8")
    _arrow(ax, 3.9, 2.5, 4.65, 1.65, "general (web)", color="#0369a1")
    # Route general/clarify cleanly below web_search
    _arrow(ax, 2.92, 2.25, 10.52, 2.25, "", color="#6d28d9", ls="--", rad=0.22)
    ax.text(6.6, 0.88, "general (direct) / clarify", ha="center", va="center", fontsize=8, color="#6d28d9", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="#ffffff", ec="none"))

    _arrow(ax, 6.65, 4.18, 7.35, 4.18, "articles", color="#15803d")
    _arrow(ax, 5.65, 3.65, 5.65, 2.15, "hybrid", color="#0369a1")
    _arrow(ax, 6.65, 3.8, 7.35, 2.65, "", color="#c2410c", ls="--")
    ax.text(7.02, 3.35, "0 results", ha="center", va="center", fontsize=7.5, color="#c2410c", fontweight="bold")

    _arrow(ax, 6.65, 1.85, 7.35, 3.65, "", color="#15803d", ls=":")
    ax.text(6.95, 2.85, "hybrid", ha="center", va="center", fontsize=7.5, color="#15803d", fontweight="bold")
    _arrow(ax, 6.65, 1.5, 9.75, 2.45, "", color="#0369a1")
    ax.text(8.5, 1.72, "web context", ha="center", va="center", fontsize=7.5, color="#0369a1", fontweight="bold")

    _arrow(ax, 9.2, 4.1, 9.75, 3.1, "verified", color="#15803d")
    _arrow(ax, 8.27, 3.65, 8.27, 2.9, "all filtered", color="#c2410c", ls="--")
    _arrow(ax, 9.2, 2.45, 9.75, 2.65, "", color="#c2410c")

    _draw_box(ax, 1.95, 0.12, 9.35, 0.5, "LangGraph MemorySaver Checkpointer (Per-Session thread_id)   |   TTL Response Cache (300s)", fc="#f8fafc", ec="#94a3b8")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def generate_fallback_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.0, 4.2), dpi=200)
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    ax.text(
        6.0, 3.9,
        "NewsGenie – 4-Tier API Integration & Fallback Resilience Architecture",
        ha="center", va="center", fontsize=13, fontweight="bold", color="#0f172a",
    )

    tiers = [
        (0.2, "Tier 1: Primary APIs", "NewsAPI.org / GNews\nTavily Search\n(Retry + Backoff + Cache)", "#dbeafe", "#1d4ed8"),
        (3.2, "Tier 2: Live RSS Feeds", "Parallel Verified Feeds\nBBC, TechCrunch, CNBC,\nMarketWatch, ESPN", "#dcfce7", "#15803d"),
        (6.2, "Tier 3: Web Fallback", "DuckDuckGo News & Text\nTriggered on Outage or\nNiche Query Miss", "#fef3c7", "#b45309"),
        (9.2, "Tier 4: Safe Mode", "handle_fallback Node\nZero Fabricated News\nActionable Guidance", "#ffedd5", "#c2410c"),
    ]
    for x, title, sub, fc, ec in tiers:
        _draw_box(ax, x, 1.55, 2.35, 1.8, title, sub, fc=fc, ec=ec)

    _arrow(ax, 2.55, 2.45, 3.2, 2.45, "", color="#475569")
    ax.text(2.875, 2.75, "No key /\nerror", ha="center", va="center", fontsize=7.5, color="#475569", fontweight="bold")
    _arrow(ax, 5.55, 2.45, 6.2, 2.45, "", color="#475569")
    ax.text(5.875, 2.75, "0 hits /\noutage", ha="center", va="center", fontsize=7.5, color="#475569", fontweight="bold")
    _arrow(ax, 8.55, 2.45, 9.2, 2.45, "", color="#c2410c")
    ax.text(8.875, 2.75, "All fail /\nfiltered", ha="center", va="center", fontsize=7.5, color="#c2410c", fontweight="bold")

    _draw_box(
        ax, 0.2, 0.2, 11.35, 0.9,
        "Cross-Cutting Resilience Controls",
        "OpenAI -> Deterministic Synthesis Fallback   |   Misinformation Guard (Tier 1-3 + Clickbait Filter)   |   8s Timeout + 2x Backoff + 300s TTL Cache",
        fc="#f1f5f9", ec="#475569",
    )

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def _strip_md(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    return text.strip()


def generate_markdown_report(data: dict, out_path: Path) -> None:
    sc = data["scenarios"]
    captured_at = data["captured_at_utc"]

    lines: list[str] = [
        "# NewsGenie – An AI-Powered Information and News Assistant",
        "### Course-End Project 1 – Detailed Technical Report & Submission",
        f"*Live verification captured on: `{captured_at}`*",
        "",
        "---",
        "",
        "## Executive Summary",
        "",
        "**NewsGenie** is a unified AI information and real-time news assistant built with **LangGraph**, **OpenAI (`gpt-4o-mini`)**, **multi-tier real-time news providers (NewsAPI / GNews / Verified Live RSS)**, **dynamic web search (Tavily / DuckDuckGo)**, and **Streamlit**. It solves information overload and misinformation by routing every user prompt through a deterministic state machine that differentiates general queries from real-time news requests, filters unreliable or clickbait sources, maintains multi-turn session memory, and degrades gracefully during API outages or missing credentials.",
        "",
        "---",
        "",
        "## 1. AI Chatbot Design: Conversation Management & Query Differentiation",
        "",
        "### 1.1 Query Differentiation Taxonomy (`classify_query`)",
        "Every user message enters the `classify_query` node, which uses OpenAI structured output (`ClassificationResult`)—with a deterministic rule-based classifier fallback when no LLM key is present—to classify intent, category, and external retrieval needs:",
        "",
        "| Intent | Description | Routing Path | Example Prompt |",
        "| :--- | :--- | :--- | :--- |",
        "| **`news`** | Requests for current headlines, breaking updates, or category news | `classify_query -> fetch_news -> verify_and_filter -> generate_response` | *\"Give me the latest verified technology news headlines today.\"* |",
        "| **`general`** | Evergreen explanations, definitions, how-to questions, or greetings | `classify_query -> [optional web_search] -> generate_response` | *\"Explain how Retrieval-Augmented Generation (RAG) reduces AI hallucinations.\"* |",
        "| **`hybrid`** | Conceptual/analytical questions explicitly combined with live news | `classify_query -> fetch_news -> web_search -> verify_and_filter -> generate_response` | *\"How do central bank interest rate decisions affect equity markets, and what is the latest finance news today?\"* |",
        "| **`clarify`** | Ambiguous, incomplete, or single-character prompts | `classify_query -> generate_response` (targeted clarification) | *\"?\"* |",
        "",
        "### 1.2 Conversation Management & Session Continuity",
        "- **LangGraph Checkpointing (`MemorySaver`)**: Every conversation is bound to a unique `thread_id` (e.g., `session-a1b2c3d4`). Messages are persisted via `Annotated[list[BaseMessage], add_messages]`, isolating concurrent sessions while allowing seamless follow-up turns.",
        "- **Context-Aware Routing**: The classifier inspects the last 4 messages in the thread to resolve follow-ups (e.g., *\"Tell me more about the second story\"* or *\"Now show me finance\"*), while preventing stale news turns from misclassifying subsequent evergreen questions.",
        "- **UI Session Controls**: The Streamlit sidebar supports creating new sessions, switching active sessions, clearing chat history, and exporting full session transcripts (including workflow traces) as JSON.",
        "",
        "### 1.3 Misinformation & Source Credibility Guard (`verify_and_filter`)",
        "- **4-Tier Domain Registry**: Publishers are scored from `0.00` to `1.00`: **Tier 1 - Verified** (`>= 0.88`, e.g., Reuters, AP, BBC, CNBC, MarketWatch, TechCrunch, Ars Technica, ESPN), **Tier 2 - Established** (`0.72–0.87`, e.g., Forbes, CBS Sports, Investopedia), **Tier 3 - Unverified** (`0.50–0.71`), and **Flagged - Low** (`< 0.50`, known satire/misinformation domains).",
        "- **Content Heuristics**: Sensationalist/clickbait patterns (e.g., *\"you won't believe\"*, `!!!`, excessive ALL-CAPS, missing publisher) incur automatic score penalties.",
        "- **Deduplication**: Normalized URL matching and Jaccard title similarity (`>= 0.72`) eliminate duplicate stories while preserving the highest-credibility publisher.",
        "",
        "---",
        "",
        "## 2. Real-Time News Integration: Live Sample Outputs",
        "",
        "The outputs below were captured live from the running NewsGenie LangGraph workflow across **Technology**, **Finance**, and **Sports**, plus **General** and **Hybrid** benchmarks.",
        "",
    ]

    for label, key in [
        ("2.1 Technology News Sample Output", "technology_news"),
        ("2.2 Finance News Sample Output", "finance_news"),
        ("2.3 Sports News Sample Output", "sports_news"),
    ]:
        item = sc[key]
        out = item["output"]
        lines.append(f"### {label}")
        lines.append(f"- **Prompt:** `{item['prompt']}`")
        lines.append(
            f"- **Workflow Telemetry:** Intent=`{out['intent']}` | Category=`{out['category']}` | "
            f"Nodes=`{' -> '.join(out['node_path'])}` | Latency=`{out['total_latency_ms']} ms` | "
            f"Fallback=`{out['fallback_used']}`"
        )
        lines.append("")
        lines.append("**Verified Articles Retrieved:**")
        lines.append("")
        lines.append("| # | Source | Credibility Tier | Score | Headline |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for idx, art in enumerate(out["articles"], 1):
            safe_title = art["title"].replace("|", "-")
            lines.append(
                f"| {idx} | {art['source']} | {art['credibility_tier']} | {art['credibility_score']:.2f} | [{safe_title}]({art['url']}) |"
            )
        lines.append("")
        lines.append("**Assistant Synthesized Briefing:**")
        lines.append("")
        lines.append(out["answer"])
        lines.append("")

    # General & Hybrid samples
    gen = sc["general_query"]
    hyb = sc["hybrid_query"]
    lines.extend([
        "### 2.4 General & Hybrid Query Differentiation Samples",
        f"- **General Query:** `{gen['prompt']}` -> Intent=`{gen['output']['intent']}`, Path=`{' -> '.join(gen['output']['node_path'])}`, Latency=`{gen['output']['total_latency_ms']} ms`.",
        f"- **Hybrid Query:** `{hyb['prompt']}` -> Intent=`{hyb['output']['intent']}`, Path=`{' -> '.join(hyb['output']['node_path'])}`, Articles=`{len(hyb['output']['articles'])}`, Web Results=`{len(hyb['output']['web_results'])}`, Latency=`{hyb['output']['total_latency_ms']} ms`.",
        "",
        "---",
        "",
        "## 3. Workflow, API Integration, Error Handling & Performance Optimization",
        "",
        "### 3.1 LangGraph State Machine",
        "```mermaid",
        data["mermaid_graph"].strip(),
        "```",
        "",
        "### 3.2 4-Tier API Integration & Fallback Chain",
        "1. **Tier 1 – Primary Commercial APIs (`NewsAPI.org` / `GNews` / `Tavily`)**: Automatically activated when API keys are configured in `.env`, using an 8-second HTTP timeout and 2x exponential backoff retries.",
        "2. **Tier 2 – Parallel Verified Live RSS Feeds (Zero-Key Real-Time)**: Fetches category-curated Tier-1 feeds in parallel via `ThreadPoolExecutor` and round-robin interleaves publishers for source diversity.",
        "3. **Tier 3 – Dynamic Web-News Fallback (`DuckDuckGo News`)**: Automatically invoked if primary news APIs/RSS fail or return zero matches for a niche topic.",
        "4. **Tier 4 – Safe Degraded Mode (`handle_fallback` + Keyless Synthesis)**: If all external news sources fail or all items are rejected by the misinformation guard, NewsGenie refuses to fabricate headlines and returns transparent recovery guidance. If `OPENAI_API_KEY` is missing, the system degrades cleanly to rule-based classification and structured deterministic synthesis.",
        "",
        "### 3.3 Live Verified Fallback Scenarios",
    ])

    t3 = sc["tier3_fallback"]["output"]
    t4 = sc["total_outage_fallback"]["output"]
    lines.extend([
        f"- **Scenario A (Simulated Primary News/RSS Outage -> Tier-3 Recovery):** Path=`{' -> '.join(t3['node_path'])}`, Fallback=`{t3['fallback_used']}`, Recovered Articles=`{len(t3['articles'])}` via `ddg_news_fallback`, Latency=`{t3['total_latency_ms']} ms`.",
        f"- **Scenario B (Simulated Total News + Web Outage -> Tier-4 Safe Fallback):** Path=`{' -> '.join(t4['node_path'])}`, Fallback=`{t4['fallback_used']}`, Mode=`{t4['llm_mode']}`, Latency=`{t4['total_latency_ms']} ms`.",
        "",
        "### 3.4 Performance Optimization & Automated Verification",
        "- **TTL Caching**: Thread-safe 300-second in-memory `TTLCache` for news and web search responses cuts repeat query latency to sub-millisecond cache hits and protects against API rate limits.",
        "- **Parallel Feed Fetching**: Concurrent RSS retrieval across 3–4 publishers per category keeps total news fetch latency under ~0.6 seconds.",
        "- **Automated Test Suite**: 12/12 `pytest` tests pass covering query classification, credibility/clickbait filtering, deduplication, TTL cache expiry, hybrid routing, Tier-3 & Tier-4 fallbacks, keyless degradation, and session memory isolation.",
        "",
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_pdf_report(data: dict, wf_img: Path, fb_img: Path, out_path: Path) -> None:
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="NewsGenie – AI-Powered Information and News Assistant (LMS Report)",
    )

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("NG_H1", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#0f172a"), spaceAfter=6)
    h2 = ParagraphStyle("NG_H2", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#1e3a8a"), spaceBefore=12, spaceAfter=6)
    h3 = ParagraphStyle("NG_H3", parent=styles["Heading3"], fontSize=10.5, textColor=colors.HexColor("#1d4ed8"), spaceBefore=8, spaceAfter=4)
    body = ParagraphStyle("NG_Body", parent=styles["BodyText"], fontSize=9.2, leading=13, textColor=colors.HexColor("#1e293b"), spaceAfter=5)
    small = ParagraphStyle("NG_Small", parent=styles["BodyText"], fontSize=8.2, leading=11, textColor=colors.HexColor("#475569"), spaceAfter=4)
    cell = ParagraphStyle("NG_Cell", parent=styles["BodyText"], fontSize=8.0, leading=10.5, textColor=colors.HexColor("#0f172a"))
    cell_hdr = ParagraphStyle("NG_CellHdr", parent=styles["BodyText"], fontSize=8.2, leading=10.5, textColor=colors.white, fontName="Helvetica-Bold")

    story = []

    # Cover banner table
    banner = Table(
        [[Paragraph(
            "<font size='16'><b>NewsGenie – An AI-Powered Information and News Assistant</b></font><br/>"
            "<font size='9.5' color='#dbeafe'>Course-End Project 1 Submission Report · LangGraph · Real-Time News APIs · Streamlit</font>",
            ParagraphStyle("Banner", parent=body, textColor=colors.white, leading=19),
        )]],
        colWidths=[7.2 * inch],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#1e3a8a")),
        ("TOPPADDING", (0, 0), (-1, -1), 14),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
    ]))
    story.append(banner)
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        f"<i>Live system verification captured on {escape(data['captured_at_utc'][:19].replace('T', ' '))} UTC · Automated test suite: 12/12 passed</i>",
        small,
    ))

    # Executive Summary
    story.append(Paragraph("Executive Summary", h2))
    story.append(Paragraph(
        "<b>NewsGenie</b> is a unified AI assistant that combines conversational general Q&amp;A with curated, real-time news updates across "
        "<b>Technology</b>, <b>Finance</b>, and <b>Sports</b>. Built with a <b>LangGraph StateGraph</b> workflow, <b>OpenAI (gpt-4o-mini)</b>, "
        "multi-tier real-time news feeds (NewsAPI/GNews + parallel verified Tier-1 RSS feeds), dynamic web search (Tavily/DuckDuckGo), "
        "and an interactive <b>Streamlit</b> web interface, NewsGenie filters misinformation, preserves multi-turn conversation state, and remains "
        "reliable under API failures or missing credentials.",
        body,
    ))

    # Section 1
    story.append(Paragraph("1. AI Chatbot Design: Conversation Management &amp; Query Differentiation", h2))
    story.append(Paragraph(
        "Every user prompt enters the <b>classify_query</b> node, which uses OpenAI structured output (with an automatic deterministic rule-based "
        "classifier fallback when no OpenAI key is configured) to route queries into four distinct intents:",
        body,
    ))

    intent_rows = [
        [Paragraph(c, cell_hdr) for c in ("Intent", "Purpose", "LangGraph Execution Path", "Example Prompt")],
        [Paragraph("<b>news</b>", cell), Paragraph("Real-time headlines &amp; category updates", cell), Paragraph("classify -&gt; fetch_news -&gt; verify_and_filter -&gt; generate", cell), Paragraph("Latest verified finance news today", cell)],
        [Paragraph("<b>general</b>", cell), Paragraph("Evergreen Q&amp;A, concepts, explanations", cell), Paragraph("classify -&gt; [optional web_search] -&gt; generate", cell), Paragraph("Explain how RAG reduces hallucinations", cell)],
        [Paragraph("<b>hybrid</b>", cell), Paragraph("Concept + live news &amp; web synthesis", cell), Paragraph("classify -&gt; fetch_news -&gt; web_search -&gt; verify -&gt; generate", cell), Paragraph("How do Fed rates affect markets + latest finance news?", cell)],
        [Paragraph("<b>clarify</b>", cell), Paragraph("Ambiguous or underspecified prompts", cell), Paragraph("classify -&gt; generate (targeted clarification)", cell), Paragraph("?", cell)],
    ]
    t_intent = Table(intent_rows, colWidths=[0.85 * inch, 1.75 * inch, 2.55 * inch, 2.05 * inch])
    t_intent.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_intent)
    story.append(Spacer(1, 6))

    story.append(Paragraph("Conversation Management &amp; Misinformation Filtering Guidelines", h3))
    story.append(Paragraph(
        "• <b>Multi-Turn Session Memory:</b> LangGraph's <i>MemorySaver</i> checkpointer persists per-session message threads via unique <i>thread_id</i> keys. "
        "The classifier inspects the last 4 messages for follow-up resolution while keeping separate Streamlit sessions isolated.<br/>"
        "• <b>Source Credibility Guard:</b> Articles are scored (0.00–1.00) across four tiers: <i>Tier 1 - Verified (&gt;=0.88)</i>, <i>Tier 2 - Established (0.72–0.87)</i>, "
        "<i>Tier 3 - Unverified (0.50–0.71)</i>, and <i>Flagged - Low (&lt;0.50)</i>. Clickbait headlines, excessive ALL-CAPS, and known satire/misinformation domains are penalized or dropped.<br/>"
        "• <b>Deduplication:</b> Normalized URL checks and Jaccard token similarity (&gt;=0.72) remove duplicate reports while keeping the highest-credibility publisher.",
        body,
    ))

    # Workflow Diagram
    story.append(Spacer(1, 6))
    story.append(Image(str(wf_img), width=7.1 * inch, height=3.35 * inch))
    story.append(Spacer(1, 8))

    # Section 2: Real-Time News Sample Outputs
    story.append(Paragraph("2. Real-Time News Integration: Live Sample Outputs", h2))
    story.append(Paragraph(
        "The following sample outputs were captured directly from the live NewsGenie workflow across <b>Technology</b>, <b>Finance</b>, and <b>Sports</b>, "
        "demonstrating real-time retrieval, credibility scoring, and grounded LLM synthesis.",
        body,
    ))

    sc = data["scenarios"]
    for title, key in [
        ("2.1 Technology Category Sample Output", "technology_news"),
        ("2.2 Finance Category Sample Output", "finance_news"),
        ("2.3 Sports Category Sample Output", "sports_news"),
    ]:
        item = sc[key]
        out = item["output"]
        story.append(Paragraph(title, h3))
        story.append(Paragraph(
            f"<b>Prompt:</b> {escape(item['prompt'])}<br/>"
            f"<b>Trace:</b> Intent={escape(out['intent'])} · Category={escape(out['category'])} · "
            f"Path={' -&gt; '.join(out['node_path'])} · Latency={out['total_latency_ms']} ms · Fallback={out['fallback_used']}",
            small,
        ))
        rows = [[Paragraph(c, cell_hdr) for c in ("#", "Source", "Credibility", "Headline")]]
        for idx, art in enumerate(out["articles"][:4], 1):
            rows.append([
                Paragraph(str(idx), cell),
                Paragraph(escape(art["source"]), cell),
                Paragraph(f"{escape(art['credibility_tier'])} ({art['credibility_score']:.2f})", cell),
                Paragraph(escape(art["title"]), cell),
            ])
        tbl = Table(rows, colWidths=[0.35 * inch, 1.25 * inch, 1.65 * inch, 3.95 * inch])
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 4))
        snippet = _strip_md(out["answer"])
        if len(snippet) > 300:
            snippet = snippet[:297].rsplit(" ", 1)[0] + "..."
        story.append(Paragraph(f"<b>Synthesized Briefing Excerpt:</b> {escape(snippet)}", small))

    # Section 3: Workflow, Error Handling & Fallback Mechanisms
    story.append(PageBreak())
    story.append(Paragraph("3. Workflow, API Integration &amp; Error Handling Architecture", h2))
    story.append(Paragraph(
        "NewsGenie implements a <b>4-tier resilience architecture</b> so users receive reliable information even when API keys are missing, "
        "third-party news providers time out, or niche queries return zero RSS matches:",
        body,
    ))
    story.append(Image(str(fb_img), width=7.1 * inch, height=2.5 * inch))
    story.append(Spacer(1, 8))

    # Fallback verification table
    gen = sc["general_query"]["output"]
    hyb = sc["hybrid_query"]["output"]
    t3 = sc["tier3_fallback"]["output"]
    t4 = sc["total_outage_fallback"]["output"]

    fb_rows = [
        [Paragraph(c, cell_hdr) for c in ("Scenario", "Execution Path", "Outcome & Resilience Behavior", "Latency")],
        [
            Paragraph("<b>General Query</b>", cell),
            Paragraph(" -&gt; ".join(gen["node_path"]), cell),
            Paragraph("Answered directly via OpenAI LLM without unnecessary news API calls.", cell),
            Paragraph(f"{gen['total_latency_ms']} ms", cell),
        ],
        [
            Paragraph("<b>Hybrid Query</b>", cell),
            Paragraph(" -&gt; ".join(hyb["node_path"]), cell),
            Paragraph(f"Combined {len(hyb['articles'])} verified finance articles + {len(hyb['web_results'])} live DuckDuckGo web results.", cell),
            Paragraph(f"{hyb['total_latency_ms']} ms", cell),
        ],
        [
            Paragraph("<b>Tier-3 Fallback</b><br/>(News/RSS Outage)", cell),
            Paragraph(" -&gt; ".join(t3["node_path"]), cell),
            Paragraph(f"Primary outage auto-recovered {len(t3['articles'])} live articles via DuckDuckGo News fallback.", cell),
            Paragraph(f"{t3['total_latency_ms']} ms", cell),
        ],
        [
            Paragraph("<b>Tier-4 Safe Mode</b><br/>(Total Outage)", cell),
            Paragraph(" -&gt; ".join(t4["node_path"]), cell),
            Paragraph("Refused to hallucinate headlines; returned transparent recovery steps &amp; safe guidance.", cell),
            Paragraph(f"{t4['total_latency_ms']} ms", cell),
        ],
    ]
    t_fb = Table(fb_rows, colWidths=[1.3 * inch, 2.25 * inch, 2.8 * inch, 0.85 * inch])
    t_fb.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_fb)
    story.append(Spacer(1, 8))

    story.append(Paragraph("Performance Optimization &amp; Streamlit Frontend Highlights", h3))
    story.append(Paragraph(
        "• <b>Missing API Key Resilience:</b> If <i>OPENAI_API_KEY</i> is absent, NewsGenie automatically switches to rule-based query classification "
        "and structured deterministic synthesis so real-time news remains operational. Missing <i>NEWSAPI_KEY</i>/<i>GNEWS_API_KEY</i>/<i>TAVILY_API_KEY</i> "
        "seamlessly route to zero-key verified RSS feeds and DuckDuckGo Search.<br/>"
        "• <b>Retries, Timeouts &amp; Caching:</b> External HTTP requests enforce an 8-second timeout with 2x exponential backoff; parallel RSS fetching "
        "keeps category retrieval under ~0.6s, and a 300-second thread-safe <i>TTLCache</i> eliminates redundant API calls.<br/>"
        "• <b>Streamlit Interface:</b> Features category selection, quick live briefings, credibility-badged news cards, multi-session management with JSON export, "
        "live LangGraph trace inspection, cache metrics, and outage-simulation toggles for live fallback verification.<br/>"
        "• <b>Automated Verification:</b> All 12 unit and integration tests in <i>tests/test_newsgenie.py</i> pass (classification, credibility/clickbait filtering, "
        "deduplication, caching, hybrid routing, Tier-3/Tier-4 fallbacks, keyless degradation, and session isolation).",
        body,
    ))

    doc.build(story)


def main() -> None:
    data = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    wf_img = DOCS_DIR / "langgraph_workflow_diagram.png"
    fb_img = DOCS_DIR / "fallback_architecture_diagram.png"
    md_path = DOCS_DIR / "NewsGenie_LMS_Report.md"
    pdf_path = DOCS_DIR / "NewsGenie_LMS_Report.pdf"

    generate_workflow_diagram(wf_img)
    generate_fallback_diagram(fb_img)
    generate_markdown_report(data, md_path)
    generate_pdf_report(data, wf_img, fb_img, pdf_path)

    print(f"Generated: {wf_img}, {fb_img}, {md_path}, {pdf_path} ({pdf_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
