"""Generate LMS submission artifacts for InsightForge:
- docs/rag_architecture_diagram.png
- docs/InsightForge_Writeup.pdf
- docs/InsightForge_Screenshots.pdf
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image as PILImage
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"


def _draw_box(ax, x, y, w, h, title, subtitle="", fc="#eff6ff", ec="#1d4ed8", tc="#0f172a"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=9, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=7.5, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9, fontweight="bold", color=tc)


def _arrow(ax, x1, y1, x2, y2, label=""):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.4),
    )
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.03, label, ha="center", va="bottom", fontsize=7, color="#334155")


def build_architecture_diagram(output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=180)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    ax.text(
        5.25,
        4.55,
        "InsightForge – RAG, Custom Retriever, Memory & LLMOps Architecture",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="#0f172a",
    )

    # Top row: Data -> Analytics -> Knowledge Base
    _draw_box(ax, 0.3, 3.1, 2.1, 1.0, "1. Sales Dataset", "Synthetic CSV (2,500 rows)\nor User CSV Upload", fc="#f0fdf4", ec="#15803d")
    _draw_box(ax, 2.9, 3.1, 2.3, 1.0, "2. Pandas Processor", "Time, Product, Region,\nDemographics & Stats", fc="#f0fdf4", ec="#15803d")
    _draw_box(ax, 5.7, 3.1, 2.3, 1.0, "3. Knowledge Base", "11 Structured Documents\nFAISS (OpenAI) / TF-IDF", fc="#eff6ff", ec="#1d4ed8")
    _draw_box(ax, 8.4, 3.1, 1.8, 1.0, "Plotly BI Charts", "7 Interactive Charts\n& 5 KPI Cards", fc="#fefce8", ec="#a16207")

    _arrow(ax, 2.4, 3.6, 2.9, 3.6)
    _arrow(ax, 5.2, 3.6, 5.7, 3.6)
    _arrow(ax, 5.2, 3.3, 8.4, 3.3, "")

    # Middle row: User -> Contextualizer -> Custom Retriever -> LLM Synthesis
    _draw_box(ax, 0.3, 1.4, 2.0, 1.0, "Streamlit UI", "Chat, Brief, KPIs,\nEval & Explorer", fc="#faf5ff", ec="#7e22ce")
    _draw_box(ax, 2.8, 1.4, 2.2, 1.0, "4. Prompt Chain (1)", "Contextualize Follow-Up\n+ LRU Session Memory", fc="#eff6ff", ec="#1d4ed8")
    _draw_box(ax, 5.5, 1.4, 2.4, 1.0, "5. Custom Retriever", "Dynamic Pandas Slice\n+ FAISS Semantic Search", fc="#eff6ff", ec="#1d4ed8")
    _draw_box(ax, 8.3, 1.4, 1.9, 1.0, "6. RAG Synthesis", "OpenAI gpt-4o-mini\nGrounded BI Answer", fc="#eff6ff", ec="#1d4ed8")

    _arrow(ax, 2.3, 1.9, 2.8, 1.9)
    _arrow(ax, 5.0, 1.9, 5.5, 1.9)
    _arrow(ax, 7.9, 1.9, 8.3, 1.9)
    _arrow(ax, 6.8, 3.1, 6.8, 2.4)

    # Bottom row: LLMOps Evaluation
    _draw_box(ax, 2.8, 0.15, 5.1, 0.85, "7. LLMOps Model Evaluation (LangChain QAEvalChain)", "6 Dynamic Ground-Truth Benchmark QA Pairs -> 100.0% (6/6) Verified Accuracy", fc="#fff7ed", ec="#c2410c")
    _arrow(ax, 9.25, 1.4, 7.9, 0.65)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_writeup_pdf(diagram_path: Path, output_path: Path) -> None:
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="InsightForge – AI-Powered Business Intelligence Assistant Writeup",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        fontSize=19,
        leading=23,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "SubtitleCustom",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    h2 = ParagraphStyle(
        "H2Custom",
        parent=styles["Heading2"],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#1d4ed8"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontSize=9.8,
        leading=13.5,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=6,
    )
    bullet = ParagraphStyle(
        "BulletCustom",
        parent=body,
        leftIndent=14,
        bulletIndent=6,
        spaceAfter=4,
    )

    story = [
        Paragraph("InsightForge – Enabling AI-Powered Business Intelligence for Organizations", title_style),
        Paragraph(
            "Course-End Capstone Project 1 | Technical Writeup & LLMOps Evaluation Report<br/>"
            "Repository: github.com/VivekChemicala/GenAI-Usecases (folder: insightforge/)",
            subtitle_style,
        ),
        Paragraph("1. Problem Scenario & Project Objective", h2),
        Paragraph(
            "Organizations—particularly small and medium-sized enterprises—collect substantial transactional "
            "and customer data yet struggle to convert it into timely, actionable decisions without costly BI teams. "
            "InsightForge addresses this gap by combining Pandas statistical analytics, LangChain Retrieval-Augmented "
            "Generation (RAG), OpenAI LLMs, multi-turn conversation memory, automated QAEvalChain evaluation, and "
            "an interactive Streamlit + Plotly web interface.",
            body,
        ),
        Paragraph("2. System Architecture", h2),
        Image(str(diagram_path), width=7.0 * inch, height=3.2 * inch),
        Spacer(1, 8),
        Paragraph("3. Part 1 – AI-Powered Business Intelligence Assistant", h2),
        Paragraph(
            "• <b>Data Preparation & Advanced Statistical Summary (data_processor.py):</b> Loads and validates "
            "sales CSV files (Date, Product, Region, Sales, Customer_Age, Customer_Gender, Customer_Satisfaction), "
            "normalizing mixed naive/UTC timestamps, dropping blank labels, and rejecting empty uploads. "
            "Computes comprehensive statistical metrics (total, mean, median, std dev, min, max, Q1, Q3, IQR), "
            "yearly/quarterly/monthly trends with YoY growth and 3-month moving averages, product and regional "
            "breakdowns, Region × Product matrices, and customer segmentation by age bracket, gender, and satisfaction tier. "
            "The bundled 2,500-row dataset (2022–2024, $1,405,048.40 total revenue) is clearly labeled synthetic.",
            bullet,
        ),
        Paragraph(
            "• <b>Knowledge Base & Vector Store (knowledge_base.py):</b> Converts pre-computed analytical summaries "
            "into 11 structured LangChain Documents indexed in FAISS using OpenAIEmbeddings (text-embedding-3-small), "
            "with an automatic local TF-IDF cosine-similarity fallback when no API key is configured.",
            bullet,
        ),
        Paragraph(
            "• <b>Custom LangChain Retriever (retriever.py):</b> BusinessIntelligenceRetriever (subclass of BaseRetriever) "
            "inspects queries for specific products (longest-first, case-insensitive, non-overlapping matching), regions, "
            "genders, and transaction years (masked against entity names like 'Model 2025'), computes exact on-the-fly "
            "Pandas slice statistics, and pairs them with top-k semantic FAISS documents.",
            bullet,
        ),
        Paragraph(
            "• <b>Chain Prompts, RAG & Conversation Memory (prompts.py, rag_chain.py):</b> A two-stage LCEL chain "
            "first rewrites follow-up questions into standalone BI queries using per-session InMemoryChatMessageHistory "
            "(isolated per browser UUID and LRU-capped at 128 sessions), then synthesizes grounded answers citing exact "
            "numbers and prioritizing filtered Pandas slices over all-years summary tables.",
            bullet,
        ),
        Paragraph("4. Part 2 – LLMOps: Evaluation, Visualizations & Streamlit UI", h2),
        Paragraph(
            "• <b>Model Evaluation with QAEvalChain (evaluator.py):</b> Dynamically builds a 6-question ground-truth "
            "benchmark directly from the active dataset (total revenue/transactions, top product & share, highest/lowest "
            "region, median & standard deviation, top age segment, and multi-year growth) and grades RAG predictions "
            "using LangChain's QAEvalChain.from_llm(ChatOpenAI(temperature=0.0)).",
            bullet,
        ),
        Paragraph(
            "• <b>Interactive Visualizations (visualizations.py):</b> Seven Plotly charts covering all four required "
            "categories: (1) Monthly Sales & 3-Month Moving Avg + Annual YoY Growth, (2) Product Revenue vs. Customer "
            "Satisfaction dual-axis chart, (3) Regional Revenue Bar Chart + Region × Product Heatmap, and (4) Customer "
            "Age Group Segmentation & Gender Revenue Share.",
            bullet,
        ),
        Paragraph(
            "• <b>Streamlit Web Interface (app.py):</b> Four-tab interactive dashboard featuring the AI BI Assistant "
            "(chat with memory, standalone query & retrieved context inspector, one-click Executive Brief), Visualizations "
            "& KPIs, LLMOps QAEvalChain runner, Data Explorer, and custom CSV upload in the sidebar.",
            bullet,
        ),
        Paragraph("5. Verification & Benchmark Results", h2),
    ]

    cell_style = ParagraphStyle(
        "CellCustom",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#1e293b"),
    )
    header_style = ParagraphStyle(
        "HeaderCustom",
        parent=cell_style,
        fontName="Helvetica-Bold",
        textColor=colors.white,
    )
    raw_rows = [
        ["Verification Check", "Scope", "Result"],
        ["Automated Test Suite (pytest)", "11 unit/regression tests + 1 live OpenAI RAG/Memory/QAEvalChain test", "12 / 12 PASSED"],
        ["Live QAEvalChain Benchmark", "6 dynamic ground-truth BI questions graded by gpt-4o-mini", "100.0% (6 / 6)"],
        ["Multi-Turn Memory & Grounding", "Turn 1 top product -> Turn 2 Widget A North 2024 follow-up", "$78,986.56 / 92 txns (exact)"],
        ["Visualizations & Dashboard", "5 KPIs + 7 Plotly charts + Data Explorer tables", "Verified live in Streamlit"],
        ["Capstone Jupyter Notebook", "docs/InsightForge_Source_Code.ipynb executed end-to-end via nbclient", "Clean execution, outputs saved"],
    ]
    table_data = [
        [Paragraph(c, header_style if r_idx == 0 else cell_style) for c in row]
        for r_idx, row in enumerate(raw_rows)
    ]
    summary_table = Table(
        table_data,
        colWidths=[1.9 * inch, 3.5 * inch, 1.7 * inch],
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d4ed8")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 10))
    story.append(Paragraph("6. Key Synthetic Dataset Insights", h2))
    story.append(
        Paragraph(
            "Across the 2,500 synthetic transactions (2022–2024), total revenue reached $1,405,048.40 "
            "(mean $562.02, median $541.46, std dev $178.94, avg satisfaction 3.82/5.00). "
            "Widget A leads product revenue at $548,992.05 (39.1% share, 4.20/5 satisfaction), while the North region "
            "leads geographically at $505,453.00 (36.0% share). Customers aged 30–39 form the largest demographic segment "
            "($458,017.61, 32.6% share). These metrics provide concrete, verifiable ground truth for both RAG retrieval "
            "and QAEvalChain benchmarking.",
            body,
        )
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story)


def build_screenshots_pdf(output_path: Path) -> None:
    screenshots = [
        (
            "1. AI BI Assistant – Multi-Turn RAG Chat, Query Rewrite & Source Attribution",
            "Demonstrates Turn 1 identifying Widget A ($548,992.05) and Turn 2 resolving 'it' to Widget A in the North region in 2024 ($78,986.56 across 92 transactions) with retrieved context expanded.",
            Path("/tmp/insightforge-pr3-followup.png"),
        ),
        (
            "2. AI BI Assistant – One-Click Executive Brief Generation",
            "Structured executive brief generated across the full knowledge base covering revenue highlights, product/regional leaders, demographic insights, and strategic recommendations.",
            Path("/tmp/insightforge-pr3-brief.png"),
        ),
        (
            "3. Visualizations & KPIs – Executive KPI Cards & Sales Trends Over Time",
            "Displays all five KPI summary cards (Total Revenue, Transactions, Mean/Median Sale, Sales Std Dev, Avg Satisfaction) alongside Monthly Sales & 3-Month Moving Average and Annual YoY Growth.",
            Path("/tmp/insightforge-pr3-dashboard.png"),
        ),
        (
            "4. Visualizations & KPIs – Product, Regional & Customer Demographic Charts",
            "Interactive Plotly charts comparing product revenue vs. satisfaction, regional performance, Region × Product heatmap, and customer age/gender segmentation.",
            Path("/tmp/insightforge-pr3-charts.png"),
        ),
        (
            "5. LLMOps Model Evaluation – Live LangChain QAEvalChain Benchmark (100% / 6 of 6)",
            "Runs the 6-question ground-truth benchmark with QAEvalChain (gpt-4o-mini) and displays accuracy, pass count, ground truth, predictions, and grading verdicts.",
            Path("/tmp/insightforge-pr3-evaluation.png"),
        ),
        (
            "6. Data Explorer – Dataset Preview & Descriptive Statistics",
            "Provides direct inspection of the loaded dataset rows and Pandas descriptive statistics (count, mean, std, quartiles, min/max) for Sales, Customer_Age, and Customer_Satisfaction.",
            Path("/tmp/insightforge-pr3-explorer.png"),
        ),
    ]

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title="InsightForge – Live Streamlit UI Screenshots",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SS_Title",
        parent=styles["Title"],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=8,
    )
    h2 = ParagraphStyle(
        "SS_H2",
        parent=styles["Heading2"],
        fontSize=12.5,
        leading=15,
        textColor=colors.HexColor("#1d4ed8"),
        spaceBefore=6,
        spaceAfter=4,
    )
    caption = ParagraphStyle(
        "SS_Cap",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#334155"),
        spaceAfter=10,
    )

    story = [
        Paragraph("InsightForge – Live Streamlit UI Screenshots", title_style),
        Paragraph(
            "Captured from the running InsightForge Streamlit application (gpt-4o-mini + FAISS + QAEvalChain).",
            caption,
        ),
    ]

    max_w = 7.2 * inch
    max_h = 4.9 * inch

    for idx, (heading, desc, img_path) in enumerate(screenshots):
        if not img_path.exists():
            continue
        if idx > 0:
            story.append(PageBreak())
        story.append(Paragraph(heading, h2))
        story.append(Paragraph(desc, caption))

        with PILImage.open(img_path) as im:
            w, h = im.size
        scale = min(max_w / w, max_h / h)
        story.append(Image(str(img_path), width=w * scale, height=h * scale))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story)


if __name__ == "__main__":
    diagram = DOCS_DIR / "rag_architecture_diagram.png"
    writeup = DOCS_DIR / "InsightForge_Writeup.pdf"
    screenshots_pdf = DOCS_DIR / "InsightForge_Screenshots.pdf"

    build_architecture_diagram(diagram)
    build_writeup_pdf(diagram, writeup)
    build_screenshots_pdf(screenshots_pdf)

    for p in (diagram, writeup, screenshots_pdf, DOCS_DIR / "InsightForge_Source_Code.ipynb"):
        if p.exists():
            print(f"{p.name}: {p.stat().st_size / 1024:.1f} KB")
