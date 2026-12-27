"""Generate docs/BankingSupport_Writeup.pdf from the saved evaluation results, notebook and screenshots.

Run build_notebook.py and capture_screenshots.py first.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, ListFlowable, Paragraph, SimpleDocTemplate, Spacer, Table

DOCS = Path(__file__).resolve().parent.parent / "docs"
OUTPUT = DOCS / "BankingSupport_Writeup.pdf"
TITLE = "Banking Customer Support AI Agent using Multi-Agent Architecture"
REPO = "https://github.com/VivekChemicala/GenAI-Usecases/tree/main/banking-support-agent"
WIDTH = 7 * inch - 12  # the page frame has 6pt of padding on each side

FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("Arrow", str(FONTS / "DejaVuSans.ttf")))

INK, ACCENT, LINE = colors.HexColor("#1f2937"), colors.HexColor("#0f766e"), colors.HexColor("#cbd5e1")
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=10, leading=14, textColor=INK, spaceAfter=7)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=9, leading=12, spaceAfter=0)
HEAD = ParagraphStyle("head", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
H1 = ParagraphStyle("h1", parent=BODY, fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=ACCENT,
                    spaceBefore=12, spaceAfter=6, keepWithNext=1)
H2 = ParagraphStyle("h2", parent=H1, fontSize=11, leading=14, textColor=INK, spaceBefore=6, spaceAfter=4)
TITLE_STYLE = ParagraphStyle("title", parent=H1, fontSize=20, leading=25, spaceBefore=0, spaceAfter=4)
CAPTION = ParagraphStyle("caption", parent=BODY, fontSize=8.5, leading=11, alignment=TA_CENTER,
                         textColor=colors.HexColor("#64748b"), spaceBefore=4, spaceAfter=10)


def markup(text: str) -> str:
    return text.replace("→", '<font name="Arrow">→</font>')


def p(text: str, style: ParagraphStyle = BODY) -> Paragraph:
    return Paragraph(markup(text), style)


def bullets(*items: str) -> ListFlowable:
    return ListFlowable(
        [p(item, ParagraphStyle("item", parent=BODY, spaceAfter=3)) for item in items],
        bulletType="bullet", start="•", leftIndent=14, bulletFontSize=9, spaceAfter=8,
    )


def table(rows: list[list[str]], widths: list[float]) -> Table:
    cells = [[p(cell, HEAD if index == 0 else CELL) for cell in row] for index, row in enumerate(rows)]
    return Table(cells, colWidths=[w * WIDTH for w in widths], repeatRows=1, spaceAfter=10, style=[
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ])


def picture(source: Path | io.BytesIO, caption: str, width: float = WIDTH) -> KeepTogether:
    image_width, height = ImageReader(source).getSize()
    if isinstance(source, io.BytesIO):
        source.seek(0)
    image = Image(source if isinstance(source, io.BytesIO) else str(source), width, width * height / image_width)
    return KeepTogether([image, p(caption, CAPTION)])


def workflow_diagram() -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(10, 4.1), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.1)
    ax.axis("off")

    def box(x: float, y: float, title: str, detail: str, fill: str, width: float = 1.9) -> None:
        ax.add_patch(FancyBboxPatch((x, y), width, 0.8, boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor=fill, edgecolor="#334155", linewidth=1))
        ax.text(x + width / 2, y + 0.52, title, ha="center", va="center", fontsize=7.2, fontweight="bold")
        ax.text(x + width / 2, y + 0.24, detail, ha="center", va="center", fontsize=7, color="#334155")

    def arrow(start: tuple[float, float], end: tuple[float, float], label: str = "") -> None:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": "#475569", "lw": 1.2})
        if label:
            ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2, label, ha="center", va="center", fontsize=7,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})

    box(0.05, 1.65, "Customer message", "redacted first", "#f1f5f9", 1.6)
    box(2.1, 1.65, "Classifier Agent", "label, sentiment, reason", "#ccfbf1", 1.75)
    box(5.3, 3.1, "Positive Feedback Handler", "thanks the customer", "#dcfce7", 2.2)
    box(5.3, 1.65, "Negative Feedback Handler", "creates a ticket", "#fee2e2", 2.2)
    box(5.3, 0.2, "Query Handler", "reads the ticket status", "#dbeafe", 2.2)
    box(8.35, 0.93, "support_tickets", "SQLite", "#fef3c7", 1.6)
    arrow((1.65, 2.05), (2.1, 2.05))
    arrow((3.85, 2.25), (5.3, 3.5), "positive feedback")
    arrow((3.85, 2.05), (5.3, 2.05), "negative feedback")
    arrow((3.85, 1.85), (5.3, 0.6), "query")
    arrow((7.5, 1.95), (8.35, 1.5), "insert")
    arrow((7.5, 0.7), (8.35, 1.15), "read")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return buffer


def notebook_output(source_start: str) -> str:
    """The printed output of one cell in the executed notebook."""
    notebook = nbformat.read(DOCS / "BankingSupport_Source_Code.ipynb", as_version=4)
    cell = next(c for c in notebook.cells if c.cell_type == "code" and c.source.startswith(source_start))
    return "".join(output.get("text", "") for output in cell.outputs)


def sample_runs() -> list[list[str]]:
    """The three examples from the brief."""
    runs = re.findall(r"User: +(.+)\n.*\nPath: +(.+)\n.*\nResponse: (.+)", notebook_output("def show(result)"))
    assert len(runs) == 3, "Run build_notebook.py first."
    return [[escape(part) for part in run] for run in runs]


def build() -> None:
    results = json.loads((DOCS / "evaluation_results.json").read_text(encoding="utf-8"))
    llm, rules = results["llm"], results["rules"]
    a, b = llm["summary"], rules["summary"]

    def percent(value: float) -> str:
        return f"{value:.1%}".replace(".0%", "%")

    def quality(name: str) -> list[str]:
        return [f"{s['judge'][name]:.2f}" for s in (a, b)]

    tests_passed = re.search(r"(\d+) passed", notebook_output("!{sys.executable} -m pytest")).group(1)
    shots = DOCS / "screenshots"
    story = [
        p(TITLE, TITLE_STYLE),
        p("Course-End Project 3 · Applied Generative AI Specialisation · Vivek Chemicala"),
        p(f'Source code: <link href="{REPO}" color="#0f766e">{REPO}</link>'),

        p("1. Summary", H1),
        p("This project is a multi-agent assistant for banking customer support. It classifies each message as positive "
          "feedback, negative feedback or a query, and routes it to an agent that replies, opens a support ticket or "
          "looks up a ticket. It is built with LangGraph, OpenAI, SQLite and Streamlit."),
        p(f"On {a['cases']} synthetic test messages, the LLM agents classified {percent(a['classification_accuracy'])} "
          f"correctly, compared with {percent(b['classification_accuracy'])} for a keyword-rule baseline. The test set "
          "is small and was written alongside the prompts, so this is not an estimate of accuracy on real customers."),
        p("<b>All customers, tickets and test messages are synthetic.</b> This is a personal learning project and uses "
          "no real banking data."),

        p("2. Problem and objective", H1),
        p("Digital banks receive many support messages through separate systems, which makes it hard to personalize "
          "replies or give timely status updates. The objective is an assistant that:"),
        bullets("classifies incoming messages as feedback (positive or negative) or queries",
                "personalizes replies based on the classification and the customer's message",
                "creates and tracks tickets in a support database"),

        p("3. Multi-agent design", H1),
        picture(workflow_diagram(), "Figure 1. The LangGraph workflow. Every agent step is also written to the logs."),
        table([
            ["Agent", "What it does", "Required reply"],
            ["Classifier", "Returns the category, sentiment, confidence and reason as structured output, then routes "
             "the message", "None"],
            ["Positive Feedback Handler", "Thanks the customer by name and adds one personal sentence from the LLM",
             "Thank you for your kind words, [CustomerName]! We're delighted to assist you."],
            ["Negative Feedback Handler", "Saves a ticket with a unique 6-digit number and status Unresolved, and adds "
             "one empathetic sentence from the LLM", "We apologize for the inconvenience. A new ticket #[TicketNumber] "
             "has been generated, and our team will follow up shortly."],
            ["Query Handler", "Extracts the ticket number and reads its status from the database",
             "Your ticket #[TicketNumber] is currently marked as: [Status]."],
        ], [0.2, 0.42, 0.38]),
        p("The two feedback handlers are separate graph nodes that share one Feedback Handler class."),
        p("Design decisions", H2),
        bullets(
            "<b>Facts come from code, not the LLM.</b> The LLM classifies and writes one personal sentence. "
            "Ticket numbers, statuses and the required sentences come from code and the database.",
            "<b>Fallbacks.</b> If OpenAI fails, keyword rules and fixed sentences take over and the run is marked as "
            "degraded. If the ticket database fails, the reply says that no ticket was created.",
            "<b>Redaction.</b> Card, account and SSN-style numbers, PINs and passwords are hidden before a message is "
            "logged or sent to OpenAI.",
            "<b>Prompt safety.</b> The prompts tell the model to treat each message as data and ignore any instructions in it.",
        ),

        p("4. Sample use cases", H1),
        p("These are the three examples from the problem statement, run with the LLM agents in the source code notebook."),
        table([["Customer message", "Agent path", "Reply"], *sample_runs()], [0.27, 0.25, 0.48]),
        picture(shots / "02_negative.png", "Figure 2. A complaint creates a ticket. The panel on the right shows the "
                "classification, agent path and database action.", 6.1 * inch),

        p("5. Support database", H1),
        p("SQLite holds four tables. The app starts with five synthetic tickets."),
        table([
            ["Table", "Contents"],
            ["support_tickets", "Ticket number (primary key), customer name, issue, status, created and updated times. "
             "Status is Unresolved, In Progress or Resolved."],
            ["interactions", "Each message with its classification, agent path, reply, ticket numbers, status and time taken"],
            ["agent_steps", "Each agent action with its prompt, output, model, tokens, time taken and any error"],
            ["user_feedback", "Helpful votes, category corrections and reviewer approval"],
        ], [0.22, 0.78]),

        p("6. Streamlit dashboard", H1),
        table([
            ["Tab", "What it shows"],
            ["Support chat", "Chat, classification, agent path, database action, prompt traces and a feedback form"],
            ["Agent scenarios", "Nine test scenarios across the agents, including simulated OpenAI and database outages"],
            ["Tickets", "All tickets, counts by status and a form to update a status"],
            ["History and logs", "Past messages with filters, agent success and failure rates, full traces and "
             "correction approvals"],
            ["Evaluation", "Classification, routing and reply quality results, with every test case"],
        ], [0.22, 0.78]),
        p("<b>Improvement loop:</b> a user can mark a category as wrong. After a reviewer approves the correction, it is "
          "added to the classifier prompt as an example (the latest eight are used)."),
        picture(shots / "07_logs.png", "Figure 3. Agent success rates and message history. The failure and fallbacks "
                "shown come from the simulated outages.", 6.1 * inch),

        p("7. Evaluation", H1),
        p(f"The test set has {a['cases']} hand-labelled messages, 20 per category. It includes sarcasm, mixed sentiment, "
          f"mixed-language text and problems phrased as questions. The agents used {llm['agent_model']}, and "
          f"{llm['judge_model']} graded each reply from 1 to 5. Both were called directly through the OpenAI API."),
        table([
            ["Metric", "LLM agents", "Keyword rules"],
            ["Classification accuracy", *(percent(s["classification_accuracy"]) for s in (a, b))],
            ["Accuracy on hard cases", *(percent(s["accuracy_by_difficulty"]["hard"]) for s in (a, b))],
            ["Routing success (right agent and right action)", *(percent(s["routing_success_rate"]) for s in (a, b))],
            ["Replies matching the required format and database", *(percent(s["response_check_pass_rate"]) for s in (a, b))],
            ["Empathy of feedback replies (1 to 5)", *quality("empathy_feedback")],
            ["Clarity of query replies (1 to 5)", *quality("clarity_queries")],
            ["Relevance of all replies (1 to 5)", *quality("relevance_all")],
            ["Replies with an unsupported claim", *(str(s["judge"]["unsupported_claims"]) for s in (a, b))],
            ["Runs that used a fallback", *(str(s["degraded_runs"]) for s in (a, b))],
            ["Average time per message", *(f"{s['avg_latency_ms'] / 1000:.2f} s" for s in (a, b))],
        ], [0.56, 0.22, 0.22]),
        p("The keyword rules label most unclear messages as queries, so they miss much of the praise and many complaints. "
          "The LLM handles these cases, at the cost of a slower reply."),
        p("Software testing", H2),
        p(f"All {tests_passed} automated tests pass. All 14 planned checks also passed in a full test of the app, "
          "covering chat, tickets, corrections, logs, scenarios, redaction and offline mode. That test found one display "
          "bug, where a message starting with \"1.\" appeared as a list. It has been fixed."),

        p("8. Limitations", H1),
        bullets(
            "The query replies and the judge's instructions were revised after earlier runs on the same test messages. "
            "The scores are a regression check. A fair accuracy estimate needs new messages written by other people.",
            "Redaction uses patterns and misses some formats. For example, \"My password is charming\" is not hidden.",
            "The app has no login and accepts only local connections by default. Hosting it needs authentication, and "
            "customers should then see only their own tickets.",
            "The Query Handler answers ticket status questions only. Other questions are referred to the support team.",
        ),

        p("9. Conclusion", H1),
        p("The project covers both parts of the brief: a working multi-agent workflow connected to a ticket database, and "
          "evaluation, logging and a dashboard to check how it behaves. Useful next steps are an independent test set, "
          "sign-in, and a knowledge base for general banking questions."),
    ]

    def footer(canvas, doc) -> None:
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(doc.leftMargin, 0.45 * inch, "Banking Customer Support AI Agent · Synthetic data only")
        canvas.drawRightString(letter[0] - doc.rightMargin, 0.45 * inch, f"Page {doc.page}")

    SimpleDocTemplate(
        str(OUTPUT), pagesize=letter, title=TITLE, author="Vivek Chemicala",
        leftMargin=0.75 * inch, rightMargin=0.75 * inch, topMargin=0.7 * inch, bottomMargin=0.75 * inch,
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Saved {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    build()
