"""Capture live screenshots of the running NewsGenie Streamlit app and compile NewsGenie_Screenshots.pdf."""

from __future__ import annotations

import time
from pathlib import Path

from PIL import Image as PILImage
from playwright.sync_api import sync_playwright
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

SHOTS_DIR = Path("docs/screenshots")
SHOTS_DIR.mkdir(parents=True, exist_ok=True)


def wait_for_streamlit_idle(page, timeout_s: float = 35.0) -> None:
    """Wait until Streamlit's running indicator / spinner disappears."""
    time.sleep(1.2)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        running = page.locator('[data-testid="stStatusWidget"]').count()
        spinner = page.locator('[data-testid="stSpinner"]').count()
        if running == 0 and spinner == 0:
            time.sleep(0.8)
            return
        time.sleep(0.5)


def capture_shots() -> list[tuple[str, str, Path]]:
    captured: list[tuple[str, str, Path]] = []
    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp("http://localhost:29229")
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()

        # 1. Home & Sidebar
        page.goto("http://localhost:8501", wait_until="networkidle", timeout=30000)
        page.wait_for_selector("text=NewsGenie", timeout=20000)
        wait_for_streamlit_idle(page)
        p1 = SHOTS_DIR / "01_home_and_sidebar.png"
        page.screenshot(path=str(p1), full_page=False)
        captured.append((
            "1. Home Dashboard & Sidebar Controls",
            "Unified Streamlit interface showing Category Selector, Quick Live Briefings (Tech, Finance, Sports), "
            "Misinformation Guard toggle, Session Management, and Live API Status (OpenAI gpt-4o-mini, Trusted RSS, DuckDuckGo).",
            p1,
        ))
        print("Captured 01_home_and_sidebar.png")

        # 2. Technology News
        page.get_by_role("button", name="Latest Technology News").click()
        wait_for_streamlit_idle(page)
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        time.sleep(0.6)
        p2 = SHOTS_DIR / "02_technology_news.png"
        page.screenshot(path=str(p2), full_page=False)
        captured.append((
            "2. Real-Time Technology News & Verified Source Cards",
            "Live Technology news briefing synthesized by OpenAI from parallel Tier-1 RSS feeds (TechCrunch, Ars Technica, "
            "BBC Technology, The Verge) with credibility tier badges, scores, and clickable links.",
            p2,
        ))
        print("Captured 02_technology_news.png")

        # 3. Finance News (start fresh session so screenshot is clean)
        page.get_by_role("button", name="New Session").click()
        wait_for_streamlit_idle(page)
        page.get_by_role("button", name="Finance", exact=True).click()
        wait_for_streamlit_idle(page)
        p3 = SHOTS_DIR / "03_finance_news.png"
        page.screenshot(path=str(p3), full_page=False)
        captured.append((
            "3. Real-Time Finance & Markets News Briefing",
            "Session 2 demonstrating independent multi-session management and live Finance headlines from CNBC, "
            "MarketWatch, and BBC Business with Tier-1 credibility verification.",
            p3,
        ))
        print("Captured 03_finance_news.png")

        # 4. Sports News
        page.get_by_role("button", name="New Session").click()
        wait_for_streamlit_idle(page)
        page.get_by_role("button", name="Sports", exact=True).click()
        wait_for_streamlit_idle(page)
        p4 = SHOTS_DIR / "04_sports_news.png"
        page.screenshot(path=str(p4), full_page=False)
        captured.append((
            "4. Real-Time Sports News Headlines",
            "Session 3 displaying curated live Sports updates from ESPN, BBC Sport, and CBS Sports with "
            "source credibility scoring and deduplication.",
            p4,
        ))
        print("Captured 04_sports_news.png")

        # 5. General Query + Expanded Workflow Trace
        page.get_by_role("button", name="New Session").click()
        wait_for_streamlit_idle(page)
        page.get_by_role("button", name="General AI Question").click()
        wait_for_streamlit_idle(page)
        trace_exp = page.locator("summary", has_text="Workflow Trace").first
        if trace_exp.count() > 0:
            trace_exp.click()
            time.sleep(0.6)
        p5 = SHOTS_DIR / "05_general_query_and_trace.png"
        page.screenshot(path=str(p5), full_page=False)
        captured.append((
            "5. General Query Differentiation & LangGraph Workflow Trace",
            "General conceptual query routed directly through classify_query -> generate_response without unnecessary "
            "news API calls, with expanded LangGraph execution trace showing intent, category, latency, and classifier mode.",
            p5,
        ))
        print("Captured 05_general_query_and_trace.png")

        # 6. Simulated Outage & Safe Fallback
        page.get_by_role("button", name="New Session").click()
        wait_for_streamlit_idle(page)
        outage_exp = page.locator("summary", has_text="Simulate API Outages").first
        if outage_exp.count() > 0:
            outage_exp.click()
            time.sleep(0.4)
        # Check both outage checkboxes in sidebar
        page.get_by_text("Simulate News API & RSS Outage").click()
        time.sleep(0.3)
        page.get_by_text("Simulate Web Search Outage").click()
        time.sleep(0.3)
        page.get_by_role("button", name="Tech", exact=True).click()
        wait_for_streamlit_idle(page)
        trace_exp2 = page.locator("summary", has_text="Workflow Trace").first
        if trace_exp2.count() > 0:
            trace_exp2.click()
            time.sleep(0.5)
        p6 = SHOTS_DIR / "06_fallback_error_handling.png"
        page.screenshot(path=str(p6), full_page=False)
        captured.append((
            "6. Simulated API Outage & Safe Fallback Mechanism",
            "With both News API/RSS and Web Search outages simulated, LangGraph routes through handle_fallback -> "
            "generate_response, displaying transparent recovery guidance and zero fabricated headlines.",
            p6,
        ))
        print("Captured 06_fallback_error_handling.png")

        # 7. LangGraph Architecture Tab
        page.get_by_role("tab", name="LangGraph Architecture & Fallback Design").click()
        time.sleep(0.8)
        p7 = SHOTS_DIR / "07_langgraph_architecture_tab.png"
        page.screenshot(path=str(p7), full_page=False)
        captured.append((
            "7. LangGraph Architecture & 4-Tier Fallback Design Tab",
            "Built-in architecture reference displaying the compiled LangGraph Mermaid StateGraph, query routing rules, "
            "and 4-tier API resilience chain directly inside the Streamlit app.",
            p7,
        ))
        print("Captured 07_langgraph_architecture_tab.png")

        context.close()
    return captured


def build_screenshots_pdf(items: list[tuple[str, str, Path]], out_pdf: Path) -> None:
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=landscape(letter),
        leftMargin=0.5 * inch,
        rightMargin=0.5 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
        title="NewsGenie – Live Application Screenshots",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("STitle", parent=styles["Heading1"], fontSize=14, textColor=colors.HexColor("#1e3a8a"), spaceAfter=3)
    desc_style = ParagraphStyle("SDesc", parent=styles["BodyText"], fontSize=9.2, leading=12.5, textColor=colors.HexColor("#334155"), spaceAfter=8)

    story = []
    for idx, (title, desc, img_path) in enumerate(items):
        if idx > 0:
            story.append(PageBreak())
        # Convert PNG to high-quality JPEG so total PDF stays compact (~1.5 MB, well under 10 MB)
        jpg_path = img_path.with_suffix(".jpg")
        with PILImage.open(img_path) as im:
            im.convert("RGB").save(jpg_path, "JPEG", quality=86, optimize=True)
            w_px, h_px = im.size

        banner = Table(
            [[Paragraph(
                f"<font size='12'><b>NewsGenie – Application Screenshots</b></font>  "
                f"<font size='9.5' color='#dbeafe'>|  {title}</font>",
                ParagraphStyle("SBanner", parent=desc_style, textColor=colors.white),
            )]],
            colWidths=[10.0 * inch],
        )
        banner.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#1e3a8a")),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ]))
        story.append(banner)
        story.append(Spacer(1, 6))
        story.append(Paragraph(desc, desc_style))

        max_w = 10.0 * inch
        max_h = 6.1 * inch
        scale = min(max_w / w_px, max_h / h_px)
        story.append(RLImage(str(jpg_path), width=w_px * scale, height=h_px * scale))

    doc.build(story)
    print(f"Built {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    items = capture_shots()
    build_screenshots_pdf(items, Path("docs/NewsGenie_Screenshots.pdf"))


if __name__ == "__main__":
    main()
