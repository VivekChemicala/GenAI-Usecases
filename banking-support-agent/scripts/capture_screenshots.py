"""Screenshot the running app and compile docs/BankingSupport_Screenshots.pdf.

First run `playwright install chromium` and `streamlit run app.py`.
"""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Page, sync_playwright
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer
from reportlab.lib.utils import ImageReader

DOCS = Path(__file__).resolve().parent.parent / "docs"
SHOTS = DOCS / "screenshots"
URL = "http://localhost:8501"


def wait_idle(page: Page) -> None:
    page.wait_for_timeout(1000)
    page.wait_for_function(
        "() => !document.querySelector('[data-testid=\"stStatusWidget\"], [data-testid=\"stSpinner\"]')",
        timeout=120_000,
    )
    page.wait_for_timeout(800)


def capture() -> list[tuple[str, Path]]:
    SHOTS.mkdir(parents=True, exist_ok=True)
    shots: list[tuple[str, Path]] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_context(viewport={"width": 1440, "height": 900}).new_page()
        page.goto(URL)
        page.get_by_text("Banking Support Assistant").first.wait_for()
        wait_idle(page)

        def shot(name: str, caption: str) -> None:
            path = SHOTS / f"{len(shots) + 1:02d}_{name}.png"
            page.screenshot(path=str(path))
            shots.append((caption, path))

        def tab(name: str) -> None:
            page.get_by_role("tab", name=name).click()
            wait_idle(page)

        for button, name, caption in (
            ("Say thanks", "positive", "Positive feedback goes to the Positive Feedback Handler"),
            ("Report a problem", "negative", "Negative feedback creates a ticket in support_tickets"),
            ("Check a ticket", "query", "A query returns the ticket status from the database"),
        ):
            page.get_by_role("button", name=button).click()
            wait_idle(page)
            shot(name, caption)

        page.locator("summary", has_text="Classify message").first.click()
        page.wait_for_timeout(700)
        shot("prompt_trace", "The prompt and output of each agent step can be opened")

        tab("Agent scenarios")
        page.get_by_test_id("stMain").get_by_role("button", name="Run", exact=True).click()
        page.get_by_text("scenarios behaved as expected").wait_for(timeout=120_000)
        wait_idle(page)
        shot("scenarios", "Test scenarios for each agent, including simulated outages")
        tab("Tickets")
        shot("tickets", "Support tickets and status updates (synthetic data)")
        tab("History and logs")
        shot("logs", "Agent success and failure rates and message history")
        page.get_by_text("Trace for message").scroll_into_view_if_needed()
        page.mouse.move(900, 600)
        page.mouse.wheel(0, 500)
        page.wait_for_timeout(700)
        shot("log_trace", "The full trace of a logged message")
        tab("Evaluation")
        page.mouse.wheel(0, -3000)
        page.wait_for_timeout(700)
        shot("evaluation", "Evaluation of the LLM agents against the keyword baseline")
        browser.close()
    return shots


def build_pdf(shots: list[tuple[str, Path]]) -> None:
    styles = getSampleStyleSheet()
    story = []
    for index, (caption, path) in enumerate(shots):
        if index:
            story.append(PageBreak())
        width, height = ImageReader(str(path)).getSize()
        image_width = 10 * inch
        story += [
            Paragraph(f"{index + 1}. {caption}", styles["Heading2"]),
            Spacer(1, 6),
            Image(str(path), width=image_width, height=image_width * height / width),
        ]
    SimpleDocTemplate(
        str(DOCS / "BankingSupport_Screenshots.pdf"), pagesize=landscape(letter),
        leftMargin=0.5 * inch, rightMargin=0.5 * inch, topMargin=0.5 * inch, bottomMargin=0.4 * inch,
        title="Banking Customer Support AI Agent: Application Screenshots",
    ).build(story)


if __name__ == "__main__":
    build_pdf(capture())
