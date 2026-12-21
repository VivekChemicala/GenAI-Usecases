"""Capture real live outputs from NewsGenieWorkflow for documentation and LMS report."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from newsgenie.graph import NewsGenieWorkflow


def main() -> None:
    wf = NewsGenieWorkflow()
    scenarios = [
        (
            "technology_news",
            "Give me the latest verified technology news headlines today.",
            {"selected_category": "technology"},
        ),
        (
            "finance_news",
            "Give me the latest verified finance and stock market news today.",
            {"selected_category": "finance"},
        ),
        (
            "sports_news",
            "What are the top verified sports news headlines today?",
            {"selected_category": "sports"},
        ),
        (
            "general_query",
            "Explain how Retrieval-Augmented Generation (RAG) reduces AI hallucinations.",
            {"selected_category": "auto"},
        ),
        (
            "hybrid_query",
            "How do central bank interest rate decisions affect equity markets, and what is the latest finance news today?",
            {"selected_category": "finance"},
        ),
        (
            "tier3_fallback",
            "Latest technology news updates",
            {"selected_category": "technology", "simulate_news_failure": True, "simulate_search_failure": False},
        ),
        (
            "total_outage_fallback",
            "Latest sports news updates",
            {"selected_category": "sports", "simulate_news_failure": True, "simulate_search_failure": True},
        ),
    ]

    captured = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "mermaid_graph": wf.export_mermaid(),
        "scenarios": {},
    }

    for key, prompt, kwargs in scenarios:
        out = wf.invoke(prompt, thread_id=f"capture-{key}", **kwargs)
        captured["scenarios"][key] = {
            "prompt": prompt,
            "options": kwargs,
            "output": out.model_dump(),
        }
        print(
            f"[CAPTURED] {key}: intent={out.intent}, cat={out.category}, "
            f"articles={len(out.articles)}, web={len(out.web_results)}, "
            f"fallback={out.fallback_used}, nodes={out.node_path}, ms={out.total_latency_ms}"
        )

    out_path = Path("docs/live_sample_outputs.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(captured, indent=2), encoding="utf-8")
    print(f"Saved live sample outputs to {out_path}")


if __name__ == "__main__":
    main()
