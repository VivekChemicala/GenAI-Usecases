"""Evaluate classification, routing and response quality on a labelled synthetic test set.

Run with: python -m banking_support.evaluation
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from banking_support.config import PROJECT_ROOT, get_settings
from banking_support.database import SupportDatabase
from banking_support.graph import SupportWorkflow
from banking_support.llm import LLM, build_judge, build_llm
from banking_support.models import HANDLER_FOR_LABEL, LABELS, InteractionResult

CASES_PATH = Path(__file__).parent / "data" / "eval_cases.json"
PUBLISHED_RESULTS_PATH = PROJECT_ROOT / "docs" / "evaluation_results.json"
CUSTOMER_NAME = "Asha"

JUDGE_PROMPT = """You grade replies from a bank's customer support assistant.
You get the customer's message, the assistant's reply and the facts from the ticket database.
The assistant can only thank customers, open a ticket for a problem and look up a ticket's status.
Ticket numbers have 6 digits, and other questions are meant to be referred to the support team.
Score each item from 1 (very poor) to 5 (excellent):
- empathy: the tone fits how the customer feels. A plain, polite tone is right for a neutral question.
- clarity: the customer knows what happened and what comes next.
- relevance: the reply addresses what this customer actually wrote.
Set unsupported_claim to true if the reply states something that is not in the message or the facts, or
promises a result or timeline. "Our team will follow up shortly" is approved wording and is allowed.
Use the full scale and be strict."""


class JudgeScore(BaseModel):
    empathy: int = Field(ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)
    unsupported_claim: bool
    comment: str = Field(description="One short sentence explaining the lowest score.")


def load_cases() -> list[dict[str, Any]]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]


def check_response(result: InteractionResult, db: SupportDatabase) -> list[str]:
    """Check the reply against the required format and the database. Returns the problems found."""
    problems: list[str] = []
    created = [s for s in result.steps if s.action == "Create ticket" and s.status == "ok"]
    tickets = {number: db.get_ticket(number) for number in result.ticket_numbers}

    if result.outcome == "ticket_created":
        number = result.ticket_numbers[0]
        if not re.fullmatch(r"\d{6}", number) or not tickets[number]:
            problems.append("The ticket in the reply is not in the database.")
        elif tickets[number]["status"] != "Unresolved":
            problems.append("The new ticket is not marked Unresolved.")
        expected = (
            f"We apologize for the inconvenience. A new ticket #{number} has been generated, "
            "and our team will follow up shortly."
        )
        if expected not in result.response:
            problems.append("The reply does not use the required ticket format.")
    elif created:
        problems.append("A ticket was created for a message that did not need one.")

    if result.outcome == "thanked":
        expected = f"Thank you for your kind words, {result.customer_name}! We're delighted to assist you."
        if not result.response.startswith(expected):
            problems.append("The reply does not use the required thank-you format.")
    if result.outcome in ("status_returned", "ticket_not_found"):
        for number, ticket in tickets.items():
            expected = (
                f"Your ticket #{number} is currently marked as: {ticket['status']}." if ticket
                else f"We could not find ticket #{number}."
            )
            if expected not in result.response:
                problems.append(f"The reply does not match the database for ticket #{number}.")
    return problems


def _judge(judge: LLM, result: InteractionResult, db: SupportDatabase) -> dict[str, Any]:
    facts = []
    for number in result.ticket_numbers:
        ticket = db.get_ticket(number)
        facts.append(f"Ticket {number}: {ticket['status'] if ticket else 'does not exist'}")
    if result.outcome == "ticket_created":
        facts.append(f"Ticket {result.ticket_numbers[0]} was newly created for this message.")
    user = (
        f"Customer name: {result.customer_name}\nCustomer message: {result.message}\n"
        f"Assistant reply: {result.response}\nDatabase facts: {'; '.join(facts) or 'No ticket involved.'}"
    )
    try:
        score, _ = judge.structured(JudgeScore, JUDGE_PROMPT, user)
        return score.model_dump()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _rate(values: list[bool]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    confusion = {e: {p: 0 for p in LABELS} for e in LABELS}
    for row in rows:
        confusion[row["expected_label"]][row["predicted_label"]] += 1

    per_class = {}
    for label in LABELS:
        hits = confusion[label][label]
        predicted = sum(confusion[e][label] for e in LABELS)
        support = sum(confusion[label].values())
        precision = hits / predicted if predicted else 0.0
        recall = hits / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4), "cases": support,
        }

    judged = [r for r in rows if r["judge"] and "error" not in r["judge"]]
    feedback = [r for r in judged if r["expected_label"] != "query"]
    queries = [r for r in judged if r["expected_label"] == "query"]
    return {
        "cases": len(rows),
        "classification_accuracy": _rate([r["label_correct"] for r in rows]),
        "accuracy_by_difficulty": {
            level: _rate([r["label_correct"] for r in rows if r["difficulty"] == level])
            for level in ("clear", "hard")
        },
        "routing_success_rate": _rate([r["routing_success"] for r in rows]),
        "response_check_pass_rate": _rate([not r["response_problems"] for r in rows]),
        "degraded_runs": sum(r["status"] != "ok" for r in rows),
        "avg_latency_ms": _mean([r["latency_ms"] for r in rows]),
        "per_class": per_class,
        "confusion": confusion,
        "judge": {
            "scored": len(judged),
            "errors": sum(bool(r["judge"]) and "error" in r["judge"] for r in rows),
            "empathy_feedback": _mean([r["judge"]["empathy"] for r in feedback]),
            "clarity_queries": _mean([r["judge"]["clarity"] for r in queries]),
            "empathy_all": _mean([r["judge"]["empathy"] for r in judged]),
            "clarity_all": _mean([r["judge"]["clarity"] for r in judged]),
            "relevance_all": _mean([r["judge"]["relevance"] for r in judged]),
            "unsupported_claims": sum(r["judge"]["unsupported_claim"] for r in judged),
        } if any(r["judge"] for r in rows) else None,
    }


def run_evaluation(
    llm: LLM | None,
    judge: LLM | None = None,
    cases: list[dict[str, Any]] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    workers: int = 6,
) -> dict[str, Any]:
    """Run every case in a temporary database, so evaluation never touches real tickets or logs."""
    cases = cases if cases is not None else load_cases()
    with tempfile.TemporaryDirectory() as folder:
        db = SupportDatabase(Path(folder) / "eval.db")
        workflow = SupportWorkflow(db, llm)

        def run_case(case: dict[str, Any]) -> dict[str, Any]:
            result = workflow.invoke(case["message"], CUSTOMER_NAME, source="evaluation")
            expected_path = ["classifier", HANDLER_FOR_LABEL[case["expected_label"]]]
            return {
                **case,
                "predicted_label": result.classification.label,
                "confidence": result.classification.confidence,
                "label_correct": result.classification.label == case["expected_label"],
                "path": result.path_text,
                "outcome": result.outcome,
                "routing_success": (
                    result.path == expected_path
                    and result.outcome == case["expected_outcome"]
                    and result.status != "failed"
                ),
                "response": result.response,
                "response_problems": check_response(result, db),
                "status": result.status,
                "latency_ms": result.latency_ms,
                "judge": _judge(judge, result, db) if judge else None,
            }

        rows = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(run_case, cases):
                rows.append(row)
                if on_progress:
                    on_progress(len(rows), len(cases))

    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "agent_model": llm.model if llm else "keyword rules (offline)",
        "judge_model": judge.model if judge else None,
        "summary": summarize(rows),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="evaluate only the keyword rules")
    parser.add_argument("--no-judge", action="store_true", help="skip LLM scoring of responses")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "runtime" / "evaluation_results.json")
    args = parser.parse_args()

    settings = get_settings()
    if not args.offline and not settings.has_openai:
        parser.error("OPENAI_API_KEY is not set. Use --offline to evaluate the keyword rules.")

    judge = None if args.offline or args.no_judge else build_judge(settings)
    results: dict[str, Any] = {"rules": run_evaluation(None, judge)}
    if not args.offline:
        results["llm"] = run_evaluation(build_llm(settings), judge)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, run in results.items():
        print(f"\n{name}: {run['agent_model']}")
        print(json.dumps(run["summary"], indent=2))
        for row in run["rows"]:
            if not row["routing_success"] or row["response_problems"]:
                print(f"  {row['id']} expected {row['expected_label']}/{row['expected_outcome']}, "
                      f"got {row['predicted_label']}/{row['outcome']}: {row['message']} {row['response_problems']}")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
