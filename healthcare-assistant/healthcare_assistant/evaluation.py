from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from healthcare_assistant.config import PACKAGE_ROOT, PROJECT_ROOT, Settings, get_settings
from healthcare_assistant.database import HealthcareDatabase
from healthcare_assistant.graph import HealthcareAssistantOrchestrator


EVAL_CASES_PATH = PACKAGE_ROOT / "data" / "eval_cases.json"
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "docs" / "evaluation_results.json"
RUNTIME_RESULTS_PATH = PROJECT_ROOT / "runtime" / "evaluation_results.json"


def load_eval_cases(path: Path = EVAL_CASES_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _fact_coverage(answer: str, expected_facts: list[str]) -> float:
    if not expected_facts:
        return 1.0
    lower = answer.lower()
    hits = sum(1 for f in expected_facts if f.lower() in lower)
    return hits / len(expected_facts)


def _grade_with_qa_eval_chain(
    settings: Settings,
    examples: list[dict[str, str]],
    predictions: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], str]:
    """Use LangChain QAEvalChain when OPENAI_API_KEY is available, else deterministic fact grading."""
    if not settings.has_openai_key:
        return [], "offline-fact-grader"
    try:
        from langchain.evaluation.qa import QAEvalChain
        from langchain_openai import ChatOpenAI

        judge_llm = ChatOpenAI(
            api_key=settings.openai_api_key,
            model=settings.openai_judge_model,
            temperature=0.0,
            timeout=settings.api_timeout_seconds,
        )
        eval_chain = QAEvalChain.from_llm(judge_llm)
        graded = eval_chain.evaluate(
            examples,
            predictions,
            question_key="query",
            answer_key="answer",
            prediction_key="result",
        )
        return graded, f"QAEvalChain({settings.openai_judge_model})"
    except Exception:
        return [], "offline-fact-grader"


def run_evaluation(
    offline: bool = False,
    enable_live_web: bool = False,
    save_path: Path | None = DEFAULT_RESULTS_PATH,
) -> dict[str, Any]:
    settings = get_settings()
    if offline:
        settings = settings.model_copy(update={"openai_api_key": ""})

    cases = load_eval_cases()

    # Run against a fresh temporary SQLite DB so evaluation is repeatable and does not pollute app state
    with tempfile.TemporaryDirectory() as tmpdir:
        db = HealthcareDatabase(Path(tmpdir) / "eval_healthcare.db")
        orchestrator = HealthcareAssistantOrchestrator(
            settings=settings,
            db=db,
            enable_live_web=enable_live_web,
            force_offline=offline,
        )

        per_case: list[dict[str, Any]] = []
        qa_examples: list[dict[str, str]] = []
        qa_predictions: list[dict[str, str]] = []

        patient_expected = 0
        patient_hits = 0
        booking_expected = 0
        booking_hits = 0
        action_recall_sum = 0.0
        fact_precision_sum = 0.0
        total_tool_calls = 0
        successful_tool_calls = 0
        total_latency_ms = 0.0

        for case in cases:
            resp = orchestrator.run(case["query"], session_id=f"eval-{case['case_id']}")
            total_latency_ms += resp.total_latency_ms

            # Patient resolution accuracy
            exp_pat = case.get("expected_patient_id")
            actual_pat = resp.patient.patient_id if resp.patient else None
            pat_ok = True
            if exp_pat:
                patient_expected += 1
                pat_ok = actual_pat == exp_pat
                if pat_ok:
                    patient_hits += 1

            # Planner action recall
            exp_actions = set(case.get("expected_actions", []))
            actual_actions = {sg.action for sg in resp.plan.sub_goals}
            action_recall = (
                len(exp_actions & actual_actions) / len(exp_actions)
                if exp_actions
                else 1.0
            )
            action_recall_sum += action_recall

            # Booking success rate
            booking_ok = None
            if "book_appointment" in exp_actions:
                booking_expected += 1
                appt = (resp.appointment_result or {}).get("appointment") or {}
                exp_spec = case.get("expected_specialty")
                booking_ok = (
                    (resp.appointment_result or {}).get("status") == "booked"
                    and (not exp_spec or appt.get("specialty") == exp_spec)
                )
                if booking_ok:
                    booking_hits += 1

            # Tool execution metrics
            for t in resp.tool_traces:
                total_tool_calls += 1
                if t.status == "success":
                    successful_tool_calls += 1

            fact_score = _fact_coverage(resp.final_answer, case.get("expected_facts", []))
            fact_precision_sum += fact_score

            qa_examples.append(
                {"query": case["query"], "answer": case["reference_answer"]}
            )
            qa_predictions.append({"result": resp.final_answer})

            per_case.append(
                {
                    "case_id": case["case_id"],
                    "name": case["name"],
                    "mode": resp.mode,
                    "patient_ok": pat_ok,
                    "expected_patient": exp_pat,
                    "actual_patient": actual_pat,
                    "action_recall": round(action_recall * 100, 1),
                    "planned_actions": [sg.action for sg in resp.plan.sub_goals],
                    "booking_ok": booking_ok,
                    "fact_coverage": round(fact_score * 100, 1),
                    "latency_ms": resp.total_latency_ms,
                    "tool_count": len(resp.tool_traces),
                    "tools_failed": sum(1 for t in resp.tool_traces if t.status == "failed"),
                }
            )

        graded, grader_name = _grade_with_qa_eval_chain(
            settings, qa_examples, qa_predictions
        )
        qa_correct = 0
        for idx, row in enumerate(per_case):
            if idx < len(graded):
                verdict_text = str(graded[idx].get("results", "")).upper()
                is_correct = "CORRECT" in verdict_text and "INCORRECT" not in verdict_text
                row["qa_eval_grade"] = "CORRECT" if is_correct else "INCORRECT"
            else:
                is_correct = row["fact_coverage"] >= 60.0 and row["patient_ok"]
                row["qa_eval_grade"] = "CORRECT" if is_correct else "INCORRECT"
            if is_correct:
                qa_correct += 1

        n = max(len(cases), 1)
        summary = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "mode": "offline" if offline or not settings.has_openai_key else "llm",
            "model": "rule-based-offline" if offline or not settings.has_openai_key else settings.openai_model,
            "grader": grader_name,
            "live_web_enabled": enable_live_web,
            "total_cases": len(cases),
            "metrics": {
                "patient_resolution_rate": round(100.0 * patient_hits / max(patient_expected, 1), 1),
                "planner_action_recall": round(100.0 * action_recall_sum / n, 1),
                "booking_success_rate": round(100.0 * booking_hits / max(booking_expected, 1), 1),
                "tool_success_rate": round(100.0 * successful_tool_calls / max(total_tool_calls, 1), 1),
                "qa_eval_accuracy": round(100.0 * qa_correct / n, 1),
                "response_fact_precision": round(100.0 * fact_precision_sum / n, 1),
                "avg_latency_ms": round(total_latency_ms / n, 1),
            },
            "per_case": per_case,
        }

        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Agentic Healthcare Assistant LLMOps evaluation."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministic offline evaluation without OpenAI API calls.",
    )
    parser.add_argument(
        "--live-web",
        action="store_true",
        help="Enable live MedlinePlus NIH API calls during evaluation.",
    )
    args = parser.parse_args()
    res = run_evaluation(offline=args.offline, enable_live_web=args.live_web)
    print(json.dumps(res["metrics"], indent=2))
    print(f"Grader: {res['grader']} | Mode: {res['mode']} | Saved to {DEFAULT_RESULTS_PATH}")


if __name__ == "__main__":
    main()
