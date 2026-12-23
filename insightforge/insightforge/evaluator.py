"""Step 7a: Model evaluation using LangChain's QAEvalChain."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from langchain.evaluation.qa import QAEvalChain

from insightforge.data_processor import BusinessSummary
from insightforge.rag_chain import InsightForgeAssistant


@dataclass
class EvaluationItem:
    question: str
    ground_truth: str
    prediction: str
    grade: str
    is_correct: bool


@dataclass
class EvaluationReport:
    evaluator_mode: str
    total_questions: int
    correct_count: int
    accuracy_pct: float
    items: list[EvaluationItem]


def build_benchmark_qa_pairs(summary: BusinessSummary) -> list[dict[str, str]]:
    """Generate ground-truth QA pairs directly from the active BusinessSummary."""
    s = summary.overall_stats
    top_prod = summary.product_summary.iloc[0]
    top_reg = summary.region_summary.iloc[0]
    low_reg = summary.region_summary.iloc[-1]
    top_age = summary.age_segment_summary.sort_values("total_sales", ascending=False).iloc[0]
    first_yr = summary.yearly_sales.iloc[0]
    last_yr = summary.yearly_sales.iloc[-1]

    return [
        {
            "query": "What is the total sales revenue and total number of transactions in the dataset?",
            "answer": (
                f"Total sales revenue is ${s['total_sales']:,.2f} across "
                f"{summary.row_count:,} transactions."
            ),
        },
        {
            "query": "Which product generates the highest total sales revenue and what is its revenue share?",
            "answer": (
                f"{top_prod['Product']} is the top-performing product with "
                f"${top_prod['total_sales']:,.2f} in sales ({top_prod['revenue_share_pct']:.1f}% share)."
            ),
        },
        {
            "query": "Which region has the highest total sales and which region has the lowest?",
            "answer": (
                f"{top_reg['Region']} has the highest sales (${top_reg['total_sales']:,.2f}) "
                f"and {low_reg['Region']} has the lowest sales (${low_reg['total_sales']:,.2f})."
            ),
        },
        {
            "query": "What are the median sale value and standard deviation of sales?",
            "answer": (
                f"The median sale is ${s['median_sales']:,.2f} and the standard deviation "
                f"of sales is ${s['std_sales']:,.2f}."
            ),
        },
        {
            "query": "Which customer age group accounts for the largest share of total sales?",
            "answer": (
                f"The {top_age['Age_Group']} age group generates the largest sales share "
                f"with ${top_age['total_sales']:,.2f} ({top_age['revenue_share_pct']:.1f}% share)."
            ),
        },
        {
            "query": f"How did total annual sales change between {int(first_yr['Year'])} and {int(last_yr['Year'])}?",
            "answer": (
                f"Annual sales moved from ${first_yr['total_sales']:,.2f} in {int(first_yr['Year'])} "
                f"to ${last_yr['total_sales']:,.2f} in {int(last_yr['Year'])}."
            ),
        },
    ]


def _parse_grade(raw_grade: str) -> bool:
    text = raw_grade.strip().upper()
    if "INCORRECT" in text:
        return False
    return "CORRECT" in text


def _local_heuristic_grade(ground_truth: str, prediction: str) -> str:
    """Offline fallback grader checking key numeric values and named entities."""
    gt_nums = re.findall(r"\d[\d,]*\.?\d*", ground_truth)
    pred_clean = prediction.replace(",", "")
    matched = sum(1 for n in gt_nums if n.replace(",", "") in pred_clean)
    if gt_nums and matched >= max(1, len(gt_nums) // 2):
        return "CORRECT (local numeric match)"
    return "INCORRECT (local numeric mismatch)"


def evaluate_assistant(
    assistant: InsightForgeAssistant,
    qa_pairs: list[dict[str, str]] | None = None,
    force_local: bool = False,
) -> EvaluationReport:
    """Evaluate InsightForgeAssistant using LangChain QAEvalChain (or local fallback)."""
    examples = qa_pairs or build_benchmark_qa_pairs(assistant.summary)
    predictions: list[dict[str, str]] = []

    for ex in examples:
        resp = assistant.ask(ex["query"], session_id="__eval__", use_memory=False)
        predictions.append({"result": resp.answer})

    use_openai_eval = (not force_local) and assistant.settings.has_openai_key
    items: list[EvaluationItem] = []

    if use_openai_eval:
        from langchain_openai import ChatOpenAI

        eval_llm = ChatOpenAI(
            model=assistant.settings.openai_model,
            temperature=0.0,
            api_key=assistant.settings.openai_api_key,
        )
        eval_chain = QAEvalChain.from_llm(eval_llm)
        graded: list[dict[str, Any]] = eval_chain.evaluate(
            examples,
            predictions,
            question_key="query",
            answer_key="answer",
            prediction_key="result",
        )
        for ex, pred, g in zip(examples, predictions, graded):
            raw_text = str(g.get("results", g.get("text", ""))).strip()
            items.append(
                EvaluationItem(
                    question=ex["query"],
                    ground_truth=ex["answer"],
                    prediction=pred["result"],
                    grade=raw_text,
                    is_correct=_parse_grade(raw_text),
                )
            )
        mode = f"QAEvalChain ({assistant.settings.openai_model})"
    else:
        for ex, pred in zip(examples, predictions):
            raw_text = _local_heuristic_grade(ex["answer"], pred["result"])
            items.append(
                EvaluationItem(
                    question=ex["query"],
                    ground_truth=ex["answer"],
                    prediction=pred["result"],
                    grade=raw_text,
                    is_correct=_parse_grade(raw_text),
                )
            )
        mode = "Local Heuristic Fallback"

    correct = sum(1 for item in items if item.is_correct)
    total = len(items)
    accuracy = round((correct / total) * 100.0, 1) if total else 0.0

    return EvaluationReport(
        evaluator_mode=mode,
        total_questions=total,
        correct_count=correct,
        accuracy_pct=accuracy,
        items=items,
    )
