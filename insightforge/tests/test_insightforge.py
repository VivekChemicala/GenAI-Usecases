"""Unit and integration tests for InsightForge."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from insightforge.config import DEFAULT_DATA_PATH, Settings, load_settings
from insightforge.data_processor import compute_business_summary, load_sales_data
from insightforge.evaluator import build_benchmark_qa_pairs, evaluate_assistant
from insightforge.knowledge_base import build_knowledge_base, build_knowledge_documents
from insightforge.rag_chain import InsightForgeAssistant
from insightforge.retriever import BusinessIntelligenceRetriever
from insightforge.visualizations import (
    plot_customer_age_segmentation,
    plot_gender_and_satisfaction,
    plot_product_performance,
    plot_region_product_heatmap,
    plot_regional_analysis,
    plot_sales_trends,
    plot_yearly_sales,
)


@pytest.fixture(scope="module")
def sales_df() -> pd.DataFrame:
    return load_sales_data(DEFAULT_DATA_PATH)


@pytest.fixture(scope="module")
def summary(sales_df: pd.DataFrame):
    return compute_business_summary(sales_df)


@pytest.fixture(scope="module")
def local_settings() -> Settings:
    return Settings(openai_api_key=None, data_path=DEFAULT_DATA_PATH)


def test_load_sales_data_validates_schema(sales_df: pd.DataFrame) -> None:
    assert len(sales_df) == 2500
    for col in ["Date", "Product", "Region", "Sales", "Customer_Age", "Customer_Gender", "Customer_Satisfaction"]:
        assert col in sales_df.columns
    assert "Age_Group" in sales_df.columns
    assert "YearMonth" in sales_df.columns


def test_load_sales_data_rejects_missing_columns() -> None:
    bad_df = pd.DataFrame({"Date": ["2024-01-01"], "Sales": [100.0]})
    with pytest.raises(ValueError, match="missing required columns"):
        load_sales_data(bad_df)


def test_business_summary_statistics(summary) -> None:
    s = summary.overall_stats
    assert s["total_sales"] > 0
    assert s["min_sales"] <= s["q1_sales"] <= s["median_sales"] <= s["q3_sales"] <= s["max_sales"]
    assert s["std_sales"] > 0
    assert len(summary.yearly_sales) == 3
    assert len(summary.product_summary) == 4
    assert len(summary.region_summary) == 4
    assert pytest.approx(summary.product_summary["revenue_share_pct"].sum(), rel=1e-3) == 100.0
    assert pytest.approx(summary.region_summary["revenue_share_pct"].sum(), rel=1e-3) == 100.0


def test_knowledge_base_local_tfidf(summary, local_settings: Settings) -> None:
    docs = build_knowledge_documents(summary)
    assert len(docs) == 11
    kb = build_knowledge_base(summary, local_settings, force_local=True)
    assert kb.backend == "tfidf_local"
    hits = kb.similarity_search("product performance revenue satisfaction", k=3)
    assert len(hits) == 3
    dims = [d.metadata["dimension"] for d in hits]
    assert "product_comparison" in dims


def test_custom_retriever_dynamic_pandas_slice(summary, local_settings: Settings) -> None:
    kb = build_knowledge_base(summary, local_settings, force_local=True)
    retriever = BusinessIntelligenceRetriever(summary=summary, knowledge_base=kb, k=3)
    docs = retriever.invoke("How did Widget A perform in North in 2024?")
    assert len(docs) >= 2
    assert docs[0].metadata["category"] == "dynamic_slice"
    assert "Widget A" in docs[0].page_content
    assert "North" in docs[0].page_content
    assert "2024" in docs[0].page_content


def test_assistant_memory_local_mode(summary, local_settings: Settings) -> None:
    assistant = InsightForgeAssistant(summary=summary, settings=local_settings, force_local=True)
    r1 = assistant.ask("Which product generates the most revenue?", session_id="t1")
    assert r1.mode == "local_statistical_fallback"
    assert len(assistant.get_session_history("t1").messages) == 2

    r2 = assistant.ask("What about in 2024?", session_id="t1")
    assert "context:" in r2.standalone_question
    assert len(assistant.get_session_history("t1").messages) == 4

    assistant.clear_memory("t1")
    assert len(assistant.get_session_history("t1").messages) == 0


def test_local_evaluation_report(summary, local_settings: Settings) -> None:
    assistant = InsightForgeAssistant(summary=summary, settings=local_settings, force_local=True)
    pairs = build_benchmark_qa_pairs(summary)
    assert len(pairs) == 6
    report = evaluate_assistant(assistant, qa_pairs=pairs, force_local=True)
    assert report.total_questions == 6
    assert report.accuracy_pct >= 50.0


def test_visualizations_return_figures(summary) -> None:
    figs = [
        plot_sales_trends(summary),
        plot_yearly_sales(summary),
        plot_product_performance(summary),
        plot_regional_analysis(summary),
        plot_region_product_heatmap(summary),
        plot_customer_age_segmentation(summary),
        plot_gender_and_satisfaction(summary),
    ]
    for fig in figs:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1


@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
def test_live_openai_rag_memory_and_qaevalchain(summary) -> None:
    settings = load_settings()
    assistant = InsightForgeAssistant(summary=summary, settings=settings, force_local=False)
    assert assistant.knowledge_base.backend == "faiss_openai"

    # Turn 1 + Turn 2 memory verification
    r1 = assistant.ask("Which product has the highest total sales revenue?", session_id="live-mem")
    top_product = str(summary.product_summary.iloc[0]["Product"])
    assert top_product in r1.answer

    r2 = assistant.ask("How did it perform in the North region in 2024?", session_id="live-mem")
    assert top_product.lower() in r2.standalone_question.lower()
    assert "north" in r2.standalone_question.lower()

    # Live QAEvalChain evaluation
    report = evaluate_assistant(assistant, force_local=False)
    assert "QAEvalChain" in report.evaluator_mode
    assert report.total_questions == 6
    assert report.accuracy_pct >= 80.0
