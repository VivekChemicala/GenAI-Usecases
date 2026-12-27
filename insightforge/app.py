"""InsightForge – Streamlit Business Intelligence Assistant & LLMOps Dashboard."""

from __future__ import annotations

import re
import uuid

import pandas as pd
import streamlit as st

from insightforge.config import load_settings
from insightforge.data_processor import compute_business_summary, load_sales_data
from insightforge.evaluator import evaluate_assistant
from insightforge.rag_chain import InsightForgeAssistant
from insightforge.visualizations import (
    plot_customer_age_segmentation,
    plot_gender_and_satisfaction,
    plot_product_performance,
    plot_region_product_heatmap,
    plot_regional_analysis,
    plot_sales_trends,
    plot_yearly_sales,
)

st.set_page_config(
    page_title="InsightForge – AI Business Intelligence",
    page_icon="📊",
    layout="wide",
)

SUGGESTED_QUESTIONS = [
    "Which product and region drive the most revenue, and how do they compare?",
    "What are the mean, median, and standard deviation of sales across the dataset?",
    "How did annual sales trend from 2022 to 2024, and which months peaked?",
    "Which customer age group and gender segment spend the most?",
    "How did Widget A perform in the North region in 2024?",
]


@st.cache_resource(show_spinner="Building InsightForge knowledge base and RAG index...")
def _init_assistant_from_df(df_hash: str, df: pd.DataFrame) -> tuple:
    settings = load_settings()
    summary = compute_business_summary(df)
    assistant = InsightForgeAssistant(summary=summary, settings=settings)
    return settings, summary, assistant


def _escape_currency_markdown(text: str) -> str:
    """Escape currency dollar signs outside code blocks/spans so Streamlit skips LaTeX math."""
    parts = re.split(r"(```[\s\S]*?```|`[^`\n]+`)", text)
    return "".join(
        part if part.startswith("`") else re.sub(r"(?<!\\)\$", r"\\$", part)
        for part in parts
    )


def _load_active_dataframe(uploaded_file) -> tuple[pd.DataFrame, str, str]:
    settings = load_settings()
    if uploaded_file is not None:
        df = load_sales_data(uploaded_file)
        label = f"Uploaded CSV: {uploaded_file.name} ({len(df):,} rows)"
        key = f"upload:{uploaded_file.name}:{len(df)}:{df['Sales'].sum():.2f}"
        return df, label, key

    df = load_sales_data(settings.data_path)
    label = f"Synthetic Dataset: {settings.data_path.name} ({len(df):,} rows — clearly labeled synthetic)"
    key = f"default:{settings.data_path}:{len(df)}:{df['Sales'].sum():.2f}"
    return df, label, key


def main() -> None:
    st.title("InsightForge – AI-Powered Business Intelligence Assistant")
    st.caption(
        "LangChain RAG + Custom Pandas Retriever + Conversation Memory + QAEvalChain LLMOps"
    )

    with st.sidebar:
        st.header("Data & Configuration")
        uploaded_file = st.file_uploader(
            "Upload Sales CSV (optional)",
            type=["csv"],
            help="Required columns: Date, Product, Region, Sales, Customer_Age, Customer_Gender, Customer_Satisfaction",
        )

        try:
            df, dataset_label, df_key = _load_active_dataframe(uploaded_file)
        except Exception as exc:
            st.error(f"Failed to load dataset: {exc}")
            st.stop()

        settings, summary, assistant = _init_assistant_from_df(df_key, df)
        st.info(dataset_label)

        status = settings.provider_status()
        st.subheader("Runtime Status")
        st.markdown(f"- **LLM**: `{status['llm_mode']}`")
        st.markdown(f"- **Vector Store**: `{status['embeddings_mode']}`")
        st.markdown(f"- **Evaluator**: `{status['eval_mode']}`")

        st.divider()
        st.subheader("Conversation Memory")
        if "session_id" not in st.session_state:
            st.session_state.session_id = f"streamlit-{uuid.uuid4().hex}"
        if "chat_messages" not in st.session_state:
            st.session_state.chat_messages = []
        if st.session_state.get("active_df_key") != df_key:
            st.session_state.active_df_key = df_key
            st.session_state.chat_messages = []
            st.session_state.pop("executive_brief", None)
            st.session_state.pop("eval_report", None)
            st.session_state.pop("pending_prompt", None)
            st.session_state.session_id = f"streamlit-{uuid.uuid4().hex}"

        if st.button("Clear Conversation Memory", use_container_width=True):
            assistant.clear_memory(st.session_state.session_id)
            st.session_state.chat_messages = []
            st.rerun()

        st.divider()
        st.subheader("Quick BI Prompts")
        for idx, q in enumerate(SUGGESTED_QUESTIONS):
            if st.button(q, key=f"quick_q_{idx}", use_container_width=True):
                st.session_state.pending_prompt = q

    tab_chat, tab_viz, tab_eval, tab_data = st.tabs(
        [
            "AI BI Assistant",
            "Visualizations & KPIs",
            "LLMOps Evaluation (QAEvalChain)",
            "Data Explorer",
        ]
    )

    # ------------------------------------------------------------------ #
    # TAB 1: AI BI Assistant (RAG + Prompt Chaining + Memory)
    # ------------------------------------------------------------------ #
    with tab_chat:
        col_head, col_btn = st.columns([3, 1])
        with col_head:
            st.subheader("Ask InsightForge About Your Business Data")
        with col_btn:
            if st.button("Generate Executive Brief", type="primary", use_container_width=True):
                with st.spinner("Generating executive brief..."):
                    brief = assistant.generate_executive_brief()
                st.session_state.executive_brief = brief

        if "executive_brief" in st.session_state:
            with st.expander("Executive Brief", expanded=True):
                st.markdown(_escape_currency_markdown(st.session_state.executive_brief))

        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(_escape_currency_markdown(msg["content"]))
                if msg["role"] == "assistant" and msg.get("docs"):
                    with st.expander("Retrieved RAG Context & Query Rewrite"):
                        st.caption(f"Standalone Query: `{msg['standalone_question']}` | Mode: `{msg['mode']}`")
                        for i, doc_text in enumerate(msg["docs"], start=1):
                            st.markdown(f"**Source {i}**")
                            st.code(doc_text, language="text")

        prompt = st.chat_input("Ask a question (follow-up questions remember prior context)...")
        if "pending_prompt" in st.session_state and st.session_state.pending_prompt:
            prompt = st.session_state.pending_prompt
            st.session_state.pending_prompt = None

        if prompt:
            st.session_state.chat_messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving statistics and generating insights..."):
                    resp = assistant.ask(
                        question=prompt,
                        session_id=st.session_state.session_id,
                        use_memory=True,
                    )
                st.markdown(_escape_currency_markdown(resp.answer))
                doc_texts = [d.page_content for d in resp.retrieved_docs]
                with st.expander("Retrieved RAG Context & Query Rewrite"):
                    st.caption(f"Standalone Query: `{resp.standalone_question}` | Mode: `{resp.mode}`")
                    for i, doc_text in enumerate(doc_texts, start=1):
                        st.markdown(f"**Source {i}**")
                        st.code(doc_text, language="text")

            st.session_state.chat_messages.append(
                {
                    "role": "assistant",
                    "content": resp.answer,
                    "standalone_question": resp.standalone_question,
                    "mode": resp.mode,
                    "docs": doc_texts,
                }
            )

    # ------------------------------------------------------------------ #
    # TAB 2: Visualizations & KPIs
    # ------------------------------------------------------------------ #
    with tab_viz:
        s = summary.overall_stats
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Revenue", f"${s['total_sales']:,.0f}")
        k2.metric("Transactions", f"{summary.row_count:,}")
        k3.metric("Mean / Median Sale", f"${s['mean_sales']:,.2f}", f"Median ${s['median_sales']:,.2f}")
        k4.metric("Sales Std Dev", f"${s['std_sales']:,.2f}", f"IQR ${s['iqr_sales']:,.2f}")
        k5.metric("Avg Satisfaction", f"{s['mean_satisfaction']:.2f} / 5.0")

        st.divider()
        st.subheader("1. Sales Trends Over Time")
        c1, c2 = st.columns([2, 1])
        with c1:
            st.plotly_chart(plot_sales_trends(summary), use_container_width=True)
        with c2:
            st.plotly_chart(plot_yearly_sales(summary), use_container_width=True)

        st.subheader("2. Product Performance Comparison")
        st.plotly_chart(plot_product_performance(summary), use_container_width=True)

        st.subheader("3. Regional Analysis")
        r1, r2 = st.columns(2)
        with r1:
            st.plotly_chart(plot_regional_analysis(summary), use_container_width=True)
        with r2:
            st.plotly_chart(plot_region_product_heatmap(summary), use_container_width=True)

        st.subheader("4. Customer Demographics & Segmentation")
        d1, d2 = st.columns([3, 2])
        with d1:
            st.plotly_chart(plot_customer_age_segmentation(summary), use_container_width=True)
        with d2:
            st.plotly_chart(plot_gender_and_satisfaction(summary), use_container_width=True)

    # ------------------------------------------------------------------ #
    # TAB 3: LLMOps Evaluation (QAEvalChain)
    # ------------------------------------------------------------------ #
    with tab_eval:
        st.subheader("Automated Model Evaluation with LangChain QAEvalChain")
        st.markdown(
            "Runs a 6-question ground-truth benchmark dynamically derived from the active dataset "
            "(revenue totals, top product, regional ranking, median/std statistics, age segmentation, "
            "and YoY growth) and grades each RAG response with `QAEvalChain`."
        )
        if st.button("Run QAEvalChain Evaluation", type="primary"):
            with st.spinner("Running RAG predictions and QAEvalChain grading..."):
                report = evaluate_assistant(assistant)
            st.session_state.eval_report = report

        if "eval_report" in st.session_state:
            report = st.session_state.eval_report
            e1, e2, e3 = st.columns([1, 1, 2])
            e1.metric("Accuracy", f"{report.accuracy_pct:.1f}%")
            e2.metric("Passed", f"{report.correct_count} / {report.total_questions}")
            e3.metric("Evaluator", report.evaluator_mode)

            rows = [
                {
                    "Question": it.question,
                    "Ground Truth": it.ground_truth,
                    "Model Prediction": it.prediction[:220] + ("..." if len(it.prediction) > 220 else ""),
                    "Verdict": "PASS" if it.is_correct else "FAIL",
                    "QAEvalChain Grade": it.grade,
                }
                for it in report.items
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------ #
    # TAB 4: Data Explorer
    # ------------------------------------------------------------------ #
    with tab_data:
        st.subheader("Dataset Preview & Statistical Summary")
        st.dataframe(summary.raw_df.head(100), use_container_width=True)
        st.subheader("Descriptive Statistics")
        st.dataframe(
            summary.raw_df[["Sales", "Customer_Age", "Customer_Satisfaction"]].describe().round(2),
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
