# InsightForge – AI-Powered Business Intelligence Assistant

InsightForge is an end-to-end Business Intelligence (BI) assistant built with **LangChain**, **Retrieval-Augmented Generation (RAG)**, **OpenAI**, **FAISS**, **Pandas**, **Plotly**, and **Streamlit**. It analyzes business sales datasets, answers natural-language BI questions with multi-turn conversation memory, evaluates response accuracy with **`QAEvalChain`**, and renders interactive executive dashboards.

> **Synthetic Data Notice**: The bundled `data/sales_data.csv` is a clearly-labeled **synthetic** dataset (2,500 transactions across 2022–2024) created for reproducible demos and evaluation. You can upload any compatible CSV directly in the Streamlit sidebar.

## Key Features

### Part 1: AI-Powered Business Intelligence Assistant
- **Data Preparation & Advanced Statistical Summary** (`insightforge/data_processor.py`): Computes sales trends by year/quarter/month (with YoY growth and 3-month rolling averages), product & regional comparisons, customer demographic segmentation (age brackets, gender, satisfaction tiers), and statistical measures (mean, median, standard deviation, min/max, quartiles, IQR).
- **Structured Knowledge Base & Vector Store** (`insightforge/knowledge_base.py`): Converts analytical summaries into structured LangChain `Document` chunks indexed in **FAISS** with `OpenAIEmbeddings` (with automatic local TF-IDF fallback when `OPENAI_API_KEY` is not set).
- **Custom LangChain Retriever** (`insightforge/retriever.py`): `BusinessIntelligenceRetriever` (subclass of `BaseRetriever`) combines on-the-fly pandas slice aggregations for query-specific filters (product, region, year, gender) with semantic vector search.
- **Chain Prompts, RAG & Conversation Memory** (`insightforge/prompts.py`, `insightforge/rag_chain.py`): Two-stage prompt chain that reformulates follow-up questions using per-session `InMemoryChatMessageHistory` before retrieving context and synthesizing structured executive answers.

### Part 2: LLMOps (Evaluation, Visualizations & Streamlit UI)
- **Model Evaluation with `QAEvalChain`** (`insightforge/evaluator.py`): Dynamically constructs a 6-question ground-truth benchmark from the active dataset and grades RAG predictions using LangChain's `QAEvalChain`.
- **Interactive BI Visualizations** (`insightforge/visualizations.py`): Plotly charts covering sales trends over time, product revenue vs. satisfaction, regional analysis & Region × Product heatmap, and customer age/gender segmentation.
- **Streamlit Frontend** (`app.py`): Multi-tab UI featuring the AI BI Assistant chat with memory & RAG context inspector, Executive Dashboard & KPIs, LLMOps `QAEvalChain` runner, and Data Explorer with CSV upload.

## Quick Start

```bash
cd insightforge
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # optional: add OPENAI_API_KEY

# Run Streamlit UI
streamlit run app.py

# Run test suite
pytest -v
```

## Project Structure

```text
insightforge/
├── app.py                              # Streamlit UI (AI chat, KPIs, charts, QAEvalChain)
├── data/
│   ├── generate_synthetic_data.py      # Reproducible synthetic sales dataset generator
│   └── sales_data.csv                  # Synthetic dataset (2,500 rows, 2022–2024)
├── insightforge/
│   ├── config.py                       # Settings & runtime diagnostics
│   ├── data_processor.py               # Pandas loading & advanced statistical summary
│   ├── knowledge_base.py               # Structured Documents + FAISS / TF-IDF index
│   ├── retriever.py                    # Custom LangChain BaseRetriever (pandas + vector)
│   ├── prompts.py                      # Chained prompt templates
│   ├── rag_chain.py                    # RAG pipeline + multi-turn conversation memory
│   ├── evaluator.py                    # LangChain QAEvalChain benchmark evaluator
│   └── visualizations.py               # Interactive Plotly BI charts
├── scripts/
│   └── build_notebook.py               # Builds docs/InsightForge_Source_Code.ipynb
├── docs/
│   └── InsightForge_Source_Code.ipynb  # Complete Capstone Jupyter Notebook
└── tests/
    └── test_insightforge.py            # Unit & integration test suite
```
