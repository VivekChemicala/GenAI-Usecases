# GenAI-Usecases

A collection of end-to-end Generative AI and agentic AI applications.

## Projects

| Project | Description | Stack |
| :--- | :--- | :--- |
| [`newsgenie/`](./newsgenie) | **NewsGenie – AI-Powered Information & News Assistant**: unified LangGraph chatbot for verified real-time news (Technology, Finance, Sports) and general Q&A with misinformation filtering and 4-tier fallback handling. | Python, LangGraph, OpenAI, NewsAPI/GNews/RSS, DuckDuckGo/Tavily, Streamlit |
| [`banking-support-agent/`](./banking-support-agent) | **Banking Customer Support AI Agent**: multi-agent LangGraph workflow that classifies messages, thanks customers, opens tickets for problems and looks up ticket status, with an evaluation suite and prompt traces. Uses synthetic data only. | Python, LangGraph, OpenAI, SQLite, Streamlit |
| [`insightforge/`](./insightforge) | **InsightForge – AI-Powered Business Intelligence Assistant**: LangChain RAG BI assistant with custom pandas + FAISS retriever, multi-turn conversation memory, `QAEvalChain` LLMOps evaluation, and interactive Plotly/Streamlit dashboards. | Python, LangChain, OpenAI, FAISS, Pandas, Plotly, Streamlit |
| [`healthcare-assistant/`](./healthcare-assistant) | **Agentic Healthcare Assistant for Medical Task Automation**: LangGraph multi-step virtual medical assistant with goal decomposition, SQLite EHR & Doctor Schedule APIs, FAISS patient memory, MedlinePlus/WHO RAG, `QAEvalChain` evaluation, and a multi-view Streamlit dashboard. Uses synthetic data only. | Python, LangGraph, LangChain, OpenAI, FAISS, SQLite, MedlinePlus API, Plotly, Streamlit |

## Disclaimer

This is a personal learning and portfolio repository. No employer source code, internal architecture, proprietary data, or credentials are included.
