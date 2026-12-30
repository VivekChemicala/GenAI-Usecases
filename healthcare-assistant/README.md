# Agentic Healthcare Assistant for Medical Task Automation

An end-to-end **Agentic Healthcare Assistant** built with **LangGraph**, **LangChain**, **OpenAI**, **FAISS**, **SQLite**, **MedlinePlus NIH API / WHO RAG**, and **Streamlit**. It decomposes multi-step patient and attendant requests into sequential sub-goals, retrieves and summarizes patient medical histories, books specialist appointments via a Doctor Schedule API, manages structured/unstructured EHR records, and searches trusted medical references.

> **Synthetic Data & Medical Disclaimer:** All patients, medical histories, clinical alerts, doctor profiles, schedules, and evaluation cases are 100% synthetic. Do not enter real patient or protected health information (PHI). Generated medical summaries are educational only and do not constitute clinical advice.

## Architecture & Agent Execution Flow

```mermaid
flowchart LR
    U[Patient / Attendant Query] --> P[Identify Patient & Load Memory]
    P --> PL[Planner: Goal Decomposition]
    PL --> EX[Sequential Tool Executor]
    EX --> EHR[(SQLite EHR DB)]
    EX --> SCH[(Doctor Schedule API)]
    EX --> FAISS[(FAISS Patient Memory & Medical RAG)]
    EX --> MED[MedlinePlus NIH API + WHO Corpus]
    EX --> SYN[Prompt-Chained Response Synthesizer]
    SYN --> LOG[(Memory Update & LLMOps Logs)]
```

### Sample Multi-Step Workflow
**Input:** *"My 70-year-old father has chronic kidney disease. I want to book a nephrologist for him. Also, can you summarize latest treatment methods?"*

1. **Identify patient & context:** Resolves synthetic patient **Arthur Vance (`PAT-1001`, age 70, `father`)** and loads long-term memory preferences (prefers morning slots before noon; NSAID avoidance alert).
2. **Retrieve medical history:** Queries SQLite EHR + FAISS summary index for diagnoses (CKD Stage 3b, hypertension, T2DM), medications (Losartan, Empagliflozin), recent labs (eGFR 37, Potassium 5.1), and alerts.
3. **Book appointment:** Queries open Nephrology slots via the Doctor Schedule API and atomically reserves a morning slot with Dr. Priya Nair or Dr. Owen Bennett.
4. **Search & summarize treatments (RAG):** Queries the live MedlinePlus NIH Health Topics API + WHO/MedlinePlus FAISS index and synthesizes cited treatment options (ACEi/ARB, SGLT2 inhibitors, finerenone, GLP-1 RAs, nephrotoxin avoidance).

## Quick Start

```bash
cd healthcare-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # optional: add OPENAI_API_KEY; runs in offline mode without it

streamlit run app.py
pytest
```

## Streamlit Dashboard

The app listens on `localhost` only by default and has no authentication.

| Tab | Capabilities |
| :--- | :--- |
| **Assistant Chat** | Interactive chat, 5 one-click multi-step scenario launchers, expandable Planning Breakdown, Tool Execution Trace, MedlinePlus/WHO citations, and Memory Context |
| **Patient View (EHR)** | Patient demographics, prominent clinical alerts/allergies, on-demand LLM medical history summary, structured/unstructured record table, and Attendant Add Record form (auto-refreshes FAISS) |
| **Doctor View & Appointments** | Real-time KPIs, specialty/doctor filters, appointment status controls (`Scheduled` / `Completed` / `Cancelled` with automatic slot release), open slot browser, and manual booking |
| **Medical Knowledge (RAG)** | Direct MedlinePlus NIH API + WHO FAISS disease/treatment search with ranked citations |
| **Memory & Logs** | Tool usage reliability chart & metrics table, SQLite long-term patient memory viewer, FAISS indexed patient summaries, and full interaction/plan/prompt logs |
| **Evaluation & LLMOps** | Per-module evaluation KPIs, Plotly performance chart, per-case breakdown table, and buttons to run offline or live OpenAI + `QAEvalChain` evaluation |

## LLMOps Evaluation

Evaluated on 10 synthetic multi-step clinical scenarios in `healthcare_assistant/data/eval_cases.json` using OpenAI `gpt-4o-mini`, live MedlinePlus NIH API retrieval, and LangChain `QAEvalChain(gpt-4o-mini)`:

| Module Metric | Live LLM + MedlinePlus API |
| :--- | ---: |
| Patient resolution rate | 100.0% |
| Planner action recall | 100.0% |
| Appointment booking success rate | 100.0% |
| Tool execution success rate | 100.0% |
| `QAEvalChain` accuracy | 80.0% |
| Response clinical fact precision | 91.7% |

Full results are saved in [`docs/evaluation_results.json`](docs/evaluation_results.json). Reproduce with:

```bash
python -m healthcare_assistant.evaluation --live-web   # Live OpenAI + QAEvalChain + MedlinePlus API
python -m healthcare_assistant.evaluation --offline    # Deterministic offline mode (no API key)
```

## Project Structure

```text
healthcare-assistant/
├── app.py                              # Multi-view Streamlit dashboard
├── healthcare_assistant/
│   ├── config.py                       # Pydantic settings (.env support)
│   ├── models.py                       # Pydantic v2 domain & trace schemas
│   ├── database.py                     # Synthetic SQLite EHR, Doctor Schedule, memory & logs
│   ├── vector_store.py                 # FAISS IndexFlatIP (OpenAI + local hashed fallback)
│   ├── memory.py                       # Long-term patient memory + FAISS summary manager
│   ├── rag.py                          # Live MedlinePlus NIH API + WHO/MedlinePlus FAISS RAG
│   ├── prompts.py                      # Structured prompt templates for each agentic sub-task
│   ├── llm.py                          # OpenAI/LangChain structured & text generation client
│   ├── planner.py                      # Goal decomposition planner (LLM + rule-based fallback)
│   ├── tools.py                        # EHR, Doctor Schedule, and Medical RAG tools
│   ├── graph.py                        # LangGraph StateGraph orchestrator with MemorySaver
│   ├── evaluation.py                   # QAEvalChain + per-module LLMOps evaluation CLI
│   ├── scenarios.py                    # Interactive multi-step test scenarios
│   └── data/eval_cases.json            # 10 synthetic benchmark scenarios
├── docs/evaluation_results.json        # Saved live evaluation report
└── tests/test_healthcare_assistant.py  # Pytest suite (7 unit & end-to-end tests)
```
