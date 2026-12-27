# Banking Customer Support AI Agent

A multi-agent banking support assistant built with **LangGraph**, **OpenAI**, **SQLite** and **Streamlit**. It classifies each customer message, sends it to the right agent, and creates or looks up support tickets.

This is a personal learning project. All customers, tickets and test messages are synthetic, so do not enter real banking details.

## How It Works

```mermaid
flowchart LR
    M[Customer message] --> R[Redact sensitive numbers] --> C[Classifier Agent]
    C -->|positive feedback| P[Feedback Handler: thank the customer]
    C -->|negative feedback| N[Feedback Handler: create a ticket]
    C -->|query| Q[Query Handler: look up a ticket]
    N --> D[(support_tickets)]
    Q --> D
    P --> L[(Interaction and prompt logs)]
    N --> L
    Q --> L
```

| Agent | What it does | Reply |
| :--- | :--- | :--- |
| Classifier | Labels the message and records sentiment, confidence and a reason | None |
| Feedback Handler (positive) | Thanks the customer by name | "Thank you for your kind words, [CustomerName]! We're delighted to assist you." |
| Feedback Handler (negative) | Saves a ticket with a unique 6-digit number and status `Unresolved` | "We apologize for the inconvenience. A new ticket #[TicketNumber] has been generated, and our team will follow up shortly." |
| Query Handler | Finds the ticket number and reads its status | "Your ticket #[TicketNumber] is currently marked as: [Status]." |

- The LLM only classifies messages and writes one personal sentence in feedback replies. Ticket numbers and statuses always come from the code and the database.
- If OpenAI is unavailable, keyword rules and fixed sentences take over. If a ticket cannot be saved, the reply says so.
- Card, account and SSN-style numbers, PINs and passwords are redacted before a message is logged or sent to the LLM. This is pattern matching, so it will not catch every format.

## Quick Start

```bash
cd banking-support-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # optional: add OPENAI_API_KEY; without it the app uses keyword rules

streamlit run app.py
pytest
```

## Streamlit App

The app has no sign-in and uses your OpenAI key, so it only accepts connections from your own machine by default. Add authentication before you host it for others.

| Tab | Contents |
| :--- | :--- |
| Support chat | Chat, agent path, classification, database action, prompt traces and a helpfulness vote |
| Agent scenarios | Nine checks of agent behavior, including simulated LLM and database outages |
| Tickets | All tickets, with a control to change a ticket's status |
| History and logs | Past messages, agent success and failure rates, full traces and category corrections |
| Evaluation | Latest results, with a button to run the evaluation again |

Users can correct a wrong category. Once a reviewer approves the correction, it is added to the classifier's prompt as an example.

## Documents

- [`docs/BankingSupport_Writeup.pdf`](docs/BankingSupport_Writeup.pdf): project report
- [`docs/BankingSupport_Screenshots.pdf`](docs/BankingSupport_Screenshots.pdf): screenshots of every tab
- [`docs/BankingSupport_Source_Code.ipynb`](docs/BankingSupport_Source_Code.ipynb): the full source code with saved outputs, runnable without this repository

To rebuild them, install `requirements-docs.txt` and run `scripts/build_notebook.py` (needs `OPENAI_API_KEY`), `scripts/capture_screenshots.py` and `scripts/generate_writeup.py`, in that order.

## Evaluation

The test set has 60 synthetic, hand-labelled messages: 20 per category, including sarcasm, mixed sentiment and problems phrased as questions. The agents used `gpt-5.4-mini`, and `gpt-5.5` graded the replies from 1 to 5.

| Metric | LLM agents | Keyword rules |
| :--- | ---: | ---: |
| Classification accuracy | 100% | 65.0% |
| Accuracy on hard cases | 100% | 37.5% |
| Routing success | 100% | 65.0% |
| Replies matching the required format and database | 100% | 100% |
| Empathy of feedback replies | 5.00 | 3.45 |
| Clarity of query replies | 4.95 | 4.85 |
| Replies with an unsupported claim | 1 | 5 |

Routing succeeds when a message reaches the right agent and that agent takes the right action. In one LLM run, the personal sentence was replaced with the fixed one.

**Limits:** the test set is small and was written alongside the prompts. The query replies and the judge's instructions were also revised after earlier runs on the same messages. Treat the scores as a regression check, not as an estimate of accuracy on real customer messages.

Full results are in [`docs/evaluation_results.json`](docs/evaluation_results.json). To reproduce them:

```bash
python -m banking_support.evaluation            # LLM agents and keyword rules
python -m banking_support.evaluation --offline  # keyword rules only, no API key
```

## Project Structure

```text
banking-support-agent/
├── app.py                      # Streamlit app
├── banking_support/
│   ├── agents.py               # Classifier, Feedback Handler and Query Handler
│   ├── graph.py                # LangGraph workflow and routing
│   ├── database.py             # Tickets, logs and user feedback (SQLite)
│   ├── llm.py                  # OpenAI client with structured outputs
│   ├── rules.py                # Keyword classifier used without an LLM
│   ├── text_utils.py           # Redaction and ticket number extraction
│   ├── evaluation.py           # Metrics and LLM judge
│   ├── scenarios.py            # Agent checks shown in the app
│   ├── models.py               # Pydantic models
│   ├── config.py               # Settings
│   └── data/eval_cases.json    # Synthetic test set
├── docs/                       # Report, screenshots, notebook and evaluation results
├── scripts/                    # Build the documents above
└── tests/test_banking_support.py
```
