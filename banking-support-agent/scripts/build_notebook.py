"""Build and run docs/BankingSupport_Source_Code.ipynb, and save its evaluation results.

Needs OPENAI_API_KEY. The notebook runs in an empty temporary folder, so it cannot depend on this repo.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "docs" / "BankingSupport_Source_Code.ipynb"
RESULTS = ROOT / "docs" / "evaluation_results.json"

INTRO = """
# Banking Customer Support AI Agent using Multi-Agent Architecture
**Course-End Project 3: complete source code notebook**

This notebook contains the whole project. Each code cell in sections 2 to 4 writes one source file, and the
later sections import and run those files.

1. Setup
2. Settings, data models and support database
3. Agents and LangGraph workflow
4. Test scenarios, evaluation and Streamlit app
5. Sample use cases from the problem statement
6. Ticket updates, redaction and the user feedback loop
7. Scenario tests for each agent, including simulated outages
8. Logs and prompt traces
9. Evaluation
10. Automated tests
11. Running the Streamlit app

All customers, tickets and test messages are **synthetic**. No API key is stored in this notebook. Set
`OPENAI_API_KEY` in your environment to use the LLM agents. Without it, the notebook still runs, using keyword
rules and fixed templates.
"""

SETUP = """
# Uncomment to install the dependencies:
# %pip install -q langgraph langchain-core langchain-openai streamlit pandas pydantic pydantic-settings pytest

import os
import sys
from pathlib import Path

project = Path("banking_support_project")
for folder in ("banking_support/data", "tests", "docs", ".streamlit"):
    (project / folder).mkdir(parents=True, exist_ok=True)
os.chdir(project)
sys.path.insert(0, os.getcwd())
print("OpenAI key set:", bool(os.getenv("OPENAI_API_KEY")))
"""

SOURCES = [
    ("## 2. Settings, data models and support database", [
        ("banking_support/config.py", "Settings from environment variables"),
        ("banking_support/models.py", "Labels, structured outputs and trace models"),
        ("banking_support/database.py", "SQLite tables: `support_tickets`, interactions, agent steps and user feedback"),
    ]),
    ("## 3. Agents and LangGraph workflow", [
        ("banking_support/llm.py", "OpenAI client with structured outputs"),
        ("banking_support/text_utils.py", "Redaction and ticket number extraction"),
        ("banking_support/rules.py", "Keyword classifier used without an LLM"),
        ("banking_support/agents.py", "Classifier, Feedback Handler and Query Handler agents"),
        ("banking_support/graph.py", "LangGraph workflow and routing"),
    ]),
    ("## 4. Test scenarios, evaluation and Streamlit app", [
        ("banking_support/scenarios.py", "Scenarios for each agent"),
        ("banking_support/data/eval_cases.json", "Synthetic, hand-labelled test messages"),
        ("banking_support/evaluation.py", "Metrics and LLM judge"),
        (".streamlit/config.toml", "Streamlit settings"),
        ("app.py", "Streamlit dashboard"),
        ("tests/test_banking_support.py", "Automated tests"),
    ]),
]

DEMOS = [
    ("""## 5. Sample use cases from the problem statement

The compiled graph, followed by the three examples from the brief.""", """
from banking_support.config import get_settings
from banking_support.database import SupportDatabase
from banking_support.graph import SupportWorkflow
from banking_support.llm import build_judge, build_llm

settings = get_settings()
llm = build_llm(settings)
db = SupportDatabase("runtime/notebook.db")
workflow = SupportWorkflow(db, llm)
print("Classifier:", llm.model if llm else "keyword rules (offline)")
print(workflow.graph.get_graph().draw_mermaid())
"""),
    ("", """
def show(result):
    label = result.classification
    print(f"User:     {result.message}")
    print(f"Label:    {label.label} (sentiment: {label.sentiment}, confidence: {label.confidence:.2f})")
    print(f"Path:     {result.path_text}")
    print(f"Outcome:  {result.outcome}")
    print(f"Response: {result.response}\\n")
    return result

show(workflow.invoke("Thanks for sorting out my net banking login issue.", "Asha"))
complaint = show(workflow.invoke("My debit card replacement still hasn't arrived.", "Asha"))
query = show(workflow.invoke("Could you check the status of ticket 650932?", "Asha"))
"""),
    ("""## 6. Ticket updates, redaction and the user feedback loop

### 6.1 The new ticket is stored, and later queries read its current status""", """
import pandas as pd

pd.set_option("display.max_colwidth", 90)
number = complaint.ticket_numbers[0]
print(db.get_ticket(number), "\\n")
db.update_ticket_status(number, "In Progress")
show(workflow.invoke(f"What is happening with ticket {number}?", "Asha"))
pd.DataFrame(db.list_tickets())
"""),
    ("""### 6.2 Sensitive values are removed before logging and LLM calls

The card number and password below are made up. Redaction uses patterns, so it does not catch every format.""", """
from banking_support.text_utils import redact

print(redact("My card 4111 1111 1111 1111 was declined and my password is Hunter2"))
"""),
    ("""### 6.3 Approved corrections become classifier examples

The keyword rules misread this praise as a query, so the user corrects it. Once a reviewer approves the
correction, it is added to the LLM classifier's prompt.""", """
note = show(SupportWorkflow(db).invoke(
    "Your support team was patient and explained my mortgage options clearly.", "Asha"))
db.save_feedback(note.interaction_id, helpful=False, corrected_label="positive_feedback")
print("Before approval:", db.approved_examples())
db.set_correction_approved(note.interaction_id, "positive_feedback", True)
print("After approval: ", db.approved_examples())
"""),
    ("""## 7. Scenario tests for each agent, including simulated outages""", """
from banking_support.scenarios import SCENARIOS, run_scenario

rows = []
for scenario in SCENARIOS:
    result, passed = run_scenario(scenario, db, llm, "Asha")
    rows.append({"Scenario": scenario.name, "Path": result.path_text, "Outcome": result.outcome,
                 "Run status": result.status, "As expected": passed, "Response": result.response})
pd.DataFrame(rows)
"""),
    ("""## 8. Logs and prompt traces

Every agent step is logged with its prompt, output, model, tokens, latency and status.""", """
for step in db.get_steps(complaint.interaction_id):
    print(f"--- {step['agent']}: {step['action']} [{step['mode']}, {step['status']}, {step['latency_ms']} ms]")
    print(step["prompt"], "\\n=>", step["output"], "\\n")
"""),
    ("Success and failure rate for each agent. The failures come from the simulated outages in section 7.", """
pd.DataFrame(db.agent_stats())
"""),
    ("""## 9. Evaluation

Every test message runs through the workflow in a temporary database. A second model grades each reply from 1 to 5.

**Limits:** the test set is small and was written alongside the prompts. The query replies and the judge's
instructions were also revised after earlier runs on the same messages. These scores are a regression check, not an
estimate of accuracy on real customer messages.""", """
import json

from banking_support.evaluation import run_evaluation

judge = build_judge(settings)
evaluation = {"rules": run_evaluation(None, judge)}
if llm:
    evaluation["llm"] = run_evaluation(llm, judge)
Path("docs/evaluation_results.json").write_text(
    json.dumps(evaluation, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8"
)

metrics = ["cases", "classification_accuracy", "routing_success_rate", "response_check_pass_rate",
           "degraded_runs", "avg_latency_ms"]
pd.DataFrame({
    run["agent_model"]: {
        **{name: run["summary"][name] for name in metrics},
        **{f"accuracy_{name}_cases": value for name, value in run["summary"]["accuracy_by_difficulty"].items()},
        **(run["summary"]["judge"] or {}),
    }
    for run in evaluation.values()
})
"""),
    ("Precision, recall and F1 for each category, then the confusion matrix (rows are the correct labels).", """
for run in evaluation.values():
    print(run["agent_model"])
    display(pd.DataFrame(run["summary"]["per_class"]).T)
    display(pd.DataFrame(run["summary"]["confusion"]).T)
"""),
    ("Cases that were misrouted.", """
pd.DataFrame([
    {"Run": run["agent_model"], "ID": row["id"], "Message": row["message"],
     "Expected": row["expected_label"], "Predicted": row["predicted_label"]}
    for run in evaluation.values() for row in run["rows"] if not row["routing_success"]
])
"""),
    ("""## 10. Automated tests""", """
!{sys.executable} -m pytest -q --color=no -p no:cacheprovider
"""),
]

OUTRO = """
## 11. Running the Streamlit app

From the `banking_support_project` folder that this notebook created:

```bash
streamlit run app.py
```

The dashboard has five tabs: Support chat, Agent scenarios, Tickets, History and logs, and Evaluation.
"""


def build_notebook() -> nbformat.NotebookNode:
    markdown, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [markdown(INTRO.strip()), markdown("## 1. Setup"), code(SETUP.strip())]
    for heading, files in SOURCES:
        cells.append(markdown(heading))
        for path, description in files:
            source = (ROOT / path).read_text(encoding="utf-8").rstrip("\n")
            cells += [markdown(f"**`{path}`**: {description}"), code(f"%%writefile {path}\n{source}")]
    for text, source in DEMOS:
        if text:
            cells.append(markdown(text))
        cells.append(code(source.strip()))
    cells.append(markdown(OUTRO.strip()))
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return notebook


def main() -> None:
    notebook = build_notebook()
    with tempfile.TemporaryDirectory() as folder:
        NotebookClient(
            notebook, timeout=900, kernel_name="python3", resources={"metadata": {"path": folder}}
        ).execute()
        shutil.copy(Path(folder) / "banking_support_project" / "docs" / RESULTS.name, RESULTS)
    nbformat.write(notebook, OUTPUT)
    print(f"Saved {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
