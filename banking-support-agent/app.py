"""Streamlit dashboard for the banking customer support assistant."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from banking_support.config import PROJECT_ROOT, get_settings
from banking_support.database import SupportDatabase
from banking_support.evaluation import PUBLISHED_RESULTS_PATH, run_evaluation
from banking_support.graph import SupportWorkflow
from banking_support.llm import OpenAILLM, build_judge, build_llm
from banking_support.models import AGENT_NAMES, LABEL_NAMES, LABELS, TICKET_STATUSES
from banking_support.scenarios import SCENARIOS, run_scenario

LATEST_RESULTS_PATH = PROJECT_ROOT / "runtime" / "evaluation_results.json"
OUTCOME_NAMES = {
    "thanked": "Thanked the customer",
    "ticket_created": "Ticket created",
    "ticket_creation_failed": "Ticket creation failed",
    "status_returned": "Ticket status returned",
    "ticket_not_found": "Ticket not found",
    "ticket_number_needed": "Asked for a ticket number",
    "unsupported_question": "Referred to the support team",
    "lookup_failed": "Ticket lookup failed",
}
STATUS_NAMES = {"ok": "OK", "degraded": "Used a fallback", "failed": "Failed"}
EXAMPLES = {
    "Say thanks": "Thanks for sorting out my net banking login issue.",
    "Report a problem": "My debit card replacement still hasn't arrived.",
    "Check a ticket": "Could you check the status of ticket 650932?",
}

st.set_page_config(page_title="Banking Support Assistant", page_icon=":material/support_agent:", layout="wide")


@st.cache_resource
def get_db(path: Path) -> SupportDatabase:
    return SupportDatabase(path)


@st.cache_resource
def get_llm() -> OpenAILLM | None:
    return build_llm(get_settings())


def plain(text: str) -> str:
    """Escape Markdown so customer text is shown exactly as written."""
    text = re.sub(r"([\\`*_{}\[\]<>#$~|:])", r"\\\1", text)
    # List and heading markers such as "1.", "-" and "===" only count at the start of a line.
    return re.sub(r"^([ \t]*\d*)([.)+=-])", r"\1\\\2", text, flags=re.MULTILINE)


def percent(value: float) -> str:
    return f"{value:.0%}" if value in (0, 1) else f"{value:.1%}"


def show_steps(steps: list[dict[str, Any]]) -> None:
    for step in steps:
        title = f"{AGENT_NAMES[step['agent']]}: {step['action']} · {STATUS_NAMES[step['status']]}"
        with st.expander(title, expanded=step["status"] != "ok"):
            details = [f"{step['latency_ms']:.0f} ms"]
            if step["model"]:
                details = [step["model"], f"{step['tokens']} tokens", *details]
            st.caption(" · ".join(details))
            if step["error"]:
                st.warning(plain(step["error"]))
            if step["prompt"]:
                st.markdown("**Input**")
                st.code(step["prompt"], language=None, wrap_lines=True)
            if step["output"]:
                st.markdown("**Output**")
                st.code(step["output"], language=None, wrap_lines=True)


def show_feedback_form(db: SupportDatabase, interaction_id: int, label: str) -> None:
    st.markdown("**Was this reply helpful?**")
    vote = st.feedback("thumbs", key=f"vote_{interaction_id}")
    if vote == 1:
        db.save_feedback(interaction_id, helpful=True)
        st.caption("Feedback saved.")
    elif vote == 0:
        corrected = st.selectbox(
            "Which category was right?", LABELS, index=LABELS.index(label),
            format_func=LABEL_NAMES.get, key=f"label_{interaction_id}",
        )
        if st.button("Save feedback", key=f"save_{interaction_id}"):
            db.save_feedback(interaction_id, helpful=False, corrected_label=corrected)
            st.caption("Feedback saved. Category corrections can be approved in History and logs.")


def chat_tab(db: SupportDatabase, workflow: SupportWorkflow, customer_name: str) -> None:
    history = st.session_state.setdefault("history", [])
    chat, details = st.columns([3, 2], gap="large")

    with chat:
        prompt = None
        for column, (label, text) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
            if column.button(label, width="stretch"):
                prompt = text
        messages = st.container(height=430)
        prompt = st.chat_input("Write a message as the customer", max_chars=1000) or prompt
        if prompt and prompt.strip():
            with messages, st.spinner("Routing the message…"):
                history.append(workflow.invoke(prompt, customer_name))
        with messages:
            if not history:
                st.caption("Send a message or pick an example to see how the agents handle it.")
            for item in history:
                st.chat_message("user").markdown(plain(item.message))
                st.chat_message("assistant").markdown(plain(item.response))

    with details:
        st.subheader("How the last message was handled")
        if not history:
            st.caption("The classification, agent path and database action appear here.")
            return
        last = history[-1]
        st.markdown(f"**Agent path:** {last.path_text}")
        left, right = st.columns(2)
        left.metric("Classification", LABEL_NAMES[last.classification.label].removesuffix(" feedback"))
        right.metric("Confidence", percent(last.classification.confidence))
        st.markdown(f"**Reason:** {plain(last.classification.reason)}")
        st.markdown(f"**Result:** {OUTCOME_NAMES[last.outcome]}")
        for step in last.steps:
            if step.mode == "database":
                st.markdown(f"**Database:** {plain(step.output or step.error)}")
        if last.status != "ok":
            st.warning("A step failed or used a fallback. Open the steps below for details.")
        show_steps([step.model_dump() for step in last.steps])
        if last.interaction_id:
            show_feedback_form(db, last.interaction_id, last.classification.label)


def scenarios_tab(db: SupportDatabase, llm: OpenAILLM | None, customer_name: str) -> None:
    st.markdown(
        "Each scenario checks one agent's behavior, including two simulated outages. "
        "Runs are logged, and complaint scenarios add tickets to the demo database."
    )
    options = ["All scenarios", *[s.name for s in SCENARIOS]]
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    choice = left.selectbox("Scenario", options)
    if right.button("Run", type="primary", width="stretch", key="run_scenarios"):
        chosen = [s for s in SCENARIOS if choice in ("All scenarios", s.name)]
        rows = []
        progress = st.progress(0.0, "Running scenarios…")
        for index, scenario in enumerate(chosen, 1):
            result, passed = run_scenario(scenario, db, llm, customer_name)
            rows.append({
                "Scenario": scenario.name,
                "Passed": passed,
                "Message": scenario.message,
                "Agent path": result.path_text,
                "Result": OUTCOME_NAMES[result.outcome],
                "Status": STATUS_NAMES[result.status],
                "Response": result.response,
            })
            progress.progress(index / len(chosen), "Running scenarios…")
        progress.empty()
        st.session_state.scenario_rows = rows

    rows = st.session_state.get("scenario_rows")
    if rows:
        st.markdown(f"**{sum(r['Passed'] for r in rows)} of {len(rows)} scenarios behaved as expected.**")
        st.dataframe(rows, hide_index=True, row_height=60)


def tickets_tab(db: SupportDatabase) -> None:
    tickets = db.list_tickets()
    for column, status in zip(st.columns(len(TICKET_STATUSES)), TICKET_STATUSES):
        column.metric(status, sum(t["status"] == status for t in tickets))
    st.dataframe(
        tickets, hide_index=True,
        column_config={
            "ticket_number": "Ticket", "customer_name": "Customer", "issue": "Issue", "status": "Status",
            "created_at": st.column_config.DatetimeColumn("Created (UTC)", format="YYYY-MM-DD HH:mm"),
            "updated_at": st.column_config.DatetimeColumn("Updated (UTC)", format="YYYY-MM-DD HH:mm"),
        },
    )
    st.subheader("Update a ticket")
    number_col, status_col, button_col = st.columns([2, 2, 1], vertical_alignment="bottom")
    current = {t["ticket_number"]: t["status"] for t in tickets}
    number = number_col.selectbox("Ticket", list(current), format_func=lambda n: f"{n} ({current[n]})")
    status = status_col.selectbox("New status", TICKET_STATUSES)
    if button_col.button("Update", type="primary", width="stretch"):
        db.update_ticket_status(number, status)
        st.toast(f"Ticket {number} is now {status}.")
        st.rerun()


def save_approval(db: SupportDatabase, interaction_id: int, corrected_label: str, key: str) -> None:
    db.set_correction_approved(interaction_id, corrected_label, st.session_state[key])


def logs_tab(db: SupportDatabase) -> None:
    interactions = db.list_interactions()
    if not interactions:
        st.info("No messages have been logged yet. Send one in Support chat.")
        return

    created = [i for i in interactions if i["outcome"] == "ticket_created"]
    votes = [i["helpful"] for i in interactions if i["helpful"] is not None]
    metrics = st.columns(4)
    metrics[0].metric("Messages", len(interactions))
    metrics[1].metric("Completed without errors", percent(
        sum(i["status"] == "ok" for i in interactions) / len(interactions)
    ))
    metrics[2].metric("Tickets created", len(created))
    metrics[3].metric("Helpful votes", f"{sum(votes)} of {len(votes)}")

    st.subheader("Agent success and failure")
    st.dataframe(
        [{**row, "agent": AGENT_NAMES[row["agent"]], "success_rate": row["success_rate"] * 100}
         for row in db.agent_stats()],
        hide_index=True,
        column_config={
            "agent": "Agent", "runs": "Runs", "ok": "OK", "degraded": "Used a fallback", "failed": "Failed",
            "success_rate": st.column_config.NumberColumn("Success rate", format="%.0f%%"),
            "avg_latency_ms": st.column_config.NumberColumn("Average time (ms)", format="%.0f"),
            "tokens": "Tokens",
        },
    )

    st.subheader("Message history")
    filters = st.columns(3)
    label = filters[0].selectbox("Classification", ["All", *LABELS], format_func=lambda v: LABEL_NAMES.get(v, v))
    status = filters[1].selectbox("Status", ["All", *STATUS_NAMES], format_func=lambda v: STATUS_NAMES.get(v, v))
    ticket = filters[2].text_input("Ticket number")
    shown = [
        i for i in interactions
        if label in ("All", i["label"]) and status in ("All", i["status"]) and ticket.strip() in i["ticket_numbers"]
    ]
    if not shown:
        st.info("No messages match these filters.")
    else:
        event = st.dataframe(
            pd.DataFrame({
                "ID": [i["id"] for i in shown],
                "Time (UTC)": pd.to_datetime([i["created_at"] for i in shown]).strftime("%Y-%m-%d %H:%M"),
                "Source": [i["source"].title() for i in shown],
                "Customer": [i["customer_name"] for i in shown],
                "Message": [i["message"] for i in shown],
                "Classification": [LABEL_NAMES[i["label"]] for i in shown],
                "Result": [OUTCOME_NAMES[i["outcome"]] for i in shown],
                "Tickets": [i["ticket_numbers"] for i in shown],
                "Status": [STATUS_NAMES[i["status"]] for i in shown],
                "Time taken (ms)": [round(i["latency_ms"]) for i in shown],
            }),
            hide_index=True, height=300, on_select="rerun", selection_mode="single-row",
            key=f"history_{label}_{status}_{ticket}",
        )
        picked = event.selection.rows
        item = shown[picked[0]] if picked and picked[0] < len(shown) else shown[0]
        st.subheader(f"Trace for message {item['id']}")
        st.caption("Select a row above to see its trace. The newest match is shown by default.")
        st.markdown(f"**Message:** {plain(item['message'])}")
        st.markdown(f"**Agent path:** {item['path']}")
        st.markdown(f"**Response:** {plain(item['response'])}")
        show_steps(db.get_steps(item["id"]))

    corrections = db.list_corrections()
    st.subheader("Category corrections")
    st.caption("Approved corrections are added to the classifier's prompt as examples (the latest 8 are used).")
    if not corrections:
        st.markdown("No corrections yet.")
    for row in corrections:
        # The database is the source of truth, so other sessions' approvals are shown, not overwritten.
        key = f"approve_{row['interaction_id']}_{row['corrected_label']}"
        st.session_state[key] = bool(row["approved"])
        st.checkbox(
            f"{plain(row['message'])} · {LABEL_NAMES[row['predicted_label']]} → "
            f"{LABEL_NAMES[row['corrected_label']]}",
            key=key, on_change=save_approval, args=(db, row["interaction_id"], row["corrected_label"], key),
        )


def show_evaluation(results: dict[str, Any]) -> None:
    runs = {name: results[name] for name in ("llm", "rules") if name in results}
    names = {"llm": "LLM agents", "rules": "Keyword rules (baseline)"}
    st.dataframe(
        [
            {
                "Run": names[name],
                "Model": run["agent_model"],
                "Cases": run["summary"]["cases"],
                "Classification accuracy": percent(run["summary"]["classification_accuracy"]),
                "Clear cases": percent(run["summary"]["accuracy_by_difficulty"]["clear"]),
                "Hard cases": percent(run["summary"]["accuracy_by_difficulty"]["hard"]),
                "Routing success": percent(run["summary"]["routing_success_rate"]),
                "Response checks passed": percent(run["summary"]["response_check_pass_rate"]),
            }
            for name, run in runs.items()
        ],
        hide_index=True,
    )

    judged = {name: run for name, run in runs.items() if (run["summary"]["judge"] or {}).get("scored")}
    if judged:
        st.subheader("Response quality")
        st.caption(
            f"Average scores from 1 to 5, graded by {next(iter(judged.values()))['judge_model']}. "
            "An unsupported claim is a statement that is not in the message or the ticket database."
        )
        st.dataframe(
            [
                {
                    "Run": names[name],
                    "Replies scored": quality["scored"],
                    "Empathy (feedback replies)": quality["empathy_feedback"],
                    "Clarity (query replies)": quality["clarity_queries"],
                    "Relevance (all replies)": quality["relevance_all"],
                    "Unsupported claims": quality["unsupported_claims"],
                    "Scoring errors": quality["errors"],
                }
                for name, quality in ((n, r["summary"]["judge"]) for n, r in judged.items())
            ],
            hide_index=True,
        )

    chosen = st.radio("Details for", list(runs), format_func=names.get, horizontal=True)
    run = runs[chosen]
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Confusion matrix** (rows are the correct category)")
        matrix = pd.DataFrame(run["summary"]["confusion"]).T.rename(index=LABEL_NAMES, columns=LABEL_NAMES)
        st.dataframe(matrix)
    with right:
        st.markdown("**Scores by category**")
        scores = pd.DataFrame(run["summary"]["per_class"]).T.rename(index=LABEL_NAMES)
        scores["cases"] = scores["cases"].astype(int)
        st.dataframe(scores.rename(columns=str.capitalize).rename(columns={"F1": "F1 score"}))

    only_failures = st.toggle("Show only failed cases", value=False)
    rows = [
        {
            "ID": r["id"], "Message": r["message"], "Difficulty": r["difficulty"].title(),
            "Expected": LABEL_NAMES[r["expected_label"]], "Predicted": LABEL_NAMES[r["predicted_label"]],
            "Routed correctly": r["routing_success"], "Response": r["response"],
            "Empathy": (r["judge"] or {}).get("empathy"), "Clarity": (r["judge"] or {}).get("clarity"),
            "Relevance": (r["judge"] or {}).get("relevance"), "Judge comment": (r["judge"] or {}).get("comment"),
        }
        for r in run["rows"]
        if not only_failures or not r["routing_success"] or r["response_problems"]
    ]
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.markdown("No failed cases in this run.")


def evaluation_tab(llm: OpenAILLM | None) -> None:
    st.markdown(
        "The test set has 60 synthetic, hand-labelled messages. A case is routed successfully when it reaches "
        "the right agent and that agent takes the right action. Response checks compare each reply with the "
        "required format and the ticket database."
    )
    label = "Run evaluation with the LLM" if llm else "Run evaluation offline"
    help_text = "Makes about 220 OpenAI calls on your API key." if llm else None
    if st.button(label, help=help_text):
        progress = st.progress(0.0, "Evaluating…")
        judge = build_judge(get_settings()) if llm else None
        results = {"rules": run_evaluation(None, judge)}
        if llm:
            results["llm"] = run_evaluation(
                llm, judge, on_progress=lambda done, total: progress.progress(done / total, f"{done} of {total}")
            )
        progress.empty()
        LATEST_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        LATEST_RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    path = LATEST_RESULTS_PATH if LATEST_RESULTS_PATH.exists() else PUBLISHED_RESULTS_PATH
    if not path.exists():
        st.info("No evaluation results yet.")
        return
    results = json.loads(path.read_text(encoding="utf-8"))
    st.caption(f"Results from {results['rules']['created_at'][:16].replace('T', ' ')} UTC")
    show_evaluation(results)


def main() -> None:
    settings = get_settings()
    db = get_db(settings.db_path)

    with st.sidebar:
        st.header("Settings")
        customer_name = st.text_input("Customer name", value="Asha", max_chars=60)
        use_llm = st.toggle(
            "Use OpenAI", value=settings.has_openai, disabled=not settings.has_openai,
            help="When off, keyword rules and fixed templates are used.",
        )
        if use_llm:
            st.caption(f"Agents use {settings.openai_model}.")
        elif settings.has_openai:
            st.caption("Offline mode: keyword rules and fixed templates.")
        else:
            st.caption("Offline mode. Add OPENAI_API_KEY to .env to use the LLM.")
        if st.button("Clear chat", width="stretch"):
            st.session_state.history = []
        st.caption("Demo only. All customers and tickets are synthetic, so do not enter real banking details.")

    llm = get_llm() if use_llm else None
    st.title("Banking Support Assistant")
    chat, scenarios, tickets, logs, evaluation = st.tabs(
        ["Support chat", "Agent scenarios", "Tickets", "History and logs", "Evaluation"]
    )
    with chat:
        chat_tab(db, SupportWorkflow(db, llm), customer_name)
    with scenarios:
        scenarios_tab(db, llm, customer_name)
    with tickets:
        tickets_tab(db)
    with logs:
        logs_tab(db)
    with evaluation:
        evaluation_tab(llm)


main()
