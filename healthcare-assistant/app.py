from __future__ import annotations

import json
import uuid
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from healthcare_assistant.config import PROJECT_ROOT, get_settings
from healthcare_assistant.evaluation import (
    DEFAULT_RESULTS_PATH,
    RUNTIME_RESULTS_PATH,
    run_evaluation,
)
from healthcare_assistant.graph import HealthcareAssistantOrchestrator
from healthcare_assistant.models import AssistantResponse
from healthcare_assistant.scenarios import INTERACTIVE_SCENARIOS


st.set_page_config(
    page_title="Agentic Healthcare Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_orchestrator(enable_live_web: bool = True) -> HealthcareAssistantOrchestrator:
    settings = get_settings()
    return HealthcareAssistantOrchestrator(
        settings=settings,
        enable_live_web=enable_live_web,
    )


def _init_session_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"ui-{uuid.uuid4().hex[:8]}"
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None
    if "eval_results" not in st.session_state:
        results_path = (
            RUNTIME_RESULTS_PATH
            if RUNTIME_RESULTS_PATH.exists()
            else DEFAULT_RESULTS_PATH
        )
        if results_path.exists():
            try:
                st.session_state.eval_results = json.loads(
                    results_path.read_text(encoding="utf-8")
                )
            except Exception:
                st.session_state.eval_results = None
        else:
            st.session_state.eval_results = None


def _render_response_details(resp: AssistantResponse) -> None:
    with st.expander("Planning breakdown, tool traces & medical citations", expanded=False):
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**1. Goal Decomposition (Planner)**")
            st.caption(f"Intent: `{resp.plan.intent_summary}` | Mode: `{resp.mode}` | {resp.total_latency_ms} ms")
            for sg in resp.plan.sub_goals:
                st.markdown(
                    f"- **Step {sg.step_number}** `{sg.action}` via `{sg.tool_name}` — {sg.description}"
                )
        with c2:
            st.markdown("**2. Tool Execution Trace**")
            if resp.tool_traces:
                trace_df = pd.DataFrame(
                    [
                        {
                            "Step": t.step_number,
                            "Tool": t.tool_name,
                            "Action": t.action,
                            "Status": t.status,
                            "Latency (ms)": t.latency_ms,
                            "Output": t.output_summary or t.error or "",
                        }
                        for t in resp.tool_traces
                    ]
                )
                st.dataframe(trace_df, use_container_width=True, hide_index=True)
            else:
                st.info("No tools were invoked for this turn.")

        if resp.rag_result and resp.rag_result.citations:
            st.markdown("**3. Retrieved Medical Sources (MedlinePlus & WHO)**")
            for cit in resp.rag_result.citations:
                st.markdown(
                    f"- [{cit.title}]({cit.url}) — *{cit.source}* (FAISS score: `{cit.score}`)\n  > {cit.snippet}"
                )

        if resp.memory_context:
            st.markdown("**4. Patient Memory Context Retrieved**")
            for m in resp.memory_context[:4]:
                st.caption(m[:350])


def main() -> None:
    _init_session_state()

    with st.sidebar:
        st.title("Healthcare Assistant")
        st.caption("Agentic Medical Task Automation (Synthetic Data Only)")
        live_web = st.toggle("Enable live MedlinePlus NIH API", value=True)
        orch = get_orchestrator(enable_live_web=live_web)

        mode_label = (
            f"Live OpenAI (`{orch.settings.openai_model}`)"
            if orch.llm.is_live
            else "Offline Rule-Based Mode"
        )
        st.info(f"**Engine:** {mode_label}\n\n**FAISS Indexes:** {orch.memory.vector_store.count} patient summaries, {orch.rag.vector_store.count} clinical docs")

        patients = orch.db.list_patients()
        patient_options = {"Auto-detect from message": None}
        for p in patients:
            patient_options[f"{p.full_name} ({p.patient_id}, {p.relationship_tag})"] = p.patient_id
        selected_label = st.selectbox("Active Patient Context", list(patient_options.keys()))
        active_patient_id = patient_options[selected_label]

        if st.button("Clear chat history", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.session_id = f"ui-{uuid.uuid4().hex[:8]}"
            st.rerun()

        st.divider()
        st.warning(
            "**Synthetic Data & Disclaimer:** All patients, records, and doctor schedules are "
            "synthetic. Medical summaries are educational only and do not constitute clinical advice."
        )

    st.markdown("## Agentic Healthcare Assistant for Medical Task Automation")
    st.caption(
        "Autonomous LangGraph coordination across EHR medical records, Doctor Schedule API, "
        "FAISS patient memory, and MedlinePlus/WHO RAG."
    )

    tabs = st.tabs(
        [
            "Assistant Chat",
            "Patient View (EHR)",
            "Doctor View & Appointments",
            "Medical Knowledge (RAG)",
            "Memory & Logs",
            "Evaluation & LLMOps",
        ]
    )

    # ---------------- TAB 1: ASSISTANT CHAT ----------------
    with tabs[0]:
        st.markdown("#### Quick-Test Multi-Step Scenarios")
        cols = st.columns(len(INTERACTIVE_SCENARIOS))
        for idx, scen in enumerate(INTERACTIVE_SCENARIOS):
            with cols[idx]:
                if st.button(
                    scen["title"],
                    key=f"scen_btn_{idx}",
                    help=scen["description"],
                    use_container_width=True,
                ):
                    st.session_state.pending_query = scen["query"]

        st.divider()
        for entry in st.session_state.chat_history:
            with st.chat_message("user"):
                st.markdown(entry["query"])
            with st.chat_message("assistant"):
                st.markdown(entry["response"].final_answer)
                _render_response_details(entry["response"])

        typed_query = st.chat_input(
            "Ask to book a specialist, review/update patient records, or search latest treatments..."
        )
        query_to_run = st.session_state.pending_query or typed_query
        if query_to_run:
            st.session_state.pending_query = None
            with st.chat_message("user"):
                st.markdown(query_to_run)
            with st.chat_message("assistant"):
                with st.spinner("Planning sub-goals and executing healthcare tools..."):
                    resp = orch.run(
                        user_query=query_to_run,
                        session_id=st.session_state.session_id,
                        active_patient_id=active_patient_id,
                    )
                st.markdown(resp.final_answer)
                _render_response_details(resp)
            st.session_state.chat_history.append({"query": query_to_run, "response": resp})

    # ---------------- TAB 2: PATIENT VIEW ----------------
    with tabs[1]:
        patients = orch.db.list_patients()
        pat_map = {f"{p.full_name} — {p.patient_id} ({p.primary_condition})": p for p in patients}
        chosen_pat_label = st.selectbox("Select Patient", list(pat_map.keys()), key="pat_view_sel")
        pat = pat_map[chosen_pat_label]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Age / Sex", f"{pat.age} / {pat.sex}")
        m2.metric("Relationship", pat.relationship_tag.title())
        m3.metric("Blood Type", pat.blood_type)
        m4.metric("Documented Allergies", str(len(pat.allergies)))

        records = orch.db.get_medical_records(pat.patient_id)
        alerts = [r for r in records if r.is_alert]
        if alerts or pat.allergies:
            alert_lines = [f"**{a.title}:** {a.details}" for a in alerts]
            if pat.allergies:
                alert_lines.append(f"**Allergies:** {', '.join(pat.allergies)}")
            st.error("\n\n".join(alert_lines))

        col_hist, col_form = st.columns([3, 2])
        with col_hist:
            st.markdown("#### LLM Medical History Summary")
            if st.button("Generate / Refresh Clinical Summary", key="gen_hist_btn"):
                mem_ctx = orch.memory.retrieve_context(pat.patient_id, pat.primary_condition, top_k=2)
                summary_text, _ = orch.tools.retrieve_medical_history(pat, mem_ctx)
                st.session_state[f"hist_summary_{pat.patient_id}"] = summary_text
            if f"hist_summary_{pat.patient_id}" in st.session_state:
                st.markdown(st.session_state[f"hist_summary_{pat.patient_id}"])
            else:
                st.markdown(orch.memory.build_patient_summary_text(pat, records))

            st.markdown("#### Structured & Unstructured EHR Records")
            rec_df = pd.DataFrame(
                [
                    {
                        "ID": r.record_id,
                        "Type": r.record_type,
                        "Title": r.title,
                        "Details": r.details,
                        "Alert": "YES" if r.is_alert else "",
                        "Recorded By": r.recorded_by,
                        "Updated": r.updated_at,
                    }
                    for r in records
                ]
            )
            st.dataframe(rec_df, use_container_width=True, hide_index=True)

        with col_form:
            st.markdown("#### Attendant: Add Medical Record")
            with st.form("add_ehr_form", clear_on_submit=True):
                r_type = st.selectbox(
                    "Record Type",
                    ["note", "diagnosis", "medication", "lab", "allergy", "alert"],
                )
                r_title = st.text_input("Title", placeholder="e.g., Repeat Renal Panel")
                r_details = st.text_area(
                    "Clinical Details (structured or unstructured)",
                    placeholder="e.g., eGFR 38 mL/min, Potassium 4.9 mEq/L, stable BP 126/78.",
                )
                r_alert = st.checkbox("Flag as Clinical Alert")
                r_by = st.text_input("Recorded By", value="Clinic Attendant")
                submitted = st.form_submit_button("Save Record & Refresh FAISS")
                if submitted:
                    if not r_title.strip() or not r_details.strip():
                        st.warning("Please enter both a title and clinical details.")
                    else:
                        orch.tools.update_medical_record(
                            patient=pat,
                            record_type=r_type,
                            title=r_title,
                            details=r_details,
                            is_alert=r_alert,
                            recorded_by=r_by,
                        )
                        st.success("Record saved to EHR and FAISS patient memory refreshed.")
                        st.rerun()

            st.markdown("#### Patient Appointments")
            pat_appts = orch.db.list_appointments(patient_id=pat.patient_id)
            if pat_appts:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "ID": a.appointment_id,
                                "Doctor": a.doctor_name,
                                "Specialty": a.specialty,
                                "Date": a.slot_date,
                                "Time": a.slot_time,
                                "Status": a.status,
                            }
                            for a in pat_appts
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No appointments scheduled for this patient yet.")

    # ---------------- TAB 3: DOCTOR VIEW & APPOINTMENTS ----------------
    with tabs[2]:
        doctors = orch.db.list_doctors()
        all_appts = orch.db.list_appointments()
        open_slots = orch.db.get_available_slots(limit=200)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Active Specialists", str(len(doctors)))
        k2.metric("Scheduled Visits", str(sum(1 for a in all_appts if a.status == "Scheduled")))
        k3.metric("Open Slots (Next 5 Days)", str(len(open_slots)))
        k4.metric("Completed Visits", str(sum(1 for a in all_appts if a.status == "Completed")))

        f1, f2 = st.columns(2)
        specialties = ["All Specialties"] + sorted({d.specialty for d in doctors})
        sel_spec = f1.selectbox("Filter by Specialty", specialties)
        filtered_docs = (
            doctors if sel_spec == "All Specialties" else [d for d in doctors if d.specialty == sel_spec]
        )
        doc_choices = {"All Doctors": None}
        for d in filtered_docs:
            doc_choices[f"{d.full_name} ({d.specialty})"] = d.doctor_id
        sel_doc_label = f2.selectbox("Filter by Doctor", list(doc_choices.keys()))
        sel_doc_id = doc_choices[sel_doc_label]

        st.markdown("#### Real-Time Appointment Tracker")
        appts = orch.db.list_appointments(doctor_id=sel_doc_id)
        if sel_spec != "All Specialties" and not sel_doc_id:
            appts = [a for a in appts if a.specialty == sel_spec]

        if appts:
            appt_df = pd.DataFrame(
                [
                    {
                        "Appointment ID": a.appointment_id,
                        "Patient": f"{a.patient_name} ({a.patient_id})",
                        "Doctor": a.doctor_name,
                        "Specialty": a.specialty,
                        "Date": a.slot_date,
                        "Time": a.slot_time,
                        "Reason": a.reason,
                        "Status": a.status,
                    }
                    for a in appts
                ]
            )
            st.dataframe(appt_df, use_container_width=True, hide_index=True)

            u1, u2, u3 = st.columns([2, 2, 1])
            appt_id_sel = u1.selectbox(
                "Select Appointment to Update",
                [a.appointment_id for a in appts],
                key="upd_appt_id",
            )
            new_status = u2.selectbox(
                "New Status", ["Scheduled", "Completed", "Cancelled"], key="upd_appt_st"
            )
            if u3.button("Update Status", use_container_width=True):
                try:
                    orch.db.update_appointment_status(appt_id_sel, new_status)  # type: ignore[arg-type]
                    st.success(f"Updated {appt_id_sel} to {new_status}.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        else:
            st.info("No appointments match the current filter.")

        st.divider()
        st.markdown("#### Open Doctor Slots & Manual Booking")
        slots_filtered = orch.db.get_available_slots(
            specialty=None if sel_spec == "All Specialties" else sel_spec,
            doctor_id=sel_doc_id,
            limit=30,
        )
        if slots_filtered:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Slot ID": s.slot_id,
                            "Doctor": s.doctor_name,
                            "Specialty": s.specialty,
                            "Date": s.slot_date,
                            "Time": s.slot_time,
                        }
                        for s in slots_filtered[:15]
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
            with st.form("manual_book_form"):
                b1, b2, b3 = st.columns(3)
                book_pat_id = b1.selectbox(
                    "Patient",
                    [p.patient_id for p in orch.db.list_patients()],
                    format_func=lambda pid: f"{orch.db.get_patient(pid).full_name} ({pid})",
                )
                book_slot_id = b2.selectbox(
                    "Available Slot",
                    [s.slot_id for s in slots_filtered[:15]],
                    format_func=lambda sid: next(
                        f"{s.doctor_name} | {s.slot_date} {s.slot_time}"
                        for s in slots_filtered
                        if s.slot_id == sid
                    ),
                )
                book_reason = b3.text_input("Reason", value="Specialist follow-up")
                if st.form_submit_button("Book Slot"):
                    booked = orch.db.book_appointment(book_pat_id, book_slot_id, book_reason)
                    st.success(
                        f"Booked `{booked.appointment_id}` with {booked.doctor_name} "
                        f"on {booked.slot_date} at {booked.slot_time}."
                    )
                    st.rerun()
        else:
            st.warning("No open slots available for this filter.")

    # ---------------- TAB 4: MEDICAL KNOWLEDGE (RAG) ----------------
    with tabs[3]:
        st.markdown("#### MedlinePlus & WHO Disease Information Search (FAISS RAG)")
        rag_query = st.text_input(
            "Enter a disease, condition, or treatment question",
            value="chronic kidney disease latest treatment methods",
        )
        if st.button("Search Medical Sources", type="primary"):
            with st.spinner("Querying MedlinePlus NIH API & FAISS knowledge base..."):
                rag_pat = orch.db.get_patient(active_patient_id) if active_patient_id else None
                rag_res, _ = orch.tools.search_medical_info(rag_query, rag_pat, None)
                st.session_state["last_rag_res"] = rag_res

        rag_res = st.session_state.get("last_rag_res")
        if rag_res:
            badge = "Live MedlinePlus API + FAISS" if rag_res.live_sources_used else "Curated MedlinePlus/WHO FAISS Corpus"
            st.caption(f"Source Mode: **{badge}** | Cached: `{rag_res.cached}`")
            st.markdown(rag_res.summary)
            st.markdown("##### Retrieved Citations")
            for c in rag_res.citations:
                st.markdown(
                    f"- **[{c.title}]({c.url})** — *{c.source}* (similarity `{c.score}`)\n  > {c.snippet}"
                )

    # ---------------- TAB 5: MEMORY & LOGS ----------------
    with tabs[4]:
        st.markdown("#### Tool Usage & Reliability Telemetry")
        tool_metrics = orch.db.get_tool_metrics()
        if tool_metrics:
            tm_df = pd.DataFrame(tool_metrics)
            tc1, tc2 = st.columns([3, 2])
            with tc1:
                st.dataframe(tm_df, use_container_width=True, hide_index=True)
            with tc2:
                fig = px.bar(
                    tm_df,
                    x="tool_name",
                    y="success_rate",
                    color="tool_name",
                    text="success_rate",
                    title="Tool Success Rate (%)",
                    range_y=[0, 105],
                )
                fig.update_layout(showlegend=False, height=280, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Run a query in Assistant Chat to populate live tool telemetry.")

        st.divider()
        mc1, mc2 = st.columns(2)
        with mc1:
            st.markdown("#### Long-Term Patient Memory (SQLite)")
            mem_pat_id = st.selectbox(
                "Inspect Memory for Patient",
                [p.patient_id for p in orch.db.list_patients()],
                key="mem_pat_sel",
            )
            entries = orch.db.get_memory_entries(mem_pat_id, limit=20)
            if entries:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Type": e.memory_type,
                                "Content": e.content,
                                "Timestamp": e.created_at,
                            }
                            for e in entries
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No memory entries recorded yet for this patient.")

        with mc2:
            st.markdown("#### FAISS Vector Store Patient Summaries")
            faiss_docs = orch.memory.vector_store.list_documents()
            st.caption(f"Total indexed patient summaries: {len(faiss_docs)}")
            for d in faiss_docs:
                with st.expander(f"{d.doc_id} — {d.metadata.get('full_name', '')}"):
                    st.text(d.text)

        st.divider()
        st.markdown("#### Recent Interaction & Planning Logs")
        logs = orch.db.list_interaction_logs(limit=20)
        if logs:
            for lg in logs:
                with st.expander(
                    f"#{lg.log_id} | {lg.created_at} | `{lg.mode}` | {lg.total_latency_ms} ms — {lg.user_query[:90]}"
                ):
                    st.markdown(f"**Intent:** `{lg.intent_summary}` | **Patient:** `{lg.patient_id}`")
                    l1, l2 = st.columns(2)
                    with l1:
                        st.markdown("**Plan Breakdown**")
                        st.json(json.loads(lg.plan_json))
                    with l2:
                        st.markdown("**Tool Traces**")
                        st.json(json.loads(lg.tool_traces_json))
                    st.markdown("**Prompt Traces**")
                    st.json(json.loads(lg.prompt_traces_json))
        else:
            st.info("No interaction logs recorded yet.")

    # ---------------- TAB 6: EVALUATION & LLMOPS ----------------
    with tabs[5]:
        st.markdown("#### Model & Agent Evaluation (QAEvalChain & Per-Module Metrics)")
        e1, e2, _ = st.columns([1, 1, 2])
        if e1.button("Run Offline Evaluation", use_container_width=True):
            with st.spinner("Running 10 synthetic benchmark scenarios (offline)..."):
                st.session_state.eval_results = run_evaluation(
                    offline=True,
                    enable_live_web=False,
                    save_path=RUNTIME_RESULTS_PATH,
                )
        if e2.button(
            "Run Live LLM Evaluation",
            type="primary",
            disabled=not orch.llm.is_live,
            help="Requires OPENAI_API_KEY in environment or .env",
            use_container_width=True,
        ):
            with st.spinner("Running 10 scenarios with OpenAI + QAEvalChain..."):
                st.session_state.eval_results = run_evaluation(
                    offline=False,
                    enable_live_web=False,
                    save_path=RUNTIME_RESULTS_PATH,
                )

        ev = st.session_state.eval_results
        if ev:
            st.caption(
                f"Last run: `{ev['timestamp_utc']}` | Mode: `{ev['mode']}` | "
                f"Model: `{ev['model']}` | Grader: `{ev['grader']}` | Cases: `{ev['total_cases']}`"
            )
            m = ev["metrics"]
            mc = st.columns(6)
            mc[0].metric("QAEval Accuracy", f"{m['qa_eval_accuracy']}%")
            mc[1].metric("Booking Success", f"{m['booking_success_rate']}%")
            mc[2].metric("Planner Recall", f"{m['planner_action_recall']}%")
            mc[3].metric("Tool Success", f"{m['tool_success_rate']}%")
            mc[4].metric("Patient Match", f"{m['patient_resolution_rate']}%")
            mc[5].metric("Fact Precision", f"{m['response_fact_precision']}%")

            chart_df = pd.DataFrame(
                [
                    {"Module Metric": "QAEval Accuracy", "Score (%)": m["qa_eval_accuracy"]},
                    {"Module Metric": "Booking Success Rate", "Score (%)": m["booking_success_rate"]},
                    {"Module Metric": "Planner Action Recall", "Score (%)": m["planner_action_recall"]},
                    {"Module Metric": "Tool Execution Success", "Score (%)": m["tool_success_rate"]},
                    {"Module Metric": "Patient Resolution", "Score (%)": m["patient_resolution_rate"]},
                    {"Module Metric": "Response Fact Precision", "Score (%)": m["response_fact_precision"]},
                ]
            )
            fig = px.bar(
                chart_df,
                x="Score (%)",
                y="Module Metric",
                orientation="h",
                text="Score (%)",
                range_x=[0, 108],
                color="Score (%)",
                color_continuous_scale="Teal",
                title="Per-Module Agent Performance",
            )
            fig.update_layout(height=320, coloraxis_showscale=False, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("##### Per-Case Evaluation Results")
            st.dataframe(pd.DataFrame(ev["per_case"]), use_container_width=True, hide_index=True)
        else:
            st.info("No evaluation results saved yet. Click one of the buttons above to run the benchmark.")


if __name__ == "__main__":
    main()
