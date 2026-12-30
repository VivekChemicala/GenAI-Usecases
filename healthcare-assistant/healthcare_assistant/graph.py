from __future__ import annotations

import json
import time
import uuid
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from healthcare_assistant.config import Settings, get_settings
from healthcare_assistant.database import HealthcareDatabase
from healthcare_assistant.llm import HealthcareLLMClient
from healthcare_assistant.memory import PatientMemoryManager
from healthcare_assistant.models import (
    AssistantResponse,
    Patient,
    PlanOutput,
    PromptTrace,
    RAGResult,
    ToolTrace,
)
from healthcare_assistant.planner import AgentPlanner
from healthcare_assistant.prompts import FINAL_SYNTHESIS_SYSTEM_PROMPT
from healthcare_assistant.rag import MedicalRAGPipeline
from healthcare_assistant.tools import HealthcareToolset
from healthcare_assistant.vector_store import LocalHashedEmbedder, OpenAIEmbedder


class HealthcareAgentState(TypedDict, total=False):
    session_id: str
    user_query: str
    active_patient_id: str | None
    patient: Patient | None
    memory_context: list[str]
    plan: PlanOutput | None
    tool_traces: list[ToolTrace]
    prompt_traces: list[PromptTrace]
    history_summary: str | None
    appointment_result: dict[str, Any] | None
    record_update_result: dict[str, Any] | None
    rag_result: RAGResult | None
    final_answer: str
    mode: str
    started_at: float


class HealthcareAssistantOrchestrator:
    """End-to-end LangGraph Agentic Healthcare Assistant."""

    def __init__(
        self,
        settings: Settings | None = None,
        db: HealthcareDatabase | None = None,
        enable_live_web: bool | None = None,
        force_offline: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        if force_offline:
            self.settings = self.settings.model_copy(update={"openai_api_key": ""})
        self.db = db or HealthcareDatabase(self.settings.resolved_db_path)

        embedder = (
            OpenAIEmbedder(
                self.settings.openai_api_key, self.settings.openai_embedding_model
            )
            if self.settings.has_openai_key
            else LocalHashedEmbedder()
        )
        self.memory = PatientMemoryManager(self.db, embedder=embedder)
        live_web = (
            self.settings.enable_live_web_search
            if enable_live_web is None
            else enable_live_web
        )
        self.rag = MedicalRAGPipeline(
            embedder=embedder,
            enable_live_web=live_web,
            timeout_seconds=min(self.settings.api_timeout_seconds, 12),
        )
        self.llm = HealthcareLLMClient(self.settings)
        self.planner = AgentPlanner(self.llm)
        self.tools = HealthcareToolset(self.db, self.memory, self.rag, self.llm)
        self._checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(HealthcareAgentState)
        builder.add_node("identify_patient_context", self._node_identify_patient)
        builder.add_node("plan_goals", self._node_plan_goals)
        builder.add_node("execute_subgoals", self._node_execute_subgoals)
        builder.add_node("synthesize_response", self._node_synthesize_response)
        builder.add_node("update_memory_and_log", self._node_update_memory_and_log)

        builder.add_edge(START, "identify_patient_context")
        builder.add_edge("identify_patient_context", "plan_goals")
        builder.add_edge("plan_goals", "execute_subgoals")
        builder.add_edge("execute_subgoals", "synthesize_response")
        builder.add_edge("synthesize_response", "update_memory_and_log")
        builder.add_edge("update_memory_and_log", END)
        return builder.compile(checkpointer=self._checkpointer)

    def _node_identify_patient(self, state: HealthcareAgentState) -> dict[str, Any]:
        query = state["user_query"]
        patient = self.db.find_patient(query)
        if not patient and state.get("active_patient_id"):
            patient = self.db.get_patient(str(state["active_patient_id"]))
        if not patient:
            patient = self.memory.semantic_find_patient(query)

        memory_context: list[str] = []
        if patient:
            memory_context = self.memory.retrieve_context(patient.patient_id, query, top_k=2)

        return {
            "patient": patient,
            "memory_context": memory_context,
            "tool_traces": [],
            "prompt_traces": [],
            "history_summary": None,
            "appointment_result": None,
            "record_update_result": None,
            "rag_result": None,
        }

    def _node_plan_goals(self, state: HealthcareAgentState) -> dict[str, Any]:
        plan, trace = self.planner.plan(
            user_query=state["user_query"],
            patient=state.get("patient"),
            memory_context=state.get("memory_context", []),
        )
        prompt_traces = list(state.get("prompt_traces", []))
        prompt_traces.append(trace)
        return {"plan": plan, "prompt_traces": prompt_traces}

    def _node_execute_subgoals(self, state: HealthcareAgentState) -> dict[str, Any]:
        plan = state.get("plan")
        patient = state.get("patient")
        memory_context = state.get("memory_context", [])
        tool_traces = list(state.get("tool_traces", []))
        prompt_traces = list(state.get("prompt_traces", []))

        history_summary = state.get("history_summary")
        appointment_result = state.get("appointment_result")
        record_update_result = state.get("record_update_result")
        rag_result = state.get("rag_result")

        if not plan:
            return {}

        cancelled_appt: dict[str, Any] | None = None
        cancel_failed = False
        plan_has_cancel = any(s.action == "cancel_appointment" for s in plan.sub_goals)

        for sg in plan.sub_goals:
            t0 = time.perf_counter()
            params = sg.parameters or {}
            try:
                if sg.action == "retrieve_history":
                    if not patient:
                        raise ValueError("No patient identified for medical history lookup.")
                    history_summary, p_trace = self.tools.retrieve_medical_history(
                        patient, memory_context
                    )
                    prompt_traces.append(p_trace)
                    out_summary = f"Retrieved EHR summary for {patient.full_name} ({len(history_summary)} chars)."

                elif sg.action == "update_record":
                    if not patient:
                        raise ValueError("No patient identified for EHR record update.")
                    record_update_result = self.tools.update_medical_record(
                        patient=patient,
                        record_type=str(params.get("record_type", "note")),
                        title=str(params.get("title", "Clinical Note")),
                        details=str(params.get("details", state["user_query"])),
                        is_alert=bool(params.get("is_alert", False)),
                    )
                    out_summary = (
                        f"Added {record_update_result['record_type']} record "
                        f"#{record_update_result['record_id']} and refreshed FAISS summary."
                    )

                elif sg.action == "book_appointment":
                    if not patient:
                        raise ValueError("No patient identified for appointment booking.")
                    is_reschedule = bool(params.get("is_reschedule", False)) or plan_has_cancel
                    if is_reschedule and cancel_failed:
                        raise RuntimeError(
                            "Skipped replacement booking because cancelling the original appointment failed."
                        )
                    specialty = str(params.get("specialty") or "")
                    if not specialty and cancelled_appt:
                        specialty = str(cancelled_appt.get("specialty") or "Internal Medicine")
                    if not specialty:
                        specialty = "Internal Medicine"
                    exclude_slot = (
                        str(cancelled_appt.get("slot_id") or "")
                        if is_reschedule and cancelled_appt
                        else ""
                    )
                    appointment_result = self.tools.book_appointment(
                        patient=patient,
                        specialty=specialty,
                        doctor_name=str(params.get("doctor_name", "")),
                        preferred_date=str(params.get("preferred_date", "")),
                        reason=str(params.get("reason", "")),
                        memory_context=memory_context,
                        exclude_slot_id=exclude_slot,
                    )
                    if appointment_result.get("status") != "booked":
                        raise RuntimeError(appointment_result.get("message", "No slots available."))
                    appt = appointment_result["appointment"]
                    out_summary = (
                        f"Booked {appt['appointment_id']} with {appt['doctor_name']} "
                        f"({appt['specialty']}) on {appt['slot_date']} at {appt['slot_time']}."
                    )

                elif sg.action == "list_appointments":
                    if not patient:
                        raise ValueError("No patient identified for appointment lookup.")
                    appointment_result = self.tools.list_appointments(patient)
                    out_summary = f"Found {appointment_result['count']} appointment(s) for {patient.full_name}."

                elif sg.action == "cancel_appointment":
                    appointment_result = self.tools.cancel_appointment(
                        str(params.get("appointment_id", "")), patient
                    )
                    if appointment_result.get("status") != "cancelled":
                        cancel_failed = True
                        raise RuntimeError(appointment_result.get("message", "Cancellation failed."))
                    appt = appointment_result["appointment"]
                    cancelled_appt = appt
                    out_summary = f"Cancelled {appt['appointment_id']} and freed slot {appt['slot_id']}."

                elif sg.action == "search_medical_info":
                    q = str(params.get("query") or state["user_query"])
                    rag_result, p_trace = self.tools.search_medical_info(
                        q, patient, history_summary
                    )
                    prompt_traces.append(p_trace)
                    out_summary = (
                        f"Retrieved {len(rag_result.citations)} citation(s) "
                        f"(live_medlineplus={rag_result.live_sources_used})."
                    )
                else:
                    raise ValueError(f"Unsupported action: {sg.action}")

                tool_traces.append(
                    ToolTrace(
                        step_number=sg.step_number,
                        tool_name=sg.tool_name,
                        action=sg.action,
                        status="success",
                        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                        input_summary=json.dumps(params)[:200],
                        output_summary=out_summary,
                    )
                )
            except Exception as exc:
                tool_traces.append(
                    ToolTrace(
                        step_number=sg.step_number,
                        tool_name=sg.tool_name,
                        action=sg.action,
                        status="failed",
                        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                        input_summary=json.dumps(params)[:200],
                        output_summary="",
                        error=str(exc),
                    )
                )

        return {
            "tool_traces": tool_traces,
            "prompt_traces": prompt_traces,
            "history_summary": history_summary,
            "appointment_result": appointment_result,
            "record_update_result": record_update_result,
            "rag_result": rag_result,
        }

    def _node_synthesize_response(self, state: HealthcareAgentState) -> dict[str, Any]:
        patient = state.get("patient")
        history_summary = state.get("history_summary")
        appointment_result = state.get("appointment_result")
        record_update_result = state.get("record_update_result")
        rag_result = state.get("rag_result")
        tool_traces = state.get("tool_traces", [])
        prompt_traces = list(state.get("prompt_traces", []))

        context_sections = [f"User Query: {state['user_query']}"]
        if patient:
            context_sections.append(
                f"Identified Patient: {patient.full_name} ({patient.patient_id}), Age {patient.age}, {patient.primary_condition}"
            )
        if history_summary:
            context_sections.append(f"Medical History Summary:\n{history_summary}")
        if record_update_result:
            context_sections.append(
                f"EHR Record Update Result: {json.dumps(record_update_result)}"
            )
        if appointment_result:
            context_sections.append(
                f"Appointment Tool Result: {json.dumps(appointment_result)}"
            )
        if rag_result:
            citations_str = "; ".join(
                f"{c.title} ({c.source}: {c.url})" for c in rag_result.citations
            )
            context_sections.append(
                f"Medical RAG Summary:\n{rag_result.summary}\nSources: {citations_str}"
            )
        failed = [t for t in tool_traces if t.status == "failed"]
        if failed:
            context_sections.append(
                "Tool Failures: " + "; ".join(f"{t.action}: {t.error}" for t in failed)
            )

        user_prompt = "\n\n".join(context_sections)
        llm_answer, p_trace = self.llm.generate_text(
            "final_synthesizer", FINAL_SYNTHESIS_SYSTEM_PROMPT, user_prompt
        )
        prompt_traces.append(p_trace)

        if llm_answer:
            return {
                "final_answer": llm_answer,
                "prompt_traces": prompt_traces,
                "mode": "llm",
            }

        # Clean, deterministic offline synthesis
        parts: list[str] = []
        if patient:
            parts.append(
                f"**Patient Identified:** {patient.full_name} (`{patient.patient_id}`, Age {patient.age} — {patient.primary_condition})"
            )
        if history_summary:
            parts.append(history_summary)
        if record_update_result and record_update_result.get("status") == "updated":
            parts.append(
                f"### EHR Record Updated\nAdded **{record_update_result['record_type']}** "
                f"record #{record_update_result['record_id']} (`{record_update_result['title']}`) "
                "and refreshed the FAISS patient memory index."
            )
        if appointment_result:
            st = appointment_result.get("status")
            if st == "booked":
                a = appointment_result["appointment"]
                parts.append(
                    "### Appointment Confirmation\n"
                    f"- **Appointment ID:** `{a['appointment_id']}`\n"
                    f"- **Doctor:** {a['doctor_name']} ({a['specialty']})\n"
                    f"- **Date & Time:** {a['slot_date']} at {a['slot_time']}\n"
                    f"- **Reason:** {a['reason']}\n"
                    f"- **Status:** {a['status']}"
                )
            elif st == "cancelled":
                a = appointment_result["appointment"]
                parts.append(
                    f"### Appointment Cancelled\nCancelled `{a['appointment_id']}` with {a['doctor_name']} "
                    f"({a['slot_date']} at {a['slot_time']}); the slot has been released."
                )
            elif st == "ok" and "appointments" in appointment_result:
                appts = appointment_result["appointments"]
                if appts:
                    rows = "\n".join(
                        f"- `{a['appointment_id']}`: {a['doctor_name']} ({a['specialty']}) on {a['slot_date']} at {a['slot_time']} — **{a['status']}**"
                        for a in appts
                    )
                    parts.append(f"### Scheduled Appointments\n{rows}")
                else:
                    parts.append("### Scheduled Appointments\nNo appointments currently scheduled.")
            elif st in ("no_slots", "failed"):
                parts.append(f"### Scheduling Notice\n{appointment_result.get('message')}")
        if rag_result:
            parts.append(f"### Latest Medical Information (MedlinePlus & WHO)\n{rag_result.summary}")
        if failed and not parts:
            parts.append(
                "Unable to complete the request: "
                + "; ".join(f"{t.action} ({t.error})" for t in failed)
            )

        answer = "\n\n".join(parts)
        p_trace.response_preview = answer[:400]
        return {
            "final_answer": answer,
            "prompt_traces": prompt_traces,
            "mode": "offline",
        }

    def _node_update_memory_and_log(self, state: HealthcareAgentState) -> dict[str, Any]:
        elapsed_ms = round((time.perf_counter() - state.get("started_at", time.perf_counter())) * 1000, 1)
        patient = state.get("patient")
        plan = state.get("plan") or PlanOutput(intent_summary="unknown", sub_goals=[])
        tool_traces = state.get("tool_traces", [])
        prompt_traces = state.get("prompt_traces", [])

        self.db.log_interaction(
            session_id=state["session_id"],
            patient_id=patient.patient_id if patient else None,
            user_query=state["user_query"],
            intent_summary=plan.intent_summary,
            plan_dict=plan.model_dump(),
            tool_traces=tool_traces,
            prompt_traces=[p.model_dump() for p in prompt_traces],
            final_answer=state.get("final_answer", ""),
            mode=state.get("mode", "offline"),
            total_latency_ms=elapsed_ms,
        )
        return {}

    def run(
        self,
        user_query: str,
        session_id: str | None = None,
        active_patient_id: str | None = None,
    ) -> AssistantResponse:
        sid = session_id or f"sess-{uuid.uuid4().hex[:8]}"
        t0 = time.perf_counter()
        final_state = self.graph.invoke(
            {
                "session_id": sid,
                "user_query": user_query.strip(),
                "active_patient_id": active_patient_id,
                "started_at": t0,
            },
            config={"configurable": {"thread_id": sid}},
        )
        total_ms = round((time.perf_counter() - t0) * 1000, 1)
        plan = final_state.get("plan") or PlanOutput(intent_summary="", sub_goals=[])
        mode = "llm" if final_state.get("mode") == "llm" else "offline"
        return AssistantResponse(
            session_id=sid,
            user_query=user_query.strip(),
            patient=final_state.get("patient"),
            plan=plan,
            tool_traces=final_state.get("tool_traces", []),
            prompt_traces=final_state.get("prompt_traces", []),
            history_summary=final_state.get("history_summary"),
            appointment_result=final_state.get("appointment_result"),
            record_update_result=final_state.get("record_update_result"),
            rag_result=final_state.get("rag_result"),
            memory_context=final_state.get("memory_context", []),
            final_answer=final_state.get("final_answer", ""),
            mode=mode,
            total_latency_ms=total_ms,
        )
