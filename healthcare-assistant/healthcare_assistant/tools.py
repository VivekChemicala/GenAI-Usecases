from __future__ import annotations

from typing import Any

from healthcare_assistant.database import HealthcareDatabase
from healthcare_assistant.llm import HealthcareLLMClient
from healthcare_assistant.memory import PatientMemoryManager
from healthcare_assistant.models import Patient, PromptTrace, RAGResult, RecordType
from healthcare_assistant.prompts import HISTORY_SUMMARY_SYSTEM_PROMPT, RAG_SYNTHESIS_SYSTEM_PROMPT
from healthcare_assistant.rag import MedicalRAGPipeline


class HealthcareToolset:
    """Domain tools invoked by the LangGraph executor node."""

    def __init__(
        self,
        db: HealthcareDatabase,
        memory: PatientMemoryManager,
        rag: MedicalRAGPipeline,
        llm: HealthcareLLMClient,
    ) -> None:
        self.db = db
        self.memory = memory
        self.rag = rag
        self.llm = llm

    def retrieve_medical_history(
        self, patient: Patient, memory_context: list[str]
    ) -> tuple[str, PromptTrace]:
        records = self.db.get_medical_records(patient.patient_id)
        raw_summary = self.memory.build_patient_summary_text(patient, records)
        mem_block = "\n".join(memory_context[:4]) if memory_context else "None"
        user_prompt = (
            f"Patient EHR Records:\n{raw_summary}\n\n"
            f"Long-Term Memory Notes:\n{mem_block}\n\n"
            "Write a concise clinical summary covering Diagnoses, Active Treatments & Medications, "
            "Recent Labs, and Clinical Alerts & Allergies."
        )
        llm_text, trace = self.llm.generate_text(
            "history_summarizer", HISTORY_SUMMARY_SYSTEM_PROMPT, user_prompt
        )
        if llm_text:
            return llm_text, trace

        # Structured offline summary
        diagnoses = [r for r in records if r.record_type == "diagnosis"]
        meds = [r for r in records if r.record_type == "medication"]
        labs = [r for r in records if r.record_type == "lab"]
        alerts = [r for r in records if r.is_alert or r.record_type in ("alert", "allergy")]

        lines = [f"### Clinical Summary — {patient.full_name} (Age {patient.age}, {patient.patient_id})"]
        lines.append(
            "- **Diagnoses:** "
            + ("; ".join(f"{r.title} ({r.details})" for r in diagnoses) if diagnoses else patient.primary_condition)
        )
        lines.append(
            "- **Active Treatments & Medications:** "
            + ("; ".join(f"{r.title}: {r.details}" for r in meds) if meds else "None documented")
        )
        if labs:
            lines.append("- **Recent Labs:** " + "; ".join(f"{r.title}: {r.details}" for r in labs))
        alert_items = [f"{r.title}: {r.details}" for r in alerts]
        if patient.allergies:
            alert_items.append(f"Documented Allergies: {', '.join(patient.allergies)}")
        lines.append(
            "- **Clinical Alerts & Allergies:** "
            + ("; ".join(alert_items) if alert_items else "No active alerts")
        )
        summary = "\n".join(lines)
        trace.response_preview = summary[:400]
        return summary, trace

    def update_medical_record(
        self,
        patient: Patient,
        record_type: str,
        title: str,
        details: str,
        is_alert: bool = False,
        recorded_by: str = "Virtual Assistant",
    ) -> dict[str, Any]:
        valid_types: tuple[RecordType, ...] = (
            "diagnosis",
            "medication",
            "lab",
            "allergy",
            "alert",
            "note",
        )
        rtype: RecordType = record_type if record_type in valid_types else "note"  # type: ignore[assignment]
        rec = self.db.add_medical_record(
            patient_id=patient.patient_id,
            record_type=rtype,
            title=title or f"{rtype.title()} entry",
            details=details,
            is_alert=is_alert or rtype in ("alert", "allergy"),
            recorded_by=recorded_by,
        )
        self.memory.refresh_patient_summary(patient.patient_id)
        self.memory.record_interaction_memory(
            patient.patient_id,
            "ehr_update",
            f"Added {rec.record_type}: {rec.title} — {rec.details[:180]}",
        )
        return {
            "status": "updated",
            "record_id": rec.record_id,
            "patient_id": patient.patient_id,
            "record_type": rec.record_type,
            "title": rec.title,
            "is_alert": rec.is_alert,
        }

    def book_appointment(
        self,
        patient: Patient,
        specialty: str,
        doctor_name: str = "",
        preferred_date: str = "",
        reason: str = "",
        memory_context: list[str] | None = None,
        exclude_slot_id: str = "",
    ) -> dict[str, Any]:
        doctor_id = None
        if doctor_name:
            for d in self.db.list_doctors():
                if doctor_name.lower() in d.full_name.lower():
                    doctor_id = d.doctor_id
                    break

        slots = self.db.get_available_slots(
            specialty=specialty if not doctor_id else None,
            doctor_id=doctor_id,
            preferred_date=preferred_date or None,
            limit=12,
        )
        if exclude_slot_id:
            slots = [s for s in slots if s.slot_id != exclude_slot_id]
        if not slots and preferred_date:
            # Retry without date constraint
            slots = self.db.get_available_slots(
                specialty=specialty if not doctor_id else None,
                doctor_id=doctor_id,
                limit=12,
            )
            if exclude_slot_id:
                slots = [s for s in slots if s.slot_id != exclude_slot_id]
        if not slots:
            return {
                "status": "no_slots",
                "specialty": specialty,
                "message": f"No open slots found for {specialty}.",
            }

        # Honor long-term memory preference (e.g. morning appointments) if present
        chosen = slots[0]
        mem_joined = " ".join(memory_context or []).lower()
        if "morning" in mem_joined:
            morning_slots = [s for s in slots if s.slot_time < "12:00"]
            if morning_slots:
                chosen = morning_slots[0]

        appt = self.db.book_appointment(
            patient_id=patient.patient_id,
            slot_id=chosen.slot_id,
            reason=reason or f"{specialty} consultation",
        )
        self.memory.record_interaction_memory(
            patient.patient_id,
            "appointment",
            f"Booked {appt.appointment_id} with {appt.doctor_name} ({appt.specialty}) on {appt.slot_date} at {appt.slot_time}.",
        )
        return {
            "status": "booked",
            "appointment": appt.model_dump(),
            "alternatives_available": len(slots) - 1,
        }

    def list_appointments(self, patient: Patient) -> dict[str, Any]:
        appts = self.db.list_appointments(patient_id=patient.patient_id)
        return {
            "status": "ok",
            "count": len(appts),
            "appointments": [a.model_dump() for a in appts],
        }

    def cancel_appointment(self, appointment_id: str, patient: Patient | None) -> dict[str, Any]:
        target_id = appointment_id.strip().upper()
        if not target_id and patient:
            scheduled = self.db.list_appointments(
                patient_id=patient.patient_id, status="Scheduled"
            )
            if scheduled:
                target_id = scheduled[0].appointment_id
        if not target_id:
            return {"status": "failed", "message": "No scheduled appointment ID found to cancel."}
        updated = self.db.update_appointment_status(target_id, "Cancelled")
        if not updated:
            return {"status": "failed", "message": f"Appointment {target_id} was not found."}
        return {
            "status": "cancelled",
            "appointment": updated.model_dump(),
        }

    def search_medical_info(
        self, query: str, patient: Patient | None, history_summary: str | None
    ) -> tuple[RAGResult, PromptTrace]:
        rag_res = self.rag.search_and_retrieve(query, top_k=3)
        passages_block = "\n\n".join(
            f"[{c.source} — {c.title}] ({c.url})\n{c.snippet}"
            for c in rag_res.citations
        )
        patient_block = (
            f"Patient Context: {patient.full_name}, age {patient.age}, {patient.primary_condition}. "
            f"Allergies: {', '.join(patient.allergies) if patient.allergies else 'None'}."
            if patient
            else "No specific patient context."
        )
        if history_summary:
            patient_block += f"\nRecent History Summary:\n{history_summary[:600]}"

        user_prompt = (
            f"Clinical Question: {query}\n"
            f"{patient_block}\n\n"
            f"Retrieved MedlinePlus & WHO Passages:\n{passages_block}\n\n"
            "Synthesize the latest evidence-based treatment options and relevant patient precautions with inline citations."
        )
        llm_summary, trace = self.llm.generate_text(
            "rag_synthesizer", RAG_SYNTHESIS_SYSTEM_PROMPT, user_prompt
        )
        if llm_summary:
            rag_res.summary = llm_summary
        else:
            trace.response_preview = rag_res.summary[:400]
        return rag_res, trace
