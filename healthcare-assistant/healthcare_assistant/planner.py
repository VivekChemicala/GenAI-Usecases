from __future__ import annotations

import re

from healthcare_assistant.llm import HealthcareLLMClient
from healthcare_assistant.models import Patient, PlanOutput, PromptTrace, SubGoal
from healthcare_assistant.prompts import PLANNER_SYSTEM_PROMPT


SPECIALTY_EXPLICIT_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("Nephrology", ("nephrolog",)),
    ("Cardiology", ("cardiolog",)),
    ("Endocrinology", ("endocrinolog",)),
    ("Pulmonology", ("pulmonolog",)),
    ("Neurology", ("neurolog",)),
    ("Internal Medicine", ("internal medicine", "internist", "primary care", "general doctor")),
]

SPECIALTY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("Nephrology", ("nephrolog", "kidney", "ckd", "renal", "egfr", "dialysis")),
    ("Cardiology", ("cardiolog", "heart", "afib", "atrial fibrillation", "hfpef", "chest", "cardiac")),
    ("Endocrinology", ("endocrinolog", "diabetes", "thyroid", "hba1c", "insulin", "metabolic")),
    ("Pulmonology", ("pulmonolog", "asthma", "lung", "breathing", "inhaler", "copd", "respiratory")),
    ("Neurology", ("neurolog", "migraine", "neuropathy", "headache", "seizure", "nerve")),
    ("Internal Medicine", ("primary care", "internist", "general doctor", "checkup", "hypertension", "blood pressure")),
]

APPT_ID_RE = re.compile(r"\bAPT-[A-Z0-9]{4,8}\b", re.IGNORECASE)
DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def infer_specialty(text: str, patient: Patient | None = None) -> str:
    lower = text.lower()
    # Explicit specialist/department request takes precedence over background clinical conditions
    for specialty, keywords in SPECIALTY_EXPLICIT_KEYWORDS:
        if any(k in lower for k in keywords):
            return specialty
    for specialty, keywords in SPECIALTY_KEYWORDS:
        if any(k in lower for k in keywords):
            return specialty
    if patient and patient.primary_condition:
        cond_lower = patient.primary_condition.lower()
        for specialty, keywords in SPECIALTY_KEYWORDS:
            if any(k in cond_lower for k in keywords):
                return specialty
    return "Internal Medicine"


class AgentPlanner:
    """Decomposes multi-step healthcare queries into sequential tool sub-goals."""

    def __init__(self, llm: HealthcareLLMClient) -> None:
        self.llm = llm

    def plan(
        self,
        user_query: str,
        patient: Patient | None,
        memory_context: list[str],
    ) -> tuple[PlanOutput, PromptTrace]:
        patient_desc = (
            f"{patient.full_name} ({patient.patient_id}), age {patient.age}, "
            f"relationship={patient.relationship_tag}, primary_condition={patient.primary_condition}"
            if patient
            else "No patient resolved yet"
        )
        mem_block = "\n".join(memory_context[:5]) if memory_context else "None"
        user_prompt = (
            f"User request: {user_query}\n"
            f"Resolved patient: {patient_desc}\n"
            f"Long-term memory context:\n{mem_block}\n\n"
            "Produce a PlanOutput with ordered sub_goals."
        )

        llm_plan, trace = self.llm.plan_structured(PLANNER_SYSTEM_PROMPT, user_prompt)
        if llm_plan and llm_plan.sub_goals:
            # Normalize step numbers and ensure tool_name consistency
            tool_map = {
                "retrieve_history": "ehr_history_tool",
                "update_record": "ehr_record_manager",
                "book_appointment": "doctor_schedule_api",
                "list_appointments": "doctor_schedule_api",
                "cancel_appointment": "doctor_schedule_api",
                "search_medical_info": "medical_rag_search",
            }
            for idx, sg in enumerate(llm_plan.sub_goals, start=1):
                sg.step_number = idx
                sg.tool_name = tool_map.get(sg.action, sg.tool_name)
                if sg.action == "book_appointment" and not sg.parameters.get("specialty"):
                    sg.parameters["specialty"] = infer_specialty(user_query, patient)
            return llm_plan, trace

        fallback_plan = self._rule_based_plan(user_query, patient)
        trace.response_preview = fallback_plan.model_dump_json()[:400]
        return fallback_plan, trace

    def _rule_based_plan(
        self, user_query: str, patient: Patient | None
    ) -> PlanOutput:
        lower = user_query.lower()
        sub_goals: list[SubGoal] = []
        step = 1

        wants_list_appts = any(
            w in lower
            for w in (
                "list appointments",
                "show appointments",
                "show scheduled appointments",
                "show cancelled appointments",
                "show canceled appointments",
                "cancelled appointments",
                "canceled appointments",
                "upcoming appointments",
                "check appointments",
                "scheduled appointments",
                "my appointments",
                "what appointments",
            )
        )
        explicit_book_verb = bool(re.search(r"\b(?:book|schedule)\b", lower))

        wants_reschedule = bool(re.search(r"\breschedule\b", lower)) and bool(
            APPT_ID_RE.search(user_query) or "appointment" in lower
        )
        wants_cancel = wants_reschedule or (
            not wants_list_appts
            and bool(re.search(r"\bcancel(?:l?ing|lation)?\b", lower))
            and bool(APPT_ID_RE.search(user_query) or "appointment" in lower)
        )
        wants_book = wants_reschedule or (
            (
                explicit_book_verb
                or any(
                    w in lower
                    for w in (
                        "appointment",
                        "see a ",
                        "visit a ",
                        "nephrologist",
                        "cardiologist",
                        "endocrinologist",
                        "pulmonologist",
                        "neurologist",
                    )
                )
            )
            and not (wants_list_appts and not explicit_book_verb)
            and not (
                any(w in lower for w in ("list", "show", "upcoming"))
                and not explicit_book_verb
            )
            and not wants_cancel
        )

        wants_update = any(
            w in lower
            for w in (
                "add record",
                "update record",
                "add note",
                "record that",
                "log that",
                "add allergy",
                "add medication",
                "add lab",
                "update history",
                "note that",
            )
        )

        wants_history = any(
            w in lower
            for w in (
                "history",
                "medical record",
                "past diagnoses",
                "allergies",
                "alerts",
                "medications",
                "labs",
                "summarize his",
                "summarize her",
                "summarize my",
            )
        )

        wants_rag = any(
            w in lower
            for w in (
                "treatment",
                "latest",
                "therapy",
                "therapies",
                "guidelines",
                "disease",
                "what is",
                "how is",
                "manage",
                "management",
                "medline",
                "who",
                "options",
                "search",
            )
        )

        # Clinical safety: retrieve history first if patient is known and we're booking or summarizing
        if patient and (wants_history or wants_book or (wants_rag and not wants_update)):
            sub_goals.append(
                SubGoal(
                    step_number=step,
                    action="retrieve_history",
                    tool_name="ehr_history_tool",
                    description=f"Retrieve and summarize {patient.full_name}'s medical history, medications, and alerts.",
                    parameters={},
                    rationale="Ensure clinical alerts, allergies, and current treatments inform scheduling and guidance.",
                )
            )
            step += 1

        if wants_update:
            rec_type = "note"
            is_alert = False
            # 1. Explicit command/type prefix takes priority (e.g. "add labwork", "add medication")
            if "allergy" in lower or "allergic" in lower:
                rec_type = "allergy"
                is_alert = True
            elif "alert" in lower or re.search(r"\bavoid\b", lower):
                rec_type = "alert"
                is_alert = True
            elif re.search(r"\b(?:add|update|log|record)\s+lab(?:s|work|\s+record|\s+result)?\b", lower) or "labwork" in lower:
                rec_type = "lab"
            elif re.search(r"\b(?:add|update|log|record)\s+medication\b", lower):
                rec_type = "medication"
            elif re.search(r"\b(?:add|update|log|record)\s+diagnosis\b", lower):
                rec_type = "diagnosis"
            # 2. Fallback to general record-type keywords and clinical/unit cues
            elif re.search(r"\blabs?\b", lower):
                rec_type = "lab"
            elif "medication" in lower or "prescribed" in lower:
                rec_type = "medication"
            elif "diagnosis" in lower or "diagnosed" in lower:
                rec_type = "diagnosis"
            elif (
                "egfr" in lower
                or "hba1c" in lower
                or "creatinine" in lower
                or "potassium" in lower
                or "mg/dl" in lower
                or "meq/l" in lower
                or re.search(r"\bbp\b", lower)
            ):
                rec_type = "lab"
            elif "started" in lower or bool(re.search(r"\b\d+\s*mg\b(?!\s*/)", lower)):
                rec_type = "medication"
            sub_goals.append(
                SubGoal(
                    step_number=step,
                    action="update_record",
                    tool_name="ehr_record_manager",
                    description="Add new clinical entry to the patient's EHR and refresh FAISS memory.",
                    parameters={
                        "record_type": rec_type,
                        "title": f"Attendant {rec_type.title()} Update",
                        "details": user_query,
                        "is_alert": is_alert,
                    },
                    rationale="Persist structured/unstructured patient update to EHR DB.",
                )
            )
            step += 1

        if wants_cancel:
            m = APPT_ID_RE.search(user_query)
            sub_goals.append(
                SubGoal(
                    step_number=step,
                    action="cancel_appointment",
                    tool_name="doctor_schedule_api",
                    description="Cancel the requested appointment and release the doctor's slot.",
                    parameters={"appointment_id": m.group(0).upper() if m else ""},
                    rationale="Free up the booked calendar slot as requested.",
                )
            )
            step += 1

        if wants_book:
            explicit_spec = ""
            for spec_name, kws in SPECIALTY_EXPLICIT_KEYWORDS:
                if any(k in lower for k in kws):
                    explicit_spec = spec_name
                    break
            specialty = (
                explicit_spec
                if wants_reschedule
                else infer_specialty(user_query, patient)
            )
            date_match = DATE_RE.search(user_query)
            reason = (
                f"{patient.primary_condition} specialist consultation"
                if patient and patient.primary_condition
                else f"{specialty or 'Specialist'} consultation"
            )
            sub_goals.append(
                SubGoal(
                    step_number=step,
                    action="book_appointment",
                    tool_name="doctor_schedule_api",
                    description=f"Find an available {specialty or 'matching specialist'} slot and book the appointment.",
                    parameters={
                        "specialty": specialty,
                        "preferred_date": date_match.group(1) if date_match else "",
                        "reason": reason,
                        "is_reschedule": wants_reschedule,
                    },
                    rationale=f"Automate slot discovery and booking with a {specialty or 'matching'} specialist.",
                )
            )
            step += 1

        if wants_list_appts:
            sub_goals.append(
                SubGoal(
                    step_number=step,
                    action="list_appointments",
                    tool_name="doctor_schedule_api",
                    description="Retrieve the patient's scheduled appointments.",
                    parameters={},
                    rationale="Provide real-time appointment tracking.",
                )
            )
            step += 1

        if wants_rag:
            rag_query = user_query
            if patient and patient.primary_condition and not any(
                w in lower for w in ("kidney", "ckd", "diabetes", "hypertension", "asthma", "migraine", "fibrillation")
            ):
                rag_query = f"{patient.primary_condition} {user_query}"
            sub_goals.append(
                SubGoal(
                    step_number=step,
                    action="search_medical_info",
                    tool_name="medical_rag_search",
                    description="Search MedlinePlus and WHO sources via FAISS RAG and summarize latest treatments.",
                    parameters={"query": rag_query},
                    rationale="Deliver evidence-based, cited medical guidance.",
                )
            )
            step += 1

        # Default fallback if nothing matched
        if not sub_goals:
            if patient:
                sub_goals.append(
                    SubGoal(
                        step_number=1,
                        action="retrieve_history",
                        tool_name="ehr_history_tool",
                        description=f"Retrieve {patient.full_name}'s medical history summary.",
                        parameters={},
                        rationale="Default context retrieval for identified patient.",
                    )
                )
            else:
                sub_goals.append(
                    SubGoal(
                        step_number=1,
                        action="search_medical_info",
                        tool_name="medical_rag_search",
                        description="Search MedlinePlus and WHO medical knowledge base.",
                        parameters={"query": user_query},
                        rationale="General medical information query.",
                    )
                )

        intent_parts = [sg.action.replace("_", " ") for sg in sub_goals]
        return PlanOutput(
            intent_summary=" -> ".join(intent_parts),
            patient_reference=patient.full_name if patient else "",
            sub_goals=sub_goals,
        )
