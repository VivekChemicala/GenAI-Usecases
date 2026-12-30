from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


RecordType = Literal["diagnosis", "medication", "lab", "allergy", "alert", "note"]
AppointmentStatus = Literal["Scheduled", "Completed", "Cancelled"]
SubGoalAction = Literal[
    "retrieve_history",
    "update_record",
    "book_appointment",
    "list_appointments",
    "cancel_appointment",
    "search_medical_info",
]


class Patient(BaseModel):
    patient_id: str
    full_name: str
    age: int
    sex: str
    relationship_tag: str = "self"
    primary_condition: str = ""
    blood_type: str = "Unknown"
    emergency_contact: str = ""
    allergies: list[str] = Field(default_factory=list)
    created_at: str = ""


class MedicalRecord(BaseModel):
    record_id: int | None = None
    patient_id: str
    record_type: RecordType
    title: str
    details: str
    is_alert: bool = False
    recorded_by: str = "Attendant"
    created_at: str = ""
    updated_at: str = ""


class Doctor(BaseModel):
    doctor_id: str
    full_name: str
    specialty: str
    department: str
    location: str
    rating: float = 4.8
    bio: str = ""


class DoctorSlot(BaseModel):
    slot_id: str
    doctor_id: str
    doctor_name: str = ""
    specialty: str = ""
    slot_date: str
    slot_time: str
    is_booked: bool = False


class Appointment(BaseModel):
    appointment_id: str
    patient_id: str
    patient_name: str = ""
    doctor_id: str
    doctor_name: str = ""
    specialty: str = ""
    slot_id: str
    slot_date: str
    slot_time: str
    reason: str
    status: AppointmentStatus = "Scheduled"
    created_at: str = ""


class SubGoal(BaseModel):
    step_number: int
    action: SubGoalAction
    tool_name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""


class PlanOutput(BaseModel):
    intent_summary: str
    patient_reference: str = ""
    sub_goals: list[SubGoal] = Field(default_factory=list)


class ToolTrace(BaseModel):
    step_number: int
    tool_name: str
    action: str
    status: Literal["success", "failed", "skipped"]
    latency_ms: float
    input_summary: str
    output_summary: str
    error: str | None = None


class PromptTrace(BaseModel):
    stage: str
    model: str
    mode: Literal["llm", "offline"]
    prompt_preview: str
    response_preview: str
    latency_ms: float


class MedicalCitation(BaseModel):
    source: str
    title: str
    url: str
    snippet: str
    score: float = 0.0


class RAGResult(BaseModel):
    query: str
    summary: str
    citations: list[MedicalCitation] = Field(default_factory=list)
    live_sources_used: bool = False
    cached: bool = False


class PatientMemoryEntry(BaseModel):
    memory_id: int | None = None
    patient_id: str
    memory_type: str
    content: str
    created_at: str = ""


class InteractionLog(BaseModel):
    log_id: int | None = None
    session_id: str
    patient_id: str | None = None
    user_query: str
    intent_summary: str
    plan_json: str
    tool_traces_json: str
    prompt_traces_json: str
    final_answer: str
    mode: str
    total_latency_ms: float
    created_at: str = ""


class AssistantResponse(BaseModel):
    session_id: str
    user_query: str
    patient: Patient | None = None
    plan: PlanOutput
    tool_traces: list[ToolTrace] = Field(default_factory=list)
    prompt_traces: list[PromptTrace] = Field(default_factory=list)
    history_summary: str | None = None
    appointment_result: dict[str, Any] | None = None
    record_update_result: dict[str, Any] | None = None
    rag_result: RAGResult | None = None
    memory_context: list[str] = Field(default_factory=list)
    final_answer: str
    mode: Literal["llm", "offline"] = "offline"
    total_latency_ms: float = 0.0
