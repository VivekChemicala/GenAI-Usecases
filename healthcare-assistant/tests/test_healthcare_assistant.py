from __future__ import annotations

from pathlib import Path

import pytest

from healthcare_assistant.config import Settings
from healthcare_assistant.database import HealthcareDatabase
from healthcare_assistant.evaluation import run_evaluation
from healthcare_assistant.graph import HealthcareAssistantOrchestrator
from healthcare_assistant.memory import PatientMemoryManager
from healthcare_assistant.rag import MedicalRAGPipeline


@pytest.fixture
def tmp_db(tmp_path: Path) -> HealthcareDatabase:
    return HealthcareDatabase(tmp_path / "test_healthcare.db")


@pytest.fixture
def offline_orchestrator(tmp_db: HealthcareDatabase) -> HealthcareAssistantOrchestrator:
    settings = Settings(openai_api_key="", enable_live_web_search=False)
    return HealthcareAssistantOrchestrator(
        settings=settings,
        db=tmp_db,
        enable_live_web=False,
        force_offline=True,
    )


def test_seed_data_and_patient_resolution(tmp_db: HealthcareDatabase) -> None:
    patients = tmp_db.list_patients()
    assert len(patients) >= 5
    father = tmp_db.find_patient("My 70-year-old father has chronic kidney disease.")
    assert father is not None
    assert father.patient_id == "PAT-1001"
    assert father.full_name == "Arthur Vance"

    mother = tmp_db.find_patient("Check my mother's medications")
    assert mother is not None
    assert mother.patient_id == "PAT-1002"

    by_id = tmp_db.find_patient("Review PAT-1004 history")
    assert by_id is not None
    assert by_id.full_name == "David Okafor"


def test_atomic_booking_and_cancellation(tmp_db: HealthcareDatabase) -> None:
    slots = tmp_db.get_available_slots(specialty="Nephrology")
    assert len(slots) > 0
    slot = slots[0]

    appt = tmp_db.book_appointment("PAT-1001", slot.slot_id, "CKD Stage 3b review")
    assert appt.status == "Scheduled"
    assert appt.specialty == "Nephrology"

    # Double-booking the same slot must fail
    with pytest.raises(ValueError, match="already booked"):
        tmp_db.book_appointment("PAT-1002", slot.slot_id, "Duplicate attempt")

    # Cancelling must free the slot again
    cancelled = tmp_db.update_appointment_status(appt.appointment_id, "Cancelled")
    assert cancelled is not None
    assert cancelled.status == "Cancelled"
    reopened = tmp_db.get_available_slots(specialty="Nephrology")
    assert any(s.slot_id == slot.slot_id for s in reopened)


def test_ehr_update_refreshes_faiss_memory(tmp_db: HealthcareDatabase) -> None:
    memory = PatientMemoryManager(tmp_db)
    assert memory.vector_store.count == len(tmp_db.list_patients())

    tmp_db.add_medical_record(
        patient_id="PAT-1001",
        record_type="lab",
        title="Bicarbonate Panel",
        details="Serum bicarbonate 21 mEq/L, mild metabolic acidosis monitored.",
        is_alert=False,
    )
    refreshed = memory.refresh_patient_summary("PAT-1001")
    assert refreshed is not None
    assert "Bicarbonate Panel" in refreshed

    matches = memory.vector_store.search("bicarbonate metabolic acidosis", top_k=1)
    assert matches
    assert matches[0][0].metadata["patient_id"] == "PAT-1001"


def test_rag_pipeline_curated_medline_who_retrieval() -> None:
    rag = MedicalRAGPipeline(enable_live_web=False)
    res = rag.search_and_retrieve("chronic kidney disease SGLT2 latest treatments", top_k=3)
    assert len(res.citations) >= 2
    assert any("MedlinePlus" in c.source or "WHO" in c.source for c in res.citations)
    assert "SGLT2" in res.summary or "kidney" in res.summary.lower()

    # Second call should hit cache
    res_cached = rag.search_and_retrieve("chronic kidney disease SGLT2 latest treatments", top_k=3)
    assert res_cached.cached is True


def test_capstone_sample_scenario_end_to_end(
    offline_orchestrator: HealthcareAssistantOrchestrator,
) -> None:
    query = (
        "My 70-year-old father has chronic kidney disease. "
        "I want to book a nephrologist for him. Also, can you summarize latest treatment methods?"
    )
    resp = offline_orchestrator.run(query, session_id="test-capstone")

    assert resp.patient is not None
    assert resp.patient.patient_id == "PAT-1001"
    planned_actions = [sg.action for sg in resp.plan.sub_goals]
    assert planned_actions == [
        "retrieve_history",
        "book_appointment",
        "search_medical_info",
    ]
    assert all(t.status == "success" for t in resp.tool_traces)

    # Booking verified in DB and honors morning preference from memory
    assert resp.appointment_result is not None
    assert resp.appointment_result["status"] == "booked"
    booked = resp.appointment_result["appointment"]
    assert booked["specialty"] == "Nephrology"
    assert booked["slot_time"] < "12:00"

    # Clinical history + alerts + RAG treatment summary present in final answer
    assert "Arthur Vance" in resp.final_answer
    assert "NSAID" in resp.final_answer
    assert booked["appointment_id"] in resp.final_answer
    assert resp.rag_result is not None and len(resp.rag_result.citations) >= 1

    # Interaction and tool logs persisted
    logs = offline_orchestrator.db.list_interaction_logs(limit=5)
    assert len(logs) == 1
    metrics = offline_orchestrator.db.get_tool_metrics()
    assert len(metrics) == 3
    assert all(m["success_rate"] == 100.0 for m in metrics)


def test_chat_ehr_record_update_and_appointment_cancel(
    offline_orchestrator: HealthcareAssistantOrchestrator,
) -> None:
    upd = offline_orchestrator.run(
        "Add allergy record for Arthur Vance: severe sulfa rash.",
        session_id="test-upd",
    )
    assert upd.record_update_result is not None
    assert upd.record_update_result["status"] == "updated"
    assert upd.record_update_result["record_type"] == "allergy"

    cancel = offline_orchestrator.run(
        "Cancel appointment APT-100001 for Elena Vance.",
        session_id="test-cancel",
    )
    assert cancel.appointment_result is not None
    assert cancel.appointment_result["status"] == "cancelled"


def test_offline_evaluation_suite() -> None:
    summary = run_evaluation(offline=True, enable_live_web=False, save_path=None)
    assert summary["total_cases"] == 10
    m = summary["metrics"]
    assert m["patient_resolution_rate"] == 100.0
    assert m["booking_success_rate"] == 100.0
    assert m["tool_success_rate"] == 100.0
    assert m["planner_action_recall"] >= 90.0
    assert m["qa_eval_accuracy"] >= 90.0
