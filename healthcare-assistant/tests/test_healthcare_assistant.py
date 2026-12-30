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


def test_review_regressions_planner_and_database(
    tmp_db: HealthcareDatabase,
    offline_orchestrator: HealthcareAssistantOrchestrator,
) -> None:
    # 1. "Show scheduled appointments" must only list, never book
    resp_list = offline_orchestrator.run(
        "Show scheduled appointments for Elena Vance.", session_id="reg-list"
    )
    assert [sg.action for sg in resp_list.plan.sub_goals] == ["list_appointments"]

    # 2. "Book a kidney specialist" must NOT match "kid" -> Sofia when Arthur is active
    assert tmp_db.find_patient("Book a kidney specialist") is None
    resp_kidney = offline_orchestrator.run(
        "Book a kidney specialist",
        session_id="reg-kidney",
        active_patient_id="PAT-1001",
    )
    assert resp_kidney.patient is not None
    assert resp_kidney.patient.patient_id == "PAT-1001"

    # 3. Explicit specialist title overrides background clinical condition
    resp_neuro = offline_orchestrator.run(
        "Book a neurologist for Arthur Vance who has chronic kidney disease.",
        session_id="reg-neuro",
    )
    assert resp_neuro.appointment_result is not None
    assert resp_neuro.appointment_result["appointment"]["specialty"] == "Neurology"

    # 4. Lab record with mg/dL must be classified as 'lab', not 'medication'
    resp_lab = offline_orchestrator.run(
        "Add lab record for Arthur Vance: serum creatinine 1.85 mg/dL.",
        session_id="reg-lab",
    )
    assert resp_lab.record_update_result is not None
    assert resp_lab.record_update_result["record_type"] == "lab"

    # 5. Rescheduling cancels old visit AND books a replacement
    resp_resched = offline_orchestrator.run(
        "Reschedule appointment APT-100001 for Elena Vance.",
        session_id="reg-resched",
    )
    actions = [sg.action for sg in resp_resched.plan.sub_goals]
    assert "cancel_appointment" in actions and "book_appointment" in actions
    assert resp_resched.appointment_result is not None
    assert resp_resched.appointment_result["status"] == "booked"

    # 6. Cancelled appointment cannot re-release or reclaim a slot after it is rebooked
    slots = tmp_db.get_available_slots(specialty="Cardiology")
    slot_id = slots[0].slot_id
    first = tmp_db.book_appointment("PAT-1001", slot_id, "First booking")
    tmp_db.update_appointment_status(first.appointment_id, "Cancelled")
    second = tmp_db.book_appointment("PAT-1003", slot_id, "Rebooked slot")
    # Re-cancelling old visit must NOT release second's slot
    tmp_db.update_appointment_status(first.appointment_id, "Cancelled")
    assert all(s.slot_id != slot_id for s in tmp_db.get_available_slots(specialty="Cardiology"))
    # Reverting old visit back to Scheduled must raise ValueError
    with pytest.raises(ValueError, match="no longer available"):
        tmp_db.update_appointment_status(first.appointment_id, "Scheduled")
    assert second.status == "Scheduled"

    # 7. Past-date slots are excluded from discovery and rejected on booking
    with tmp_db._connect() as conn:
        conn.execute(
            "INSERT INTO doctor_slots (slot_id, doctor_id, slot_date, slot_time, is_booked) "
            "VALUES ('SLOT-PAST-1', 'DOC-201', '2020-01-01', '09:00', 0)"
        )
    assert all(s.slot_id != "SLOT-PAST-1" for s in tmp_db.get_available_slots(limit=200))
    with pytest.raises(ValueError, match="in the past"):
        tmp_db.book_appointment("PAT-1001", "SLOT-PAST-1", "Expired slot test")

    # 8. "Process the cancellation of appointment ..." must cancel, not book
    cardio_slot = tmp_db.get_available_slots(specialty="Cardiology")[0]
    cardio_appt = tmp_db.book_appointment("PAT-1002", cardio_slot.slot_id, "Cardio consult")
    resp_cancel_noun = offline_orchestrator.run(
        f"Process the cancellation of appointment {cardio_appt.appointment_id} for Elena Vance.",
        session_id="reg-cancel-noun",
    )
    assert [sg.action for sg in resp_cancel_noun.plan.sub_goals] == ["cancel_appointment"]
    assert resp_cancel_noun.appointment_result["status"] == "cancelled"

    # 9. "Add medication: potassium chloride" must be classified as 'medication', not 'lab'
    resp_med = offline_orchestrator.run(
        "Add medication for Arthur Vance: potassium chloride 10 mEq daily.",
        session_id="reg-med-potassium",
    )
    assert resp_med.record_update_result is not None
    assert resp_med.record_update_result["record_type"] == "medication"

    # 10. Reschedule with mistyped appointment ID must NOT create an extra booking
    before_count = len(tmp_db.list_appointments(patient_id="PAT-1002", status="Scheduled"))
    resp_bad_resched = offline_orchestrator.run(
        "Reschedule appointment APT-NOPE99 for Elena Vance.",
        session_id="reg-bad-resched",
    )
    assert len(tmp_db.list_appointments(patient_id="PAT-1002", status="Scheduled")) == before_count
    assert any(t.action == "book_appointment" and t.status == "failed" for t in resp_bad_resched.tool_traces)

    # 11. Rescheduling a Cardiology visit for Elena (whose primary condition is Diabetes)
    #     must preserve Cardiology specialty AND pick a different slot
    orig_cardio = tmp_db.book_appointment(
        "PAT-1002", tmp_db.get_available_slots(specialty="Cardiology")[0].slot_id, "Echo review"
    )
    resp_move = offline_orchestrator.run(
        f"Reschedule appointment {orig_cardio.appointment_id} for Elena Vance.",
        session_id="reg-move-cardio",
    )
    assert resp_move.appointment_result is not None
    assert resp_move.appointment_result["status"] == "booked"
    moved = resp_move.appointment_result["appointment"]
    assert moved["specialty"] == "Cardiology"
    assert moved["slot_id"] != orig_cardio.slot_id

    # 12. "Show cancelled appointments" must only list, never cancel an active visit
    active_before = len(tmp_db.list_appointments(patient_id="PAT-1002", status="Scheduled"))
    resp_show_cancelled = offline_orchestrator.run(
        "Show cancelled appointments for Elena Vance.",
        session_id="reg-show-cancelled",
    )
    assert [sg.action for sg in resp_show_cancelled.plan.sub_goals] == ["list_appointments"]
    assert len(tmp_db.list_appointments(patient_id="PAT-1002", status="Scheduled")) == active_before

    # 13. Precaution to avoid a prescribed medication must be flagged as an alert
    resp_avoid = offline_orchestrator.run(
        "Add note for Arthur Vance: avoid prescribed NSAID medication.",
        session_id="reg-avoid-med",
    )
    assert resp_avoid.record_update_result["record_type"] == "alert"
    assert resp_avoid.record_update_result["is_alert"] is True

    # 14. Explicit lab entry mentioning a medication and "add labwork" must be filed as 'lab'
    resp_lab_med = offline_orchestrator.run(
        "Add lab result for Arthur Vance: trough level checked after medication.",
        session_id="reg-lab-med",
    )
    assert resp_lab_med.record_update_result["record_type"] == "lab"

    resp_labwork = offline_orchestrator.run(
        "Add labwork for Arthur Vance: panel stable.",
        session_id="reg-labwork",
    )
    assert resp_labwork.record_update_result["record_type"] == "lab"


def test_llm_reschedule_without_flag_excludes_cancelled_slot(
    tmp_db: HealthcareDatabase, offline_orchestrator: HealthcareAssistantOrchestrator
) -> None:
    """When an LLM planner emits cancel_appointment + book_appointment without is_reschedule,
    graph execution must still exclude the cancelled slot so the visit actually moves."""
    from healthcare_assistant.models import PlanOutput, SubGoal

    neph_slot = tmp_db.get_available_slots(specialty="Nephrology")[0]
    orig = tmp_db.book_appointment("PAT-1001", neph_slot.slot_id, "CKD follow-up")
    patient = tmp_db.get_patient("PAT-1001")
    plan = PlanOutput(
        intent_summary="Reschedule Nephrology visit",
        sub_goals=[
            SubGoal(
                step_number=1,
                action="cancel_appointment",
                tool_name="doctor_schedule_api",
                description="Cancel existing appointment",
                parameters={"appointment_id": orig.appointment_id},
            ),
            SubGoal(
                step_number=2,
                action="book_appointment",
                tool_name="doctor_schedule_api",
                description="Book a different morning slot",
                parameters={"specialty": "Nephrology"},  # intentionally omits is_reschedule
            ),
        ],
    )
    out = offline_orchestrator._node_execute_subgoals(
        {
            "user_query": f"Reschedule {orig.appointment_id} to a different morning slot",
            "patient": patient,
            "plan": plan,
            "memory_context": [],
            "tool_traces": [],
            "prompt_traces": [],
        }
    )
    assert out["appointment_result"]["status"] == "booked"
    new_appt = out["appointment_result"]["appointment"]
    assert new_appt["slot_id"] != orig.slot_id


def test_runtime_evaluation_path_is_separate_from_docs_baseline(tmp_path: Path) -> None:
    from healthcare_assistant.evaluation import (
        DEFAULT_RESULTS_PATH,
        RUNTIME_RESULTS_PATH,
        run_evaluation,
    )

    assert RUNTIME_RESULTS_PATH != DEFAULT_RESULTS_PATH
    assert RUNTIME_RESULTS_PATH.parent.name == "runtime"

    before_baseline = (
        DEFAULT_RESULTS_PATH.read_text(encoding="utf-8")
        if DEFAULT_RESULTS_PATH.exists()
        else None
    )
    custom_out = tmp_path / "runtime_eval.json"
    run_evaluation(offline=True, enable_live_web=False, save_path=custom_out)
    assert custom_out.exists()
    if before_baseline is not None:
        assert DEFAULT_RESULTS_PATH.read_text(encoding="utf-8") == before_baseline


