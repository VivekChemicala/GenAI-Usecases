from __future__ import annotations

from healthcare_assistant.database import HealthcareDatabase
from healthcare_assistant.models import MedicalRecord, Patient
from healthcare_assistant.vector_store import FaissVectorStore, LocalHashedEmbedder, OpenAIEmbedder


class PatientMemoryManager:
    """Combines SQLite long-term patient memory with a FAISS vector store of patient summaries."""

    def __init__(
        self,
        db: HealthcareDatabase,
        embedder: LocalHashedEmbedder | OpenAIEmbedder | None = None,
    ) -> None:
        self.db = db
        self.vector_store = FaissVectorStore(embedder or LocalHashedEmbedder())
        self.index_all_patients()

    def build_patient_summary_text(
        self, patient: Patient, records: list[MedicalRecord]
    ) -> str:
        alerts = [r for r in records if r.is_alert]
        diagnoses = [r for r in records if r.record_type == "diagnosis"]
        meds = [r for r in records if r.record_type == "medication"]
        labs = [r for r in records if r.record_type == "lab"]
        notes = [r for r in records if r.record_type in ("note", "allergy")]

        lines = [
            f"Patient: {patient.full_name} ({patient.patient_id}), Age {patient.age}, {patient.sex}, Relationship: {patient.relationship_tag}.",
            f"Primary Condition: {patient.primary_condition}. Blood Type: {patient.blood_type}.",
            f"Allergies: {', '.join(patient.allergies) if patient.allergies else 'None documented'}.",
        ]
        if diagnoses:
            lines.append(
                "Diagnoses: " + "; ".join(f"{r.title} ({r.details})" for r in diagnoses)
            )
        if meds:
            lines.append(
                "Active Treatments/Medications: "
                + "; ".join(f"{r.title}: {r.details}" for r in meds)
            )
        if labs:
            lines.append(
                "Recent Labs: " + "; ".join(f"{r.title}: {r.details}" for r in labs)
            )
        if alerts:
            lines.append(
                "Clinical Alerts: " + "; ".join(f"{r.title}: {r.details}" for r in alerts)
            )
        if notes:
            lines.append(
                "Additional Notes: " + "; ".join(f"{r.title}: {r.details}" for r in notes)
            )
        return "\n".join(lines)

    def index_all_patients(self) -> int:
        patients = self.db.list_patients()
        items = []
        for p in patients:
            records = self.db.get_medical_records(p.patient_id)
            summary = self.build_patient_summary_text(p, records)
            items.append(
                (
                    f"patient:{p.patient_id}",
                    summary,
                    {
                        "patient_id": p.patient_id,
                        "full_name": p.full_name,
                        "relationship_tag": p.relationship_tag,
                        "primary_condition": p.primary_condition,
                    },
                )
            )
        self.vector_store.upsert_many(items)
        return len(items)

    def refresh_patient_summary(self, patient_id: str) -> str | None:
        patient = self.db.get_patient(patient_id)
        if not patient:
            return None
        records = self.db.get_medical_records(patient_id)
        summary = self.build_patient_summary_text(patient, records)
        self.vector_store.upsert(
            f"patient:{patient.patient_id}",
            summary,
            {
                "patient_id": patient.patient_id,
                "full_name": patient.full_name,
                "relationship_tag": patient.relationship_tag,
                "primary_condition": patient.primary_condition,
            },
        )
        return summary

    def semantic_find_patient(self, query: str) -> Patient | None:
        matches = self.vector_store.search(query, top_k=1)
        if not matches:
            return None
        doc, score = matches[0]
        if score < 0.15:
            return None
        patient_id = doc.metadata.get("patient_id")
        return self.db.get_patient(patient_id) if patient_id else None

    def retrieve_context(
        self, patient_id: str, query: str, top_k: int = 3
    ) -> list[str]:
        context_lines: list[str] = []
        mem_entries = self.db.get_memory_entries(patient_id, limit=8)
        for m in mem_entries:
            context_lines.append(f"[{m.memory_type}] {m.content}")

        vec_matches = self.vector_store.search(
            query,
            top_k=top_k,
            filter_fn=lambda meta: meta.get("patient_id") == patient_id,
        )
        for doc, score in vec_matches:
            context_lines.append(
                f"[FAISS Patient Summary | score={score:.2f}] {doc.text}"
            )
        return context_lines

    def record_interaction_memory(
        self, patient_id: str, memory_type: str, content: str
    ) -> None:
        if not content.strip():
            return
        self.db.add_memory_entry(patient_id, memory_type, content)
