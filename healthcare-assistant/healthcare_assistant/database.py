from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from healthcare_assistant.models import (
    Appointment,
    AppointmentStatus,
    Doctor,
    DoctorSlot,
    InteractionLog,
    MedicalRecord,
    Patient,
    PatientMemoryEntry,
    RecordType,
    ToolTrace,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class HealthcareDatabase:
    """SQLite persistence for synthetic EHR records, doctor schedules, memory, and LLMOps logs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_if_empty()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS patients (
                    patient_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    age INTEGER NOT NULL,
                    sex TEXT NOT NULL,
                    relationship_tag TEXT NOT NULL DEFAULT 'self',
                    primary_condition TEXT NOT NULL DEFAULT '',
                    blood_type TEXT NOT NULL DEFAULT 'Unknown',
                    emergency_contact TEXT NOT NULL DEFAULT '',
                    allergies_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS medical_records (
                    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT NOT NULL,
                    record_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    details TEXT NOT NULL,
                    is_alert INTEGER NOT NULL DEFAULT 0,
                    recorded_by TEXT NOT NULL DEFAULT 'Attendant',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS doctors (
                    doctor_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    specialty TEXT NOT NULL,
                    department TEXT NOT NULL,
                    location TEXT NOT NULL,
                    rating REAL NOT NULL DEFAULT 4.8,
                    bio TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS doctor_slots (
                    slot_id TEXT PRIMARY KEY,
                    doctor_id TEXT NOT NULL,
                    slot_date TEXT NOT NULL,
                    slot_time TEXT NOT NULL,
                    is_booked INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (doctor_id) REFERENCES doctors(doctor_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS appointments (
                    appointment_id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL,
                    doctor_id TEXT NOT NULL,
                    slot_id TEXT NOT NULL,
                    slot_date TEXT NOT NULL,
                    slot_time TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Scheduled',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE,
                    FOREIGN KEY (doctor_id) REFERENCES doctors(doctor_id) ON DELETE CASCADE,
                    FOREIGN KEY (slot_id) REFERENCES doctor_slots(slot_id) ON DELETE CASCADE
                );

                CREATE UNIQUE INDEX IF NOT EXISTS idx_appointments_active_slot
                ON appointments(slot_id)
                WHERE status = 'Scheduled';

                CREATE TABLE IF NOT EXISTS patient_memory (
                    memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS interaction_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    patient_id TEXT,
                    user_query TEXT NOT NULL,
                    intent_summary TEXT NOT NULL,
                    plan_json TEXT NOT NULL,
                    tool_traces_json TEXT NOT NULL,
                    prompt_traces_json TEXT NOT NULL,
                    final_answer TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tool_logs (
                    tool_log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    action TEXT NOT NULL,
                    status TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    error TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )

    def _seed_if_empty(self) -> None:
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
            if count > 0:
                return

            now = _utc_now()
            patients = [
                (
                    "PAT-1001",
                    "Arthur Vance",
                    70,
                    "Male",
                    "father",
                    "Chronic Kidney Disease (Stage 3b)",
                    "O+",
                    "Maya Vance (Daughter) - 555-0101 [synthetic]",
                    json.dumps(["NSAIDs (Ibuprofen, Naproxen)", "Iodinated Contrast Dye (Mild)"]),
                    now,
                ),
                (
                    "PAT-1002",
                    "Elena Vance",
                    66,
                    "Female",
                    "mother",
                    "Type 2 Diabetes Mellitus",
                    "A+",
                    "Maya Vance (Daughter) - 555-0101 [synthetic]",
                    json.dumps(["Penicillin"]),
                    now,
                ),
                (
                    "PAT-1003",
                    "Maya Vance",
                    42,
                    "Female",
                    "self",
                    "Essential Hypertension & Migraine",
                    "A+",
                    "David Okafor (Spouse) - 555-0102 [synthetic]",
                    json.dumps(["Sulfa Drugs"]),
                    now,
                ),
                (
                    "PAT-1004",
                    "David Okafor",
                    58,
                    "Male",
                    "spouse",
                    "Atrial Fibrillation & Heart Failure (HFpEF)",
                    "B+",
                    "Maya Vance (Spouse) - 555-0101 [synthetic]",
                    json.dumps(["Aspirin (GI intolerance)"]),
                    now,
                ),
                (
                    "PAT-1005",
                    "Sofia Morales",
                    11,
                    "Female",
                    "child",
                    "Moderate Persistent Asthma",
                    "O-",
                    "Carlos Morales (Father) - 555-0103 [synthetic]",
                    json.dumps(["Peanuts", "Dust Mites"]),
                    now,
                ),
            ]
            conn.executemany(
                """
                INSERT INTO patients (
                    patient_id, full_name, age, sex, relationship_tag,
                    primary_condition, blood_type, emergency_contact, allergies_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                patients,
            )

            records = [
                # PAT-1001: Arthur Vance (70yo father with CKD Stage 3b)
                (
                    "PAT-1001",
                    "diagnosis",
                    "Chronic Kidney Disease Stage 3b",
                    "Diagnosed 2023. Progressive decline in eGFR from 48 to 37 mL/min/1.73m2; moderate albuminuria (UACR 180 mg/g).",
                    1,
                    "Dr. Priya Nair",
                    now,
                    now,
                ),
                (
                    "PAT-1001",
                    "diagnosis",
                    "Hypertension & Type 2 Diabetes",
                    "Long-standing hypertension (target BP <130/80 mmHg) and well-controlled Type 2 diabetes (HbA1c 6.9%).",
                    0,
                    "Dr. Samuel Brooks",
                    now,
                    now,
                ),
                (
                    "PAT-1001",
                    "medication",
                    "Losartan 50 mg daily + Empagliflozin 10 mg daily",
                    "ARB for renoprotection and BP control; SGLT2 inhibitor initiated 6 months ago for CKD progression reduction. Also on Atorvastatin 20 mg.",
                    0,
                    "Dr. Priya Nair",
                    now,
                    now,
                ),
                (
                    "PAT-1001",
                    "lab",
                    "Renal Panel (Recent)",
                    "eGFR: 37 mL/min/1.73m2 (low), Serum Creatinine: 1.85 mg/dL (high), Potassium: 5.1 mEq/L (borderline high), UACR: 180 mg/g.",
                    1,
                    "Central Lab [synthetic]",
                    now,
                    now,
                ),
                (
                    "PAT-1001",
                    "alert",
                    "Nephrotoxin & Hyperkalemia Precaution",
                    "STRICT AVOIDANCE of NSAIDs (ibuprofen, naproxen). Monitor serum potassium closely; adjust renally cleared doses.",
                    1,
                    "Clinical Decision Support",
                    now,
                    now,
                ),
                # PAT-1002: Elena Vance
                (
                    "PAT-1002",
                    "diagnosis",
                    "Type 2 Diabetes Mellitus with Peripheral Neuropathy",
                    "Diagnosed 2018. Mild tingling in both feet; annual retinal exam normal.",
                    0,
                    "Dr. Hannah Cho",
                    now,
                    now,
                ),
                (
                    "PAT-1002",
                    "medication",
                    "Metformin ER 1000 mg daily + Semaglutide 0.5 mg weekly",
                    "Good glycemic response; tolerating GLP-1 RA well without GI distress.",
                    0,
                    "Dr. Hannah Cho",
                    now,
                    now,
                ),
                (
                    "PAT-1002",
                    "lab",
                    "Glycemic Panel",
                    "HbA1c: 7.4% (target <7.0%), Fasting Glucose: 138 mg/dL, eGFR: 74 mL/min/1.73m2.",
                    0,
                    "Central Lab [synthetic]",
                    now,
                    now,
                ),
                (
                    "PAT-1002",
                    "allergy",
                    "Penicillin Allergy",
                    "Documented urticarial rash with amoxicillin in 2015; use non-beta-lactam alternatives when indicated.",
                    1,
                    "Nurse Attendant",
                    now,
                    now,
                ),
                # PAT-1003: Maya Vance
                (
                    "PAT-1003",
                    "diagnosis",
                    "Essential Hypertension & Episodic Migraine",
                    "Home BP averages 134/84 mmHg; 2-3 migraine episodes per month triggered by poor sleep.",
                    0,
                    "Dr. Samuel Brooks",
                    now,
                    now,
                ),
                (
                    "PAT-1003",
                    "medication",
                    "Amlodipine 5 mg daily + Sumatriptan 50 mg PRN",
                    "Well tolerated; instructed to limit triptan use to <=9 days/month.",
                    0,
                    "Dr. Samuel Brooks",
                    now,
                    now,
                ),
                # PAT-1004: David Okafor
                (
                    "PAT-1004",
                    "diagnosis",
                    "Paroxysmal Atrial Fibrillation & HFpEF",
                    "CHA2DS2-VASc score 3. Echocardiogram shows LVEF 55% with Grade II diastolic dysfunction.",
                    1,
                    "Dr. Marcus Alvarez",
                    now,
                    now,
                ),
                (
                    "PAT-1004",
                    "medication",
                    "Apixaban 5 mg BID + Metoprolol Succinate 50 mg daily + Dapagliflozin 10 mg daily",
                    "Rate controlled (HR 68 bpm). Anticoagulation adherence verified.",
                    0,
                    "Dr. Marcus Alvarez",
                    now,
                    now,
                ),
                (
                    "PAT-1004",
                    "alert",
                    "Anticoagulation Bleeding Precaution",
                    "Patient is on Apixaban; avoid concurrent NSAIDs or aspirin unless cardiologist approves.",
                    1,
                    "Clinical Decision Support",
                    now,
                    now,
                ),
                # PAT-1005: Sofia Morales
                (
                    "PAT-1005",
                    "diagnosis",
                    "Moderate Persistent Asthma",
                    "Exercise- and allergen-induced wheezing; no ER visits in past 12 months.",
                    0,
                    "Dr. Rachel Kim",
                    now,
                    now,
                ),
                (
                    "PAT-1005",
                    "medication",
                    "Budesonide-Formoterol 80/4.5 mcg inhaler + Albuterol rescue inhaler",
                    "Uses spacer; asthma action plan updated for school nurse.",
                    0,
                    "Dr. Rachel Kim",
                    now,
                    now,
                ),
                (
                    "PAT-1005",
                    "alert",
                    "Severe Peanut Allergy",
                    "Carries epinephrine auto-injector (0.15 mg) at all times.",
                    1,
                    "Dr. Rachel Kim",
                    now,
                    now,
                ),
            ]
            conn.executemany(
                """
                INSERT INTO medical_records (
                    patient_id, record_type, title, details, is_alert, recorded_by, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )

            doctors = [
                (
                    "DOC-201",
                    "Dr. Priya Nair",
                    "Nephrology",
                    "Renal & Hypertension Center",
                    "Building B, Suite 310",
                    4.9,
                    "Board-certified nephrologist specializing in chronic kidney disease, diabetic nephropathy, and electrolyte disorders.",
                ),
                (
                    "DOC-202",
                    "Dr. Owen Bennett",
                    "Nephrology",
                    "Renal & Hypertension Center",
                    "Building B, Suite 314",
                    4.8,
                    "Nephrologist focused on geriatric CKD care, dialysis planning, and resistant hypertension.",
                ),
                (
                    "DOC-203",
                    "Dr. Marcus Alvarez",
                    "Cardiology",
                    "Heart & Vascular Institute",
                    "Building A, Suite 205",
                    4.9,
                    "Cardiologist specializing in heart failure, arrhythmias, and preventive cardiology.",
                ),
                (
                    "DOC-204",
                    "Dr. Hannah Cho",
                    "Endocrinology",
                    "Metabolic & Diabetes Clinic",
                    "Building C, Suite 120",
                    4.8,
                    "Endocrinologist treating Type 2 diabetes, thyroid disorders, and metabolic syndrome.",
                ),
                (
                    "DOC-205",
                    "Dr. Rachel Kim",
                    "Pulmonology",
                    "Respiratory & Allergy Center",
                    "Building C, Suite 240",
                    4.9,
                    "Pulmonologist managing pediatric/adult asthma, COPD, and allergic airway disease.",
                ),
                (
                    "DOC-206",
                    "Dr. Samuel Brooks",
                    "Internal Medicine",
                    "Primary Care Pavilion",
                    "Building A, Suite 102",
                    4.7,
                    "Internist coordinating multi-morbidity chronic care and preventive medicine.",
                ),
                (
                    "DOC-207",
                    "Dr. Nisha Patel",
                    "Neurology",
                    "Neuroscience Center",
                    "Building B, Suite 402",
                    4.8,
                    "Neurologist specializing in migraine, neuropathy, and cerebrovascular prevention.",
                ),
            ]
            conn.executemany(
                """
                INSERT INTO doctors (doctor_id, full_name, specialty, department, location, rating, bio)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                doctors,
            )

            # Generate upcoming 5 weekdays of slots for each doctor
            today = date.today()
            slot_times = ["09:30", "11:00", "14:00", "15:30"]
            slots: list[tuple[str, str, str, str, int]] = []
            for doc in doctors:
                doc_id = doc[0]
                for day_offset in range(1, 6):
                    slot_day = (today + timedelta(days=day_offset)).isoformat()
                    for idx, t in enumerate(slot_times):
                        slot_id = f"SLOT-{doc_id}-{day_offset}-{idx+1}"
                        slots.append((slot_id, doc_id, slot_day, t, 0))
            conn.executemany(
                """
                INSERT INTO doctor_slots (slot_id, doctor_id, slot_date, slot_time, is_booked)
                VALUES (?, ?, ?, ?, ?)
                """,
                slots,
            )

            # Seed two existing appointments so dashboards show active schedules immediately
            seed_appts = [
                (
                    "APT-100001",
                    "PAT-1002",
                    "DOC-204",
                    "SLOT-DOC-204-2-1",
                    (today + timedelta(days=2)).isoformat(),
                    "09:30",
                    "Quarterly HbA1c review and neuropathy follow-up",
                    "Scheduled",
                    now,
                ),
                (
                    "APT-100002",
                    "PAT-1004",
                    "DOC-203",
                    "SLOT-DOC-203-3-2",
                    (today + timedelta(days=3)).isoformat(),
                    "11:00",
                    "Atrial fibrillation rate control and echocardiogram review",
                    "Scheduled",
                    now,
                ),
            ]
            for appt in seed_appts:
                conn.execute(
                    """
                    INSERT INTO appointments (
                        appointment_id, patient_id, doctor_id, slot_id,
                        slot_date, slot_time, reason, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    appt,
                )
                conn.execute(
                    "UPDATE doctor_slots SET is_booked = 1 WHERE slot_id = ?",
                    (appt[3],),
                )

            # Seed initial long-term memory entries
            memories = [
                (
                    "PAT-1001",
                    "clinical_preference",
                    "Prefers morning appointments before noon; daughter Maya Vance coordinates scheduling and care summaries.",
                    now,
                ),
                (
                    "PAT-1001",
                    "care_alert",
                    "CKD Stage 3b with borderline potassium (5.1 mEq/L); always highlight NSAID avoidance in summaries.",
                    now,
                ),
                (
                    "PAT-1002",
                    "clinical_preference",
                    "Prefers Dr. Hannah Cho for endocrinology follow-ups.",
                    now,
                ),
            ]
            conn.executemany(
                """
                INSERT INTO patient_memory (patient_id, memory_type, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                memories,
            )

    # ---- Patients ----

    @staticmethod
    def _row_to_patient(row: sqlite3.Row) -> Patient:
        return Patient(
            patient_id=row["patient_id"],
            full_name=row["full_name"],
            age=row["age"],
            sex=row["sex"],
            relationship_tag=row["relationship_tag"],
            primary_condition=row["primary_condition"],
            blood_type=row["blood_type"],
            emergency_contact=row["emergency_contact"],
            allergies=json.loads(row["allergies_json"] or "[]"),
            created_at=row["created_at"],
        )

    def list_patients(self) -> list[Patient]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM patients ORDER BY patient_id").fetchall()
            return [self._row_to_patient(r) for r in rows]

    def get_patient(self, patient_id: str) -> Patient | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM patients WHERE patient_id = ?", (patient_id,)
            ).fetchone()
            return self._row_to_patient(row) if row else None

    def find_patient(self, text: str) -> Patient | None:
        """Resolve a patient from natural language (ID, name, relationship tag, or age+condition)."""
        if not text:
            return None
        lower = text.lower()
        patients = self.list_patients()

        # 1. Direct ID match
        for p in patients:
            if p.patient_id.lower() in lower:
                return p

        # 2. Full name or first name match
        for p in patients:
            if p.full_name.lower() in lower:
                return p
        for p in patients:
            first_name = p.full_name.split()[0].lower()
            if len(first_name) >= 3 and re.search(rf"\b{re.escape(first_name)}\b", lower):
                return p

        # 3. Relationship tag synonyms (word-boundary matched so e.g. 'kid' never matches 'kidney')
        rel_map = {
            "father": ("father", "dad", "papa"),
            "mother": ("mother", "mom", "mama"),
            "spouse": ("husband", "spouse", "partner"),
            "child": ("daughter", "child", "kid", "11-year-old"),
            "self": ("myself", "my own"),
        }
        for rel, keywords in rel_map.items():
            if any(re.search(rf"\b{re.escape(k)}\b", lower) for k in keywords):
                for p in patients:
                    if p.relationship_tag.lower() == rel:
                        return p

        # 4. Condition + age heuristic
        for p in patients:
            if str(p.age) in lower and any(
                tok in lower
                for tok in p.primary_condition.lower().replace("(", "").replace(")", "").split()
                if len(tok) > 4
            ):
                return p

        return None

    # ---- Medical Records ----

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MedicalRecord:
        return MedicalRecord(
            record_id=row["record_id"],
            patient_id=row["patient_id"],
            record_type=row["record_type"],
            title=row["title"],
            details=row["details"],
            is_alert=bool(row["is_alert"]),
            recorded_by=row["recorded_by"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get_medical_records(self, patient_id: str) -> list[MedicalRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM medical_records
                WHERE patient_id = ?
                ORDER BY is_alert DESC, record_id DESC
                """,
                (patient_id,),
            ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def add_medical_record(
        self,
        patient_id: str,
        record_type: RecordType,
        title: str,
        details: str,
        is_alert: bool = False,
        recorded_by: str = "Attendant",
    ) -> MedicalRecord:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO medical_records (
                    patient_id, record_type, title, details, is_alert, recorded_by, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (patient_id, record_type, title.strip(), details.strip(), int(is_alert), recorded_by, now, now),
            )
            record_id = cur.lastrowid
            # Sync allergy list on patient if record_type == 'allergy'
            if record_type == "allergy":
                row = conn.execute(
                    "SELECT allergies_json FROM patients WHERE patient_id = ?",
                    (patient_id,),
                ).fetchone()
                if row:
                    allergies = json.loads(row["allergies_json"] or "[]")
                    if title.strip() not in allergies:
                        allergies.append(title.strip())
                        conn.execute(
                            "UPDATE patients SET allergies_json = ? WHERE patient_id = ?",
                            (json.dumps(allergies), patient_id),
                        )
            row = conn.execute(
                "SELECT * FROM medical_records WHERE record_id = ?", (record_id,)
            ).fetchone()
            return self._row_to_record(row)

    def update_medical_record(
        self,
        record_id: int,
        title: str,
        details: str,
        is_alert: bool,
    ) -> MedicalRecord | None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE medical_records
                SET title = ?, details = ?, is_alert = ?, updated_at = ?
                WHERE record_id = ?
                """,
                (title.strip(), details.strip(), int(is_alert), now, record_id),
            )
            row = conn.execute(
                "SELECT * FROM medical_records WHERE record_id = ?", (record_id,)
            ).fetchone()
            return self._row_to_record(row) if row else None

    # ---- Doctors & Appointments ----

    def list_doctors(self, specialty: str | None = None) -> list[Doctor]:
        with self._connect() as conn:
            if specialty:
                rows = conn.execute(
                    "SELECT * FROM doctors WHERE LOWER(specialty) LIKE ? ORDER BY rating DESC, doctor_id",
                    (f"%{specialty.lower()}%",),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM doctors ORDER BY specialty, doctor_id"
                ).fetchall()
            return [Doctor(**dict(r)) for r in rows]

    def get_available_slots(
        self,
        specialty: str | None = None,
        doctor_id: str | None = None,
        preferred_date: str | None = None,
        limit: int = 20,
    ) -> list[DoctorSlot]:
        today_iso = date.today().isoformat()
        query = """
            SELECT s.slot_id, s.doctor_id, d.full_name AS doctor_name, d.specialty,
                   s.slot_date, s.slot_time, s.is_booked
            FROM doctor_slots s
            JOIN doctors d ON d.doctor_id = s.doctor_id
            WHERE s.is_booked = 0 AND s.slot_date >= ?
        """
        params: list[Any] = [today_iso]
        if specialty:
            query += " AND LOWER(d.specialty) LIKE ?"
            params.append(f"%{specialty.lower()}%")
        if doctor_id:
            query += " AND s.doctor_id = ?"
            params.append(doctor_id)
        if preferred_date:
            query += " AND s.slot_date = ?"
            params.append(preferred_date)
        query += " ORDER BY s.slot_date ASC, s.slot_time ASC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [
                DoctorSlot(
                    slot_id=r["slot_id"],
                    doctor_id=r["doctor_id"],
                    doctor_name=r["doctor_name"],
                    specialty=r["specialty"],
                    slot_date=r["slot_date"],
                    slot_time=r["slot_time"],
                    is_booked=bool(r["is_booked"]),
                )
                for r in rows
            ]

    def book_appointment(
        self,
        patient_id: str,
        slot_id: str,
        reason: str,
    ) -> Appointment:
        now = _utc_now()
        with self._connect() as conn:
            slot = conn.execute(
                """
                SELECT s.*, d.full_name AS doctor_name, d.specialty
                FROM doctor_slots s
                JOIN doctors d ON d.doctor_id = s.doctor_id
                WHERE s.slot_id = ?
                """,
                (slot_id,),
            ).fetchone()
            if not slot:
                raise ValueError(f"Slot {slot_id} does not exist.")
            if slot["slot_date"] < date.today().isoformat():
                raise ValueError(f"Slot {slot_id} ({slot['slot_date']}) is in the past.")
            if slot["is_booked"]:
                raise ValueError(f"Slot {slot_id} is already booked.")

            patient = conn.execute(
                "SELECT full_name FROM patients WHERE patient_id = ?", (patient_id,)
            ).fetchone()
            if not patient:
                raise ValueError(f"Patient {patient_id} does not exist.")

            appt_id = f"APT-{uuid.uuid4().hex[:6].upper()}"
            today_iso = date.today().isoformat()
            cur = conn.execute(
                """
                UPDATE doctor_slots
                SET is_booked = 1
                WHERE slot_id = ? AND is_booked = 0 AND slot_date >= ?
                """,
                (slot_id, today_iso),
            )
            if cur.rowcount != 1:
                raise ValueError(f"Slot {slot_id} is already booked.")
            conn.execute(
                """
                INSERT INTO appointments (
                    appointment_id, patient_id, doctor_id, slot_id,
                    slot_date, slot_time, reason, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'Scheduled', ?)
                """,
                (
                    appt_id,
                    patient_id,
                    slot["doctor_id"],
                    slot_id,
                    slot["slot_date"],
                    slot["slot_time"],
                    reason.strip() or "Specialist consultation",
                    now,
                ),
            )
            return Appointment(
                appointment_id=appt_id,
                patient_id=patient_id,
                patient_name=patient["full_name"],
                doctor_id=slot["doctor_id"],
                doctor_name=slot["doctor_name"],
                specialty=slot["specialty"],
                slot_id=slot_id,
                slot_date=slot["slot_date"],
                slot_time=slot["slot_time"],
                reason=reason.strip() or "Specialist consultation",
                status="Scheduled",
                created_at=now,
            )

    def list_appointments(
        self,
        patient_id: str | None = None,
        doctor_id: str | None = None,
        status: AppointmentStatus | None = None,
    ) -> list[Appointment]:
        query = """
            SELECT a.*, p.full_name AS patient_name, d.full_name AS doctor_name, d.specialty
            FROM appointments a
            JOIN patients p ON p.patient_id = a.patient_id
            JOIN doctors d ON d.doctor_id = a.doctor_id
            WHERE 1=1
        """
        params: list[Any] = []
        if patient_id:
            query += " AND a.patient_id = ?"
            params.append(patient_id)
        if doctor_id:
            query += " AND a.doctor_id = ?"
            params.append(doctor_id)
        if status:
            query += " AND a.status = ?"
            params.append(status)
        query += " ORDER BY a.slot_date ASC, a.slot_time ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [
                Appointment(
                    appointment_id=r["appointment_id"],
                    patient_id=r["patient_id"],
                    patient_name=r["patient_name"],
                    doctor_id=r["doctor_id"],
                    doctor_name=r["doctor_name"],
                    specialty=r["specialty"],
                    slot_id=r["slot_id"],
                    slot_date=r["slot_date"],
                    slot_time=r["slot_time"],
                    reason=r["reason"],
                    status=r["status"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def update_appointment_status(
        self, appointment_id: str, status: AppointmentStatus
    ) -> Appointment | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM appointments WHERE appointment_id = ?",
                (appointment_id,),
            ).fetchone()
            if not row:
                return None
            prev_status = row["status"]
            if prev_status == status:
                appts = [a for a in self.list_appointments() if a.appointment_id == appointment_id]
                return appts[0] if appts else None

            if prev_status == "Cancelled" and status == "Scheduled":
                cur = conn.execute(
                    """
                    UPDATE doctor_slots
                    SET is_booked = 1
                    WHERE slot_id = ? AND is_booked = 0 AND slot_date >= ?
                    """,
                    (row["slot_id"], date.today().isoformat()),
                )
                if cur.rowcount != 1:
                    raise ValueError(
                        f"Slot {row['slot_id']} is no longer available to re-schedule."
                    )

            conn.execute(
                "UPDATE appointments SET status = ? WHERE appointment_id = ?",
                (status, appointment_id),
            )

            if status == "Cancelled" and prev_status == "Scheduled":
                other_active = conn.execute(
                    """
                    SELECT 1 FROM appointments
                    WHERE slot_id = ? AND status = 'Scheduled' AND appointment_id != ?
                    LIMIT 1
                    """,
                    (row["slot_id"], appointment_id),
                ).fetchone()
                if not other_active:
                    conn.execute(
                        "UPDATE doctor_slots SET is_booked = 0 WHERE slot_id = ?",
                        (row["slot_id"],),
                    )
        appts = [a for a in self.list_appointments() if a.appointment_id == appointment_id]
        return appts[0] if appts else None

    # ---- Long-Term Memory & LLMOps Logs ----

    def add_memory_entry(
        self, patient_id: str, memory_type: str, content: str
    ) -> PatientMemoryEntry:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO patient_memory (patient_id, memory_type, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (patient_id, memory_type, content.strip(), now),
            )
            return PatientMemoryEntry(
                memory_id=cur.lastrowid,
                patient_id=patient_id,
                memory_type=memory_type,
                content=content.strip(),
                created_at=now,
            )

    def get_memory_entries(
        self, patient_id: str, limit: int = 15
    ) -> list[PatientMemoryEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM patient_memory
                WHERE patient_id = ?
                ORDER BY memory_id DESC
                LIMIT ?
                """,
                (patient_id, limit),
            ).fetchall()
            return [PatientMemoryEntry(**dict(r)) for r in rows]

    def log_interaction(
        self,
        session_id: str,
        patient_id: str | None,
        user_query: str,
        intent_summary: str,
        plan_dict: dict[str, Any],
        tool_traces: list[ToolTrace],
        prompt_traces: list[dict[str, Any]],
        final_answer: str,
        mode: str,
        total_latency_ms: float,
    ) -> int:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO interaction_logs (
                    session_id, patient_id, user_query, intent_summary,
                    plan_json, tool_traces_json, prompt_traces_json,
                    final_answer, mode, total_latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    patient_id,
                    user_query,
                    intent_summary,
                    json.dumps(plan_dict),
                    json.dumps([t.model_dump() for t in tool_traces]),
                    json.dumps(prompt_traces),
                    final_answer,
                    mode,
                    round(total_latency_ms, 2),
                    now,
                ),
            )
            for t in tool_traces:
                conn.execute(
                    """
                    INSERT INTO tool_logs (
                        session_id, tool_name, action, status, latency_ms, error, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        t.tool_name,
                        t.action,
                        t.status,
                        round(t.latency_ms, 2),
                        t.error,
                        now,
                    ),
                )
            return int(cur.lastrowid)

    def list_interaction_logs(self, limit: int = 50) -> list[InteractionLog]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM interaction_logs ORDER BY log_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [InteractionLog(**dict(r)) for r in rows]

    def get_tool_metrics(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT tool_name,
                       COUNT(*) AS total_calls,
                       SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS successes,
                       SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failures,
                       ROUND(AVG(latency_ms), 1) AS avg_latency_ms
                FROM tool_logs
                GROUP BY tool_name
                ORDER BY total_calls DESC
                """
            ).fetchall()
            result = []
            for r in rows:
                total = r["total_calls"] or 1
                result.append(
                    {
                        "tool_name": r["tool_name"],
                        "total_calls": r["total_calls"],
                        "successes": r["successes"],
                        "failures": r["failures"],
                        "success_rate": round(100.0 * r["successes"] / total, 1),
                        "avg_latency_ms": r["avg_latency_ms"] or 0.0,
                    }
                )
            return result
