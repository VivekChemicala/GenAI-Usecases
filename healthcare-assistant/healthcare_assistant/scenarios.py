from __future__ import annotations

INTERACTIVE_SCENARIOS: list[dict[str, str]] = [
    {
        "title": "Capstone Sample: 70yo Father CKD + Nephrologist + Treatments",
        "query": (
            "My 70-year-old father has chronic kidney disease. "
            "I want to book a nephrologist for him. Also, can you summarize latest treatment methods?"
        ),
        "description": "4-step agent workflow: resolve father (Arthur Vance) -> retrieve EHR history & alerts -> book Nephrology slot -> RAG treatment summary.",
    },
    {
        "title": "Attendant EHR Update: Add Lab Result",
        "query": "Add lab record for Arthur Vance: repeat eGFR 38 mL/min and serum potassium 4.9 mEq/L.",
        "description": "Adds a structured lab entry to SQLite EHR and automatically refreshes the FAISS patient memory index.",
    },
    {
        "title": "Cardiology Booking + AFib/HFpEF RAG",
        "query": "Book a cardiologist for David Okafor and summarize latest atrial fibrillation and heart failure treatments.",
        "description": "Retrieves anticoagulation alerts, books Dr. Marcus Alvarez, and summarizes MedlinePlus/WHO AFib & HFpEF therapies.",
    },
    {
        "title": "Pediatric Asthma Alerts + WHO Guidance",
        "query": "Check Sofia Morales's allergies and clinical alerts and summarize WHO asthma treatment guidance.",
        "description": "Highlights severe peanut allergy / epinephrine alert alongside WHO ICS-based asthma care.",
    },
    {
        "title": "Check Upcoming Appointments",
        "query": "Show scheduled appointments for Elena Vance.",
        "description": "Queries the real-time Doctor Schedule API for Elena Vance's upcoming visits.",
    },
]
