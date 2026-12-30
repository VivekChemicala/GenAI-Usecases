from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from typing import Any

import httpx

from healthcare_assistant.models import MedicalCitation, RAGResult
from healthcare_assistant.vector_store import FaissVectorStore, LocalHashedEmbedder, OpenAIEmbedder


TAG_RE = re.compile(r"<[^>]+>")


CURATED_MEDICAL_DOCS: list[dict[str, str]] = [
    {
        "doc_id": "curated:ckd-medlineplus",
        "source": "MedlinePlus (NIH/NLM)",
        "title": "Chronic Kidney Disease – Treatment & Management",
        "url": "https://medlineplus.gov/chronickidneydisease.html",
        "text": (
            "Chronic kidney disease (CKD) treatment focuses on slowing kidney damage, controlling underlying "
            "causes such as high blood pressure and diabetes, and preventing complications. First-line therapies "
            "include blood pressure control (typically target <130/80 mmHg) with ACE inhibitors or angiotensin "
            "receptor blockers (ARBs) such as losartan or lisinopril to reduce proteinuria. Modern disease-modifying "
            "therapies include SGLT2 inhibitors (empagliflozin, dapagliflozin), which significantly slow CKD progression "
            "and reduce cardiovascular risk in both diabetic and non-diabetic CKD, and non-steroidal mineralocorticoid "
            "receptor antagonists (finerenone) for patients with Type 2 diabetes and albuminuric CKD. GLP-1 receptor "
            "agonists (e.g., semaglutide) also show kidney-protective and cardiovascular benefits in diabetic CKD. "
            "Patients should strictly avoid nephrotoxic medications—especially NSAIDs (ibuprofen, naproxen)—manage "
            "dietary sodium, potassium, and phosphorus under nephrology guidance, treat anemia or mineral-bone disorder "
            "if present, and plan early for renal replacement therapy (dialysis or transplant) if eGFR approaches Stage 5."
        ),
    },
    {
        "doc_id": "curated:ckd-who",
        "source": "WHO (World Health Organization)",
        "title": "WHO Guidance on Noncommunicable Diseases & Kidney Health",
        "url": "https://www.who.int/health-topics/noncommunicable-diseases",
        "text": (
            "WHO highlights integrated management of chronic kidney disease alongside hypertension and diabetes "
            "through primary and specialist care. Key evidence-based pillars include regular eGFR and urine albumin-to-"
            "creatinine ratio (UACR) monitoring, renin-angiotensin system blockade, SGLT2 inhibition where indicated, "
            "statin therapy for cardiovascular risk reduction, smoking cessation, physical activity tailored to age, "
            "and medication safety reviews to prevent acute-on-chronic kidney injury."
        ),
    },
    {
        "doc_id": "curated:diabetes-medlineplus",
        "source": "MedlinePlus (NIH/NLM)",
        "title": "Type 2 Diabetes – Treatment Overview",
        "url": "https://medlineplus.gov/diabetestype2.html",
        "text": (
            "Type 2 diabetes management combines nutrition therapy, regular aerobic and resistance exercise, weight "
            "management, and glucose-lowering medications. Metformin remains a common first-line agent unless contraindicated "
            "by severe renal impairment. GLP-1 receptor agonists (semaglutide, tirzepatide) and SGLT2 inhibitors provide "
            "glycemic control plus proven cardiovascular and renal protection. Routine monitoring includes HbA1c every 3–6 months, "
            "annual retinal and foot exams for neuropathy, and kidney screening (eGFR and UACR)."
        ),
    },
    {
        "doc_id": "curated:diabetes-who",
        "source": "WHO (World Health Organization)",
        "title": "WHO Fact Sheet: Diabetes",
        "url": "https://www.who.int/news-room/fact-sheets/detail/diabetes",
        "text": (
            "WHO recommends early diagnosis, structured lifestyle intervention, blood glucose control, blood pressure "
            "management, lipid-lowering statins, and regular screening for retinopathy, nephropathy, and foot ulcers "
            "to prevent long-term diabetes complications."
        ),
    },
    {
        "doc_id": "curated:hypertension-who",
        "source": "WHO (World Health Organization)",
        "title": "WHO Fact Sheet: Hypertension",
        "url": "https://www.who.int/news-room/fact-sheets/detail/hypertension",
        "text": (
            "WHO guidelines for adult hypertension recommend lifestyle changes (reducing dietary sodium below 2 g/day, "
            "DASH-style diet rich in fruits and vegetables, regular physical activity, limiting alcohol) combined with "
            "pharmacologic therapy using ACE inhibitors, ARBs, dihydropyridine calcium channel blockers (e.g., amlodipine), "
            "or thiazide-like diuretics. Home blood pressure monitoring improves adherence and target achievement."
        ),
    },
    {
        "doc_id": "curated:afib-hf-medlineplus",
        "source": "MedlinePlus (NIH/NLM)",
        "title": "Atrial Fibrillation & Heart Failure Management",
        "url": "https://medlineplus.gov/atrialfibrillation.html",
        "text": (
            "Atrial fibrillation treatment focuses on stroke prevention with direct oral anticoagulants (DOACs such as "
            "apixaban or rivaroxaban) based on CHA2DS2-VASc score, alongside rate control (beta-blockers, calcium channel "
            "blockers) or rhythm control (antiarrhythmics or catheter ablation). For heart failure with preserved ejection "
            "fraction (HFpEF), SGLT2 inhibitors (dapagliflozin, empagliflozin), diuretics for congestion, and blood pressure "
            "control reduce hospitalizations. Patients on anticoagulants should avoid concurrent NSAIDs due to bleeding risk."
        ),
    },
    {
        "doc_id": "curated:asthma-who",
        "source": "WHO (World Health Organization)",
        "title": "WHO Fact Sheet: Asthma",
        "url": "https://www.who.int/news-room/fact-sheets/detail/asthma",
        "text": (
            "WHO and GINA guidance emphasize anti-inflammatory inhaled corticosteroid (ICS) therapy as the cornerstone "
            "of asthma control—often combined with formoterol as maintenance-and-reliever therapy—rather than relying "
            "solely on short-acting beta-agonist (SABA) relievers. Written asthma action plans, proper inhaler/spacer "
            "technique, allergen trigger avoidance, and emergency preparedness for coexisting severe allergies (e.g., "
            "epinephrine auto-injector for anaphylaxis) are essential."
        ),
    },
    {
        "doc_id": "curated:migraine-medlineplus",
        "source": "MedlinePlus (NIH/NLM)",
        "title": "Migraine – Acute and Preventive Treatments",
        "url": "https://medlineplus.gov/migraine.html",
        "text": (
            "Migraine care includes acute therapies (triptans such as sumatriptan, CGRP receptor antagonists/gepants, "
            "or antiemetics) taken early at attack onset while limiting acute medication frequency to prevent medication-"
            "overuse headache. Preventive options for frequent migraines include CGRP monoclonal antibodies, beta-blockers, "
            "topiramate, and behavioral sleep/stress trigger management."
        ),
    },
]


def _clean_html(text: str) -> str:
    unescaped = html.unescape(text or "")
    cleaned = TAG_RE.sub("", unescaped)
    return re.sub(r"\s+", " ", cleaned).strip()


class MedicalRAGPipeline:
    """RAG pipeline combining live MedlinePlus NIH API + WHO/curated FAISS knowledge base."""

    MEDLINEPLUS_API = "https://wsearch.nlm.nih.gov/ws/query"

    def __init__(
        self,
        embedder: LocalHashedEmbedder | OpenAIEmbedder | None = None,
        enable_live_web: bool = True,
        timeout_seconds: int = 12,
    ) -> None:
        self.enable_live_web = enable_live_web
        self.timeout_seconds = timeout_seconds
        self.vector_store = FaissVectorStore(embedder or LocalHashedEmbedder())
        self._cache: dict[str, RAGResult] = {}
        self._index_curated_corpus()

    def _index_curated_corpus(self) -> None:
        items = [
            (
                doc["doc_id"],
                f"{doc['title']}\n{doc['text']}",
                {
                    "source": doc["source"],
                    "title": doc["title"],
                    "url": doc["url"],
                    "live": False,
                },
            )
            for doc in CURATED_MEDICAL_DOCS
        ]
        self.vector_store.upsert_many(items)

    def fetch_medlineplus_live(self, query: str, max_results: int = 3) -> list[dict[str, str]]:
        """Query the official NIH/NLM MedlinePlus Health Topics XML API (no API key required)."""
        if not self.enable_live_web:
            return []
        try:
            resp = httpx.get(
                self.MEDLINEPLUS_API,
                params={"db": "healthTopics", "term": query, "retmax": str(max_results)},
                timeout=self.timeout_seconds,
                headers={"User-Agent": "AgenticHealthcareAssistant/0.1 (Educational Capstone)"},
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            docs: list[dict[str, str]] = []
            for idx, doc_el in enumerate(root.findall(".//document")):
                url = doc_el.attrib.get("url", "https://medlineplus.gov/")
                title = ""
                summary = ""
                for content_el in doc_el.findall("content"):
                    name = content_el.attrib.get("name", "")
                    val = _clean_html("".join(content_el.itertext()))
                    if name == "title" and not title:
                        title = val
                    elif name == "FullSummary" and not summary:
                        summary = val
                    elif name == "snippet" and not summary:
                        summary = val
                if title and summary:
                    docs.append(
                        {
                            "doc_id": f"live:medlineplus:{hash(url)}:{idx}",
                            "source": "MedlinePlus Live API (NIH/NLM)",
                            "title": title,
                            "url": url,
                            "text": summary[:1600],
                        }
                    )
            return docs
        except Exception:
            return []

    def search_and_retrieve(
        self, query: str, top_k: int = 3, use_cache: bool = True
    ) -> RAGResult:
        cache_key = query.strip().lower()
        if use_cache and cache_key in self._cache:
            cached = self._cache[cache_key].model_copy(deep=True)
            cached.cached = True
            return cached

        live_docs = self.fetch_medlineplus_live(query, max_results=3)
        live_used = len(live_docs) > 0
        if live_docs:
            self.vector_store.upsert_many(
                [
                    (
                        d["doc_id"],
                        f"{d['title']}\n{d['text']}",
                        {
                            "source": d["source"],
                            "title": d["title"],
                            "url": d["url"],
                            "live": True,
                        },
                    )
                    for d in live_docs
                ]
            )

        matches = self.vector_store.search(query, top_k=top_k)
        citations: list[MedicalCitation] = []
        summary_parts: list[str] = []
        for doc, score in matches:
            snippet = doc.text.split("\n", 1)[-1][:360].strip()
            citations.append(
                MedicalCitation(
                    source=doc.metadata.get("source", "Medical Reference"),
                    title=doc.metadata.get("title", doc.doc_id),
                    url=doc.metadata.get("url", ""),
                    snippet=snippet + ("..." if len(doc.text) > 360 else ""),
                    score=round(score, 3),
                )
            )
            summary_parts.append(
                f"- **{doc.metadata.get('title')}** ({doc.metadata.get('source')}): {snippet}"
            )

        if summary_parts:
            summary = (
                "Based on retrieved MedlinePlus and WHO clinical guidance:\n"
                + "\n".join(summary_parts)
                + "\n\n*Educational summary only — confirm treatment decisions with the patient's physician.*"
            )
        else:
            summary = "No matching clinical reference passages were found for this query."

        result = RAGResult(
            query=query,
            summary=summary,
            citations=citations,
            live_sources_used=live_used,
            cached=False,
        )
        self._cache[cache_key] = result
        return result
