"""Long-term patient memory.

* ``load_patient_snapshot``  -- one round of DB reads at call start (no in-call latency).
* ``recall_history``          -- semantic search over this patient's past call summaries.
* ``process_finished_call``   -- post-call job: summary + fact extraction + grounding audit.
"""

import json
from datetime import date, datetime, timezone

import numpy as np
from google.genai import types
from loguru import logger

from .config import get_settings
from .db import get_db
from .genai import client, embed
from .models import new_id
from .telemetry import emit


def _age(dob: str | date | None) -> str:
    if not dob:
        return "unknown"
    d = date.fromisoformat(str(dob)[:10])
    t = date.today()
    return str(t.year - d.year - ((t.month, t.day) < (d.month, d.day)))


def fmt_dt(dt: datetime) -> str:
    """Spoken-friendly Indian format, e.g. 'Tue 10 Dec 2026, 11:00 AM'."""
    local = dt.astimezone(get_settings().tz)
    return local.strftime("%a %d %b %Y, %I:%M %p")


async def load_patient_snapshot(patient_id: str) -> dict:
    """Everything the agent needs about the patient, fetched once before the call."""
    db = get_db()
    patient = await db.patients.find_one({"_id": patient_id})
    if not patient:
        raise ValueError(f"Unknown patient {patient_id}")
    now = datetime.now(timezone.utc)
    appts = await db.appointments.find(
        {"patient_id": patient_id, "status": "booked", "starts_at": {"$gte": now}}
    ).sort("starts_at", 1).to_list(5)
    doctors = {d["_id"]: d async for d in db.doctors.find({"_id": {"$in": [a["doctor_id"] for a in appts]}})}
    summaries = await db.call_summaries.find({"patient_id": patient_id}).sort("created_at", -1).to_list(3)
    facts = await db.memory_facts.find({"patient_id": patient_id, "status": {"$in": ["active", "needs_review"]}}).sort(
        "created_at", -1
    ).to_list(15)
    return {
        "patient": patient,
        "appointments": [
            {
                "appointment_id": a["_id"],
                "when": fmt_dt(a["starts_at"]),
                "doctor": doctors.get(a["doctor_id"], {}).get("name", "?"),
                "department": doctors.get(a["doctor_id"], {}).get("department", "?"),
            }
            for a in appts
        ],
        "summaries": [{"date": s["created_at"].astimezone(get_settings().tz).date().isoformat(), "summary": s["summary"]} for s in summaries],
        "facts": [{"type": f["type"], "value": f["value"], "verified": f["status"] == "active"} for f in facts],
    }


def render_patient_record(snap: dict) -> str:
    """Render the snapshot as compact text for the LLM (kept short = lower TTFT)."""
    p = snap["patient"]
    meds = "; ".join(f"{m['name']} {m.get('dose', '')} {m.get('frequency', '')}".strip() for m in p.get("medications", [])) or "none recorded"
    lines = [
        f"Name: {p['name']} | Age: {_age(p.get('dob'))} | Gender: {p.get('gender') or 'n/a'} | City: {p.get('city') or 'n/a'}",
        f"Conditions (doctor-recorded): {', '.join(p.get('conditions', [])) or 'none recorded'}",
        f"Medications (doctor-recorded): {meds}",
        f"Allergies: {', '.join(p.get('allergies', [])) or 'none recorded'}",
    ]
    if snap["appointments"]:
        lines.append("Upcoming appointments:")
        lines += [f"  - [{a['appointment_id']}] {a['when']} with {a['doctor']} ({a['department']})" for a in snap["appointments"]]
    else:
        lines.append("Upcoming appointments: none")
    if snap["summaries"]:
        lines.append("Previous calls (most recent first):")
        lines += [f"  - {s['date']}: {s['summary']}" for s in snap["summaries"]]
    verified = [f for f in snap["facts"] if f["verified"]]
    unverified = [f for f in snap["facts"] if not f["verified"]]
    if verified:
        lines.append("Staff-verified notes: " + "; ".join(f"{f['type']}: {f['value']}" for f in verified))
    if unverified:
        lines.append(
            "UNVERIFIED things the patient said on earlier calls (never state these as fact; you may ask the patient to confirm): "
            + "; ".join(f"{f['type']}: {f['value']}" for f in unverified)
        )
    return "\n".join(lines)


async def recall_history(patient_id: str, query: str, k: int = 3) -> list[dict]:
    db = get_db()
    docs = await db.call_summaries.find({"patient_id": patient_id}).sort("created_at", -1).to_list(200)
    docs = [d for d in docs if d.get("embedding")]
    if not docs:
        return []
    q = (await embed([query], "RETRIEVAL_QUERY"))[0]
    m = np.asarray([d["embedding"] for d in docs], dtype=np.float32)
    scores = m @ q
    order = np.argsort(-scores)[:k]
    return [
        {"date": docs[i]["created_at"].astimezone(get_settings().tz).date().isoformat(), "summary": docs[i]["summary"], "score": round(float(scores[i]), 3)}
        for i in order
        if scores[i] > 0.5
    ]


# --------------------------------------------------------------------------- #
# Post-call processing
# --------------------------------------------------------------------------- #
_POSTCALL_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "3-5 line factual summary of the call in English."},
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["medication", "allergy", "condition", "symptom", "preference", "social", "appointment_note"]},
                    "value": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["type", "value", "confidence"],
            },
        },
        "follow_up_needed": {"type": "boolean"},
        "follow_up_reason": {"type": "string"},
        "grounding_issues": {
            "type": "array",
            "description": "Assistant statements NOT supported by the patient record, tool results or KB results shown in the transcript.",
            "items": {
                "type": "object",
                "properties": {"assistant_said": {"type": "string"}, "problem": {"type": "string"}},
                "required": ["assistant_said", "problem"],
            },
        },
    },
    "required": ["summary", "facts", "follow_up_needed", "follow_up_reason", "grounding_issues"],
}

_POSTCALL_PROMPT = """You are a clinical documentation assistant reviewing a phone call between a clinic voice agent and a patient.

PATIENT RECORD AVAILABLE TO THE AGENT:
{record}

TRANSCRIPT (user = patient, assistant = agent, tool = database/knowledge-base results the agent received):
{transcript}

Tasks:
1. summary: what the patient wanted, what was done (bookings/cancellations), anything unresolved.
2. facts: only NEW health/personal facts the PATIENT stated about themselves (not things the agent said). Do not infer. confidence 0-1.
3. follow_up_needed / follow_up_reason: true if staff must call back (unresolved request, symptoms, escalation, complaint).
4. grounding_issues: every assistant statement of fact (dates, times, fees, doctor names, medical instructions) that is NOT supported by the patient record, a tool result or KB result above. Empty list if none."""


async def process_finished_call(call_id: str, patient_record_text: str) -> None:
    db = get_db()
    call = await db.calls.find_one({"_id": call_id})
    if not call or not call.get("turns"):
        return
    turns = call["turns"]
    if not any(t["role"] == "user" for t in turns):
        emit(call_id, "memory", "post-call: no user speech, skipping memory update")
        return
    transcript = "\n".join(
        f"{t['role']}: {t['text']}" if t["role"] != "tool" else f"tool[{t.get('tool_name')}]: {json.dumps(t.get('result'), ensure_ascii=False, default=str)[:800]}"
        for t in turns
    )
    s = get_settings()
    emit(call_id, "memory", f"post-call analysis started with {s.postcall_model} ({len(turns)} turns)")
    try:
        resp = await client().aio.models.generate_content(
            model=s.postcall_model,
            contents=_POSTCALL_PROMPT.format(record=patient_record_text, transcript=transcript),
            config=types.GenerateContentConfig(
                temperature=0.1, response_mime_type="application/json", response_json_schema=_POSTCALL_SCHEMA
            ),
        )
        out = json.loads(resp.text)
    except Exception as e:
        logger.bind(call_id=call_id).exception(f"post-call analysis failed: {e}")
        emit(call_id, "error", f"post-call analysis failed: {e}")
        return

    now = datetime.now(timezone.utc)
    vec = (await embed([out["summary"]], "RETRIEVAL_DOCUMENT"))[0].tolist()
    await db.call_summaries.replace_one(
        {"_id": call_id},
        {"_id": call_id, "patient_id": call["patient_id"], "summary": out["summary"], "embedding": vec, "created_at": now},
        upsert=True,
    )
    facts = [f for f in out.get("facts", []) if f.get("confidence", 0) >= 0.6]
    if facts:
        await db.memory_facts.insert_many(
            [
                {
                    "_id": new_id("fact"),
                    "patient_id": call["patient_id"],
                    "type": f["type"],
                    "value": f["value"],
                    "confidence": f["confidence"],
                    "status": "needs_review",  # staff must approve before it is treated as true
                    "source_call_id": call_id,
                    "created_at": now,
                }
                for f in facts
            ]
        )
    await db.calls.update_one(
        {"_id": call_id},
        {
            "$set": {
                "summary": out["summary"],
                "follow_up_needed": out["follow_up_needed"],
                "follow_up_reason": out.get("follow_up_reason", ""),
                "grounding_issues": out.get("grounding_issues", []),
            }
        },
    )
    emit(call_id, "memory", f"summary saved: {out['summary'][:160]}")
    emit(call_id, "memory", f"{len(facts)} new fact(s) queued for staff review")
    if out.get("grounding_issues"):
        for g in out["grounding_issues"]:
            emit(call_id, "guard", f"AUDIT unsupported claim: {g['assistant_said']!r} -> {g['problem']}")
    else:
        emit(call_id, "guard", "AUDIT: all assistant claims grounded ✔")
