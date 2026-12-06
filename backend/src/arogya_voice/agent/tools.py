"""LLM tools. All facts the agent states must come from here (deterministic DB code).

Every handler:
* is scoped to the current call's patient (no cross-patient access),
* is logged to the terminal + dashboard and recorded in the call transcript,
* returns small JSON (fewer tokens = faster second LLM pass).
"""

import json
import time
from datetime import date, datetime, timedelta, timezone

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import EndWorkerFrame, FunctionCallResultProperties, LLMUpdateSettingsFrame, TTSSpeakFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.llm_service import FunctionCallParams
from pymongo.errors import DuplicateKeyError

from .. import rag
from ..config import get_settings
from ..db import get_db
from ..memory import fmt_dt, recall_history
from ..models import new_id
from ..telemetry import emit
from .session import CallSession

MAX_VERIFY_ATTEMPTS = 3


def _j(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


# --------------------------------------------------------------------------- #
# Slot computation (deterministic)
# --------------------------------------------------------------------------- #
async def _free_slots(doctor: dict, day: date, booked: set[datetime]) -> list[datetime]:
    sched = doctor.get("schedule", {})
    if day.weekday() not in sched.get("days", []):
        return []
    tz = get_settings().tz
    sh, sm = map(int, sched["start"].split(":"))
    eh, em = map(int, sched["end"].split(":"))
    step = timedelta(minutes=sched.get("slot_minutes", 20))
    t = datetime(day.year, day.month, day.day, sh, sm, tzinfo=tz)
    end = datetime(day.year, day.month, day.day, eh, em, tzinfo=tz)
    now = datetime.now(tz) + timedelta(minutes=30)
    out = []
    while t + step <= end:
        if t > now and t.astimezone(timezone.utc) not in booked:
            out.append(t)
        t += step
    return out


def build_tools(session: CallSession) -> list[FunctionSchema]:
    db = get_db()
    st = get_settings()

    def logged(name: str, slow: bool = False):
        """Decorator: timing, terminal/dashboard logging, transcript recording, error safety."""

        def wrap(fn):
            async def handler(params: FunctionCallParams):
                args = dict(params.arguments or {})
                t0 = time.perf_counter()
                emit(session.call_id, "tool", f"→ {name}({_j(args)})")
                try:
                    result, props = await fn(params, args)
                except Exception as e:  # never let a tool crash the call; tell the LLM it failed
                    result, props = {"error": "internal_error", "message": "System error. Tell the patient staff will call back."}, None
                    emit(session.call_id, "error", f"tool {name} failed: {e!r}")
                ms = int((time.perf_counter() - t0) * 1000)
                emit(session.call_id, "tool", f"← {name} [{ms} ms] {_j(result)[:300]}", ms=ms)
                session.add_turn("tool", "", tool_name=name, args=args, result=result)
                await params.result_callback(result, properties=props)

            handler.__name__ = name
            return handler

        return wrap

    def needs_verified() -> dict | None:
        if session.verified:
            return None
        return {"error": "identity_not_verified", "message": "Ask for date of birth and call verify_identity first."}

    # ---------------------------------------------------------------- verify
    @logged("verify_identity")
    async def verify_identity(params, args):
        if session.verified:
            return {"verified": True, "message": "Already verified."}, None
        if session.failed_verifications >= MAX_VERIFY_ATTEMPTS:
            return {"verified": False, "locked": True, "message": "Too many attempts. Offer staff callback."}, None
        given = str(args.get("date_of_birth", ""))[:10]
        if given == str(session.patient.get("dob", ""))[:10]:
            session.verified = True
            session.set_fields(identity_verified=True)
            emit(session.call_id, "context", "identity verified → patient record unlocked")
            # The system prompt still says "LOCKED, call verify_identity"; without this refresh Gemini
            # re-verified before later actions, costing an extra LLM round (~500 ms).
            from . import prompts  # local import: prompts imports session, keep tools importable alone

            await params.llm.queue_frame(
                LLMUpdateSettingsFrame(delta=GoogleLLMService.Settings(system_instruction=prompts.system_prompt(session)))
            )
            return {"verified": True, "patient_record": session.record_text}, None
        session.failed_verifications += 1
        return {
            "verified": False,
            "attempts_left": MAX_VERIFY_ATTEMPTS - session.failed_verifications,
            "message": "Date of birth does not match. Do not reveal any personal info.",
        }, None

    # ---------------------------------------------------------- appointments
    @logged("get_upcoming_appointments")
    async def get_upcoming_appointments(params, args):
        if err := needs_verified():
            return err, None
        now = datetime.now(timezone.utc)
        appts = await db.appointments.find({"patient_id": session.patient_id, "status": "booked", "starts_at": {"$gte": now}}).sort("starts_at", 1).to_list(5)
        docs = {d["_id"]: d async for d in db.doctors.find({"_id": {"$in": [a["doctor_id"] for a in appts]}})}
        return {
            "appointments": [
                {"appointment_id": a["_id"], "when": fmt_dt(a["starts_at"]), "doctor": docs[a["doctor_id"]]["name"], "department": docs[a["doctor_id"]]["department"]}
                for a in appts
            ]
        }, None

    @logged("find_available_slots", slow=True)
    async def find_available_slots(params, args):
        q: dict = {}
        if dep := (args.get("department") or "").strip():
            q["department"] = {"$regex": dep, "$options": "i"}
        if name := (args.get("doctor_name") or "").strip():
            q["name"] = {"$regex": name.replace("Dr.", "").replace("Dr", "").strip(), "$options": "i"}
        doctors = await db.doctors.find(q).to_list(20)
        if not doctors:
            all_docs = await db.doctors.find({}, {"name": 1, "department": 1}).to_list(50)
            return {"slots": [], "message": "No matching doctor.", "available_doctors": [f"{d['name']} ({d['department']})" for d in all_docs]}, None
        tz = st.tz
        today = datetime.now(tz).date()
        if args.get("date"):
            try:
                days = [date.fromisoformat(args["date"])]
            except ValueError:
                return {"error": "bad_date", "message": "Use YYYY-MM-DD."}, None
        else:
            days = [today + timedelta(days=i) for i in range(0, 8)]
        start = datetime.combine(min(days), datetime.min.time(), tz).astimezone(timezone.utc)
        end = datetime.combine(max(days) + timedelta(days=1), datetime.min.time(), tz).astimezone(timezone.utc)
        slots = []
        for d in doctors:
            booked = {
                a["starts_at"] async for a in db.appointments.find({"doctor_id": d["_id"], "status": "booked", "starts_at": {"$gte": start, "$lt": end}})
            }
            for day in days:
                for t in await _free_slots(d, day, booked):
                    slots.append((t, d))
        slots.sort(key=lambda x: x[0])
        # Spread choices: at most 2 per day so the patient hears variety
        picked, per_day = [], {}
        for t, d in slots:
            k = (t.date(), d["_id"])
            if per_day.get(k, 0) < 2:
                per_day[k] = per_day.get(k, 0) + 1
                picked.append({"slot_id": f"{d['_id']}@{t.isoformat()}", "doctor": d["name"], "department": d["department"], "when": fmt_dt(t)})
            if len(picked) >= 6:
                break
        if not picked:
            return {"slots": [], "message": "No free slots in this period."}, None
        return {"slots": picked}, None

    @logged("book_appointment")
    async def book_appointment(params, args):
        if err := needs_verified():
            return err, None
        if not args.get("patient_confirmed"):
            return {"error": "not_confirmed", "message": "Read back the slot and get a clear yes first."}, None
        try:
            doctor_id, iso = str(args["slot_id"]).split("@", 1)
            starts = datetime.fromisoformat(iso)
        except Exception:
            return {"error": "invalid_slot_id", "message": "Use a slot_id returned by find_available_slots."}, None
        doctor = await db.doctors.find_one({"_id": doctor_id})
        if not doctor:
            return {"error": "invalid_slot_id"}, None
        booked = {a["starts_at"] async for a in db.appointments.find({"doctor_id": doctor_id, "status": "booked", "starts_at": starts.astimezone(timezone.utc)})}
        if starts not in await _free_slots(doctor, starts.astimezone(st.tz).date(), booked):
            return {"error": "slot_unavailable", "message": "Slot no longer available; offer other slots."}, None
        appt_id = new_id("apt")
        try:
            await db.appointments.insert_one(
                {"_id": appt_id, "patient_id": session.patient_id, "doctor_id": doctor_id, "starts_at": starts.astimezone(timezone.utc),
                 "status": "booked", "created_via": f"voice:{session.call_id}", "created_at": datetime.now(timezone.utc)}
            )
        except DuplicateKeyError:
            return {"error": "slot_unavailable", "message": "Slot was just taken; offer other slots."}, None
        return {"success": True, "appointment_id": appt_id, "doctor": doctor["name"], "when": fmt_dt(starts)}, None

    @logged("cancel_appointment")
    async def cancel_appointment(params, args):
        if err := needs_verified():
            return err, None
        if not args.get("patient_confirmed"):
            return {"error": "not_confirmed", "message": "Read back the appointment and get a clear yes first."}, None
        r = await db.appointments.update_one(
            {"_id": args.get("appointment_id"), "patient_id": session.patient_id, "status": "booked"},
            {"$set": {"status": "cancelled", "cancelled_via": f"voice:{session.call_id}", "cancelled_at": datetime.now(timezone.utc)}},
        )
        if r.modified_count != 1:
            return {"error": "not_found", "message": "No such upcoming appointment for this patient."}, None
        return {"success": True}, None

    # ------------------------------------------------------------------- RAG
    @logged("search_knowledge_base", slow=True)
    async def search_knowledge_base(params, args):
        res = await rag.search(args.get("query", ""), args.get("department"))
        emit(
            session.call_id,
            "rag",
            f"query={args.get('query')!r} found={res['found']} best={res['best_score']} hits={[r['id'] for r in res['results']]} ({res['ms']} ms)",
        )
        if not res["found"]:
            return {"found": False, "message": "No reliable information in the clinic knowledge base. Do NOT guess. Offer a staff callback."}, None
        return {"found": True, "results": [{"source": r["source"], "text": r["text"]} for r in res["results"]]}, None

    @logged("recall_patient_history", slow=True)
    async def recall_patient_history(params, args):
        if err := needs_verified():
            return err, None
        hits = await recall_history(session.patient_id, args.get("query", ""))
        return ({"found": True, "past_calls": hits} if hits else {"found": False, "message": "Nothing relevant in past calls."}), None

    # -------------------------------------------------------------- handoff
    @logged("escalate_to_human")
    async def escalate_to_human(params, args):
        urgency = args.get("urgency", "normal")
        session.escalated = True
        session.set_fields(escalated=True, follow_up_needed=True, follow_up_reason=f"[{urgency}] {args.get('reason', '')}")
        emit(session.call_id, "guard", f"ESCALATION ({urgency}): {args.get('reason')}")
        msg = "Staff notified; a staff member will call the patient back."
        if urgency == "emergency":
            msg = "Staff alerted. Repeat: call 112 or 108 now."
        return {"success": True, "message": msg}, None

    @logged("end_call")
    async def end_call(params, args):
        goodbye = args.get("goodbye_message") or "Dhanyavaad, apna khayal rakhiye."
        await params.llm.push_frame(TTSSpeakFrame(goodbye))
        await params.llm.push_frame(EndWorkerFrame(), FrameDirection.UPSTREAM)
        return {"success": True}, FunctionCallResultProperties(run_llm=False)

    # --------------------------------------------------------------- schemas
    S = FunctionSchema
    return [
        S("verify_identity",
          "Verify the caller is the patient by date of birth. Call it ONLY when the patient has said the full day, month "
          "and year. If any part is missing or unclear, ask for it again; never guess or default a part (e.g. to 01).",
          {"date_of_birth": {"type": "string", "description": "Date of birth as YYYY-MM-DD, every part as the patient said it"}},
          ["date_of_birth"], handler=verify_identity),
        S("get_upcoming_appointments", "List the patient's upcoming booked appointments.", {}, [], handler=get_upcoming_appointments),
        S("find_available_slots", "Find free appointment slots. All filters optional.",
          {"department": {"type": "string", "description": "e.g. General Medicine, Cardiology, Diabetology, Pediatrics"},
           "doctor_name": {"type": "string"},
           "date": {"type": "string", "description": "YYYY-MM-DD; omit to search the next 7 days"}}, [], handler=find_available_slots),
        S("book_appointment", "Book a slot after the patient explicitly confirmed it.",
          {"slot_id": {"type": "string", "description": "slot_id from find_available_slots"},
           "patient_confirmed": {"type": "boolean", "description": "true only if the patient said yes to the read-back"}},
          ["slot_id", "patient_confirmed"], handler=book_appointment),
        S("cancel_appointment", "Cancel one of the patient's appointments after explicit confirmation.",
          {"appointment_id": {"type": "string"}, "patient_confirmed": {"type": "boolean"}},
          ["appointment_id", "patient_confirmed"], handler=cancel_appointment),
        S("search_knowledge_base", "Search the clinic's approved knowledge base (timings, doctors, fees, services, test preparation, policies). Use for ANY clinic question.",
          {"query": {"type": "string", "description": "Self-contained search query in English or Hindi"},
           "department": {"type": "string"}}, ["query"], handler=search_knowledge_base),
        S("recall_patient_history", "Search summaries of this patient's earlier calls.",
          {"query": {"type": "string"}}, ["query"], handler=recall_patient_history),
        S("escalate_to_human", "Alert clinic staff / request a callback. Use urgency=emergency for emergencies.",
          {"reason": {"type": "string"}, "urgency": {"type": "string", "enum": ["normal", "urgent", "emergency"]}},
          ["reason", "urgency"], handler=escalate_to_human),
        S("end_call", "End the call politely when the patient is done.",
          {"goodbye_message": {"type": "string", "description": "Short goodbye in the patient's language"}}, ["goodbye_message"], handler=end_call),
    ]


SLOW_TOOLS = {"find_available_slots", "search_knowledge_base", "recall_patient_history"}
