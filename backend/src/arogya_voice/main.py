"""FastAPI entrypoint: dashboard API, WebRTC signalling, Exotel media stream, live events."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import IceServer, SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pymongo.errors import DuplicateKeyError

from . import rag, telemetry
from .agent.pipeline import run_call
from .agent.session import create_session
from .config import BACKEND_DIR, get_settings
from .db import close_db, ensure_indexes, get_db
from .models import FactReview, KBDocIn, PatientIn, PhoneCallStart, new_id
from .agent.tts import tts_label
from .telemetry import emit
from .telephony import ExotelError, handle_exotel_websocket, place_outbound_call

STATIC_DIR = BACKEND_DIR / "static"
_tasks: set[asyncio.Task] = set()


def _spawn(coro) -> None:
    t = asyncio.create_task(coro)
    _tasks.add(t)
    t.add_done_callback(_tasks.discard)


@asynccontextmanager
async def lifespan(app: FastAPI):
    telemetry.setup_logging()
    s = get_settings()
    await ensure_indexes()
    await rag.load_index()
    logger.info(f"✅ Arogya Voice ready — dashboard: http://localhost:{s.port}  | llm={s.llm_model} stt={s.stt_model} tts={tts_label()}")
    if s.public_base_url:
        logger.info(f"☎️  Exotel Voicebot URL: {s.public_base_url.replace('https://', 'wss://').rstrip('/')}/ws/exotel")
    yield
    close_db()


app = FastAPI(title="Arogya Voice", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
webrtc = SmallWebRTCRequestHandler(ice_servers=[IceServer(urls="stun:stun.l.google.com:19302")])


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


# --------------------------------------------------------------------------- patients
def _patient_doc(p: PatientIn) -> dict:
    d = p.model_dump()
    d["dob"] = p.dob.isoformat()
    return d


@app.get("/api/patients")
async def list_patients(q: str = ""):
    flt = {"$or": [{"name": {"$regex": q, "$options": "i"}}, {"phone": {"$regex": q}}]} if q else {}
    return await get_db().patients.find(flt).sort("name", 1).to_list(500)


@app.post("/api/patients")
async def create_patient(p: PatientIn):
    doc = {"_id": new_id("pat"), **_patient_doc(p), "created_at": datetime.now(timezone.utc)}
    try:
        await get_db().patients.insert_one(doc)
    except DuplicateKeyError:
        raise HTTPException(409, "A patient with this phone number already exists")
    logger.info(f"👤 patient created {doc['_id']} {doc['name']}")
    return doc


@app.put("/api/patients/{pid}")
async def update_patient(pid: str, p: PatientIn):
    r = await get_db().patients.update_one({"_id": pid}, {"$set": {**_patient_doc(p), "updated_at": datetime.now(timezone.utc)}})
    if not r.matched_count:
        raise HTTPException(404)
    return await get_db().patients.find_one({"_id": pid})


@app.delete("/api/patients/{pid}")
async def delete_patient(pid: str):
    """Right to erasure (DPDP): removes the patient and all derived memory."""
    db = get_db()
    await db.patients.delete_one({"_id": pid})
    for coll in (db.memory_facts, db.call_summaries, db.calls, db.appointments):
        await coll.delete_many({"patient_id": pid})
    return {"deleted": pid}


@app.get("/api/patients/{pid}")
async def patient_detail(pid: str):
    db = get_db()
    p = await db.patients.find_one({"_id": pid})
    if not p:
        raise HTTPException(404)
    appts = await db.appointments.find({"patient_id": pid}).sort("starts_at", -1).to_list(20)
    doctors = {d["_id"]: d["name"] async for d in db.doctors.find({}, {"name": 1})}
    for a in appts:
        a["doctor"] = doctors.get(a["doctor_id"], "?")
    calls = await db.calls.find({"patient_id": pid}, {"turns": 0}).sort("started_at", -1).to_list(20)
    facts = await db.memory_facts.find({"patient_id": pid}).sort("created_at", -1).to_list(50)
    return {"patient": p, "appointments": appts, "calls": calls, "facts": facts}


@app.post("/api/facts/{fid}/review")
async def review_fact(fid: str, body: FactReview):
    if body.status not in ("active", "rejected"):
        raise HTTPException(400, "status must be active or rejected")
    await get_db().memory_facts.update_one({"_id": fid}, {"$set": {"status": body.status, "reviewed_at": datetime.now(timezone.utc)}})
    return {"ok": True}


@app.get("/api/doctors")
async def doctors():
    return await get_db().doctors.find({}).to_list(100)


# --------------------------------------------------------------------------- knowledge base
@app.get("/api/kb")
async def kb_list():
    return await get_db().kb_documents.find({}, {"text": 0}).to_list(500)


@app.post("/api/kb")
async def kb_add(doc: KBDocIn):
    return await rag.ingest_document(doc.title, doc.text, doc.department, doc.language)


@app.delete("/api/kb/{doc_id}")
async def kb_delete(doc_id: str):
    await rag.delete_document(doc_id)
    return {"deleted": doc_id}


@app.post("/api/kb/search")
async def kb_search(body: dict):
    return await rag.search(body.get("query", ""), body.get("department"))


# --------------------------------------------------------------------------- calls
@app.get("/api/calls")
async def calls():
    return await get_db().calls.find({}, {"turns": 0}).sort("started_at", -1).to_list(100)


@app.get("/api/calls/{cid}")
async def call_detail(cid: str):
    c = await get_db().calls.find_one({"_id": cid})
    if not c:
        raise HTTPException(404)
    return c


# WebRTC (browser test call). request_data = {"patient_id": "..."}
@app.post("/api/offer")
async def offer(request: Request, background: BackgroundTasks):
    body = await request.json()
    req = SmallWebRTCRequest.from_dict(body)
    patient_id = (req.request_data or {}).get("patient_id")
    session = None
    if not req.pc_id:  # first offer (not a renegotiation)
        if not patient_id:
            raise HTTPException(400, "patient_id is required")
        session = await create_session(patient_id, channel="web", direction="outbound")

    async def on_connection(connection: SmallWebRTCConnection):
        transport = SmallWebRTCTransport(
            webrtc_connection=connection,
            params=TransportParams(audio_in_enabled=True, audio_out_enabled=True),
        )
        _spawn(run_call(transport, session))

    answer = await webrtc.handle_web_request(request=req, webrtc_connection_callback=on_connection)
    if answer is not None and session is not None:
        answer["call_id"] = session.call_id
    return answer


@app.patch("/api/offer")
async def offer_patch(request: SmallWebRTCPatchRequest):
    await webrtc.handle_patch_request(request)
    return {"status": "success"}


# Phone call via Exotel
@app.post("/api/calls/phone")
async def phone_call(body: PhoneCallStart):
    db = get_db()
    p = await db.patients.find_one({"_id": body.patient_id})
    if not p:
        raise HTTPException(404, "patient not found")
    call_id = new_id("call")
    await db.calls.insert_one(
        {"_id": call_id, "patient_id": p["_id"], "patient_name": p["name"], "channel": "phone", "direction": "outbound",
         "status": "dialing", "started_at": datetime.now(timezone.utc), "turns": []}
    )
    try:
        call = await place_outbound_call(call_id, p["phone"])
    except ExotelError as e:
        await db.calls.update_one({"_id": call_id}, {"$set": {"status": "failed", "error": str(e)}})
        raise HTTPException(502, str(e))
    await db.calls.update_one({"_id": call_id}, {"$set": {"exotel_call_sid": call.get("Sid"), "exotel_status": call.get("Status")}})
    return {"call_id": call_id, "exotel_call_sid": call.get("Sid"), "status": call.get("Status")}


@app.websocket("/ws/exotel")
async def exotel_ws(websocket: WebSocket):
    await handle_exotel_websocket(websocket)


@app.post("/webhooks/exotel/status")
async def exotel_status(request: Request):
    try:
        data = await request.json()
    except Exception:
        data = dict(await request.form())
    sid = data.get("CallSid") or data.get("call_sid")
    status = data.get("Status") or data.get("status")
    call = await get_db().calls.find_one_and_update({"exotel_call_sid": sid}, {"$set": {"exotel_status": status, "exotel_webhook": data}})
    emit(call["_id"] if call else "exotel", "exotel", f"status webhook sid={sid} status={status}")
    if call and status in ("busy", "no-answer", "failed", "canceled") and call.get("status") == "dialing":
        await get_db().calls.update_one({"_id": call["_id"]}, {"$set": {"status": status}})
    return {"ok": True}


# --------------------------------------------------------------------------- live events
@app.websocket("/ws/events")
async def events_ws(websocket: WebSocket):
    await websocket.accept()
    q = telemetry.subscribe()
    try:
        while True:
            await websocket.send_json(await q.get())
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        telemetry.unsubscribe(q)


def main() -> None:
    import uvicorn

    s = get_settings()
    uvicorn.run("arogya_voice.main:app", host=s.host, port=s.port, log_level="warning")


if __name__ == "__main__":
    main()
