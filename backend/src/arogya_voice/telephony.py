"""Exotel telephony: outbound dialing (REST) + Voicebot media stream (WebSocket).

Outbound flow
-------------
Dashboard "Call phone" -> POST /api/calls/phone
  -> we create the call record -> Exotel Calls/connect (From=patient, CallerId=ExoPhone, Url=flow)
  -> Exotel returns CallSid (stored on the record)
  -> patient answers -> Exotel flow runs the Voicebot applet -> wss://<host>/ws/exotel
  -> "start" event carries call_sid -> we match the record -> patient memory -> pipeline.

Inbound flow
------------
ExoPhone -> flow -> Voicebot applet -> wss://<host>/ws/exotel -> patient looked up by caller number.
"""

import httpx
from fastapi import WebSocket
from loguru import logger
from pipecat.runner.utils import parse_telephony_websocket
from pipecat.serializers.exotel import ExotelFrameSerializer
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport

from .agent.pipeline import run_call
from .agent.session import create_session
from .config import get_settings
from .db import get_db
from .models import normalize_indian_phone
from .telemetry import emit


class ExotelError(RuntimeError):
    pass


async def place_outbound_call(call_id: str, patient_phone: str) -> dict:
    s = get_settings()
    if not (s.exotel_api_key and s.exotel_api_token and s.exotel_account_sid):
        raise ExotelError("Exotel credentials missing in .env")
    if not s.exotel_flow_url:
        raise ExotelError(
            "EXOTEL_FLOW_URL is not set. Create an App Bazaar flow with a Voicebot applet pointing to "
            "wss://<PUBLIC_HOST>/ws/exotel, then put http://my.exotel.com/<sid>/exoml/start_voice/<app_id> in .env"
        )
    url = f"https://{s.exotel_subdomain}/v1/Accounts/{s.exotel_account_sid}/Calls/connect.json"
    data = {
        "From": patient_phone,
        "CallerId": s.exotel_caller_id,
        "Url": s.exotel_flow_url,
        "CallType": "trans",
        "TimeLimit": "900",
        "TimeOut": "30",
        "CustomField": call_id,
    }
    if s.public_base_url:
        data["StatusCallback"] = f"{s.public_base_url.rstrip('/')}/webhooks/exotel/status"
        data["StatusCallbackContentType"] = "application/json"
        data["StatusCallbackEvents[0]"] = "terminal"
    emit(call_id, "exotel", f"dialing {patient_phone[:-4]}XXXX via ExoPhone {s.exotel_caller_id}")
    async with httpx.AsyncClient(timeout=15, auth=(s.exotel_api_key, s.exotel_api_token)) as client:
        r = await client.post(url, data=data)
    if r.status_code >= 300:
        emit(call_id, "error", f"Exotel API {r.status_code}: {r.text[:300]}")
        raise ExotelError(f"Exotel API {r.status_code}: {r.text[:300]}")
    call = r.json().get("Call", {})
    emit(call_id, "exotel", f"Exotel accepted call sid={call.get('Sid')} status={call.get('Status')}")
    return call


async def handle_exotel_websocket(websocket: WebSocket) -> None:
    await websocket.accept()
    _, call_data = await parse_telephony_websocket(websocket)
    call_sid = call_data.call_id
    caller = call_data.from_number or ""
    db = get_db()
    logger.info(f"☎️  Exotel stream connected call_sid={call_sid} from={caller[-4:] if caller else '?'} custom={call_data.get('custom_parameters')}")

    # 1) outbound call we placed -> match by CallSid
    record = await db.calls.find_one({"exotel_call_sid": call_sid}) if call_sid else None
    direction = "outbound"
    patient_id = record["patient_id"] if record else None
    # 2) inbound -> look the caller up by phone number
    if not patient_id and caller:
        direction = "inbound"
        try:
            p = await db.patients.find_one({"phone": normalize_indian_phone(caller)})
            patient_id = p["_id"] if p else None
        except ValueError:
            patient_id = None
    if not patient_id:
        logger.warning(f"No patient matched for call_sid={call_sid} caller={caller}; closing stream")
        await websocket.close()
        return

    session = await create_session(
        patient_id, channel="phone", direction=direction, call_id=record["_id"] if record else None, exotel_call_sid=call_sid
    )
    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            serializer=ExotelFrameSerializer(stream_sid=call_data.stream_id, call_sid=call_sid),
        ),
    )
    await run_call(transport, session)
