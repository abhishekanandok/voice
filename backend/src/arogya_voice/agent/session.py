"""Per-call state shared by tools, guards, observers and the pipeline."""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from ..db import get_db
from ..memory import load_patient_snapshot, render_patient_record
from ..models import new_id


@dataclass
class CallSession:
    call_id: str
    patient_id: str
    channel: str  # "web" | "phone"
    direction: str = "outbound"
    snapshot: dict = field(default_factory=dict)
    record_text: str = ""
    verified: bool = False
    failed_verifications: int = 0
    emergency: bool = False
    escalated: bool = False
    spoken_language: str = ""  # set by agent.language.LanguageTracker when the patient switches
    turns: list[dict] = field(default_factory=list)
    _bg: set = field(default_factory=set)

    @property
    def patient(self) -> dict:
        return self.snapshot["patient"]

    @property
    def preferred_language(self) -> str:
        return self.patient.get("preferred_language", "hinglish")

    @property
    def language(self) -> str:
        """Language to speak right now: what the patient last spoke, else their preference."""
        return self.spoken_language or self.preferred_language

    @property
    def first_name(self) -> str:
        return self.patient["name"].split()[0]

    # ---- persistence (fire-and-forget so the audio path never waits on the DB)
    def _bg_task(self, coro) -> None:
        # Motor returns Futures (not coroutines); ensure_future accepts both
        t = asyncio.ensure_future(coro)
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    def add_turn(self, role: str, text: str, **extra: Any) -> None:
        turn = {"role": role, "text": text, "ts": datetime.now(timezone.utc), **extra}
        self.turns.append(turn)
        self._bg_task(get_db().calls.update_one({"_id": self.call_id}, {"$push": {"turns": turn}}))

    def set_fields(self, **fields: Any) -> None:
        self._bg_task(get_db().calls.update_one({"_id": self.call_id}, {"$set": fields}))

    async def drain(self) -> None:
        if self._bg:
            await asyncio.gather(*self._bg, return_exceptions=True)


async def create_session(
    patient_id: str, channel: str, direction: str = "outbound", call_id: str | None = None, exotel_call_sid: str | None = None
) -> CallSession:
    """Create the DB call record (if needed) and preload all patient memory."""
    from ..config import get_settings

    snap = await load_patient_snapshot(patient_id)
    call_id = call_id or new_id("call")
    db = get_db()
    existing = await db.calls.find_one({"_id": call_id})
    if not existing:
        await db.calls.insert_one(
            {
                "_id": call_id,
                "patient_id": patient_id,
                "patient_name": snap["patient"]["name"],
                "channel": channel,
                "direction": direction,
                "status": "in_progress",
                "exotel_call_sid": exotel_call_sid,
                "started_at": datetime.now(timezone.utc),
                "turns": [],
            }
        )
    else:
        await db.calls.update_one({"_id": call_id}, {"$set": {"status": "in_progress", "started_at": datetime.now(timezone.utc)}})
    s = CallSession(call_id=call_id, patient_id=patient_id, channel=channel, direction=direction, snapshot=snap)
    s.record_text = render_patient_record(snap)
    s.verified = not get_settings().require_identity_verification
    logger.bind(call_id=call_id).debug(f"patient record:\n{s.record_text}")
    return s
