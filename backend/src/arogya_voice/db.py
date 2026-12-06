"""MongoDB access (Motor, async).

Collections
-----------
patients        profile + staff-entered clinical data (trusted)
doctors         doctor profiles + weekly schedule
appointments    source of truth for bookings
calls           one doc per call (web or phone), with full turn-by-turn transcript
call_summaries  post-call summary + embedding (episodic long-term memory)
memory_facts    facts extracted from calls (status: needs_review | active | rejected)
kb_documents    knowledge-base documents
kb_chunks       chunked KB text + embeddings (RAG)
"""

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import ASCENDING, DESCENDING

from .config import get_settings

_client: AsyncIOMotorClient | None = None


def get_db() -> AsyncIOMotorDatabase:
    global _client
    s = get_settings()
    if _client is None:
        _client = AsyncIOMotorClient(s.mongodb_uri, tz_aware=True, serverSelectionTimeoutMS=10000)
    return _client[s.mongodb_db]


async def ensure_indexes() -> None:
    db = get_db()
    await db.patients.create_index("phone", unique=True)
    await db.appointments.create_index([("patient_id", ASCENDING), ("starts_at", ASCENDING)])
    # A doctor slot can be booked only once (guards against double-booking races)
    await db.appointments.create_index(
        [("doctor_id", ASCENDING), ("starts_at", ASCENDING)],
        unique=True,
        partialFilterExpression={"status": "booked"},
        name="uniq_booked_slot",
    )
    await db.calls.create_index([("patient_id", ASCENDING), ("started_at", DESCENDING)])
    await db.calls.create_index("exotel_call_sid", sparse=True)
    await db.call_summaries.create_index([("patient_id", ASCENDING), ("created_at", DESCENDING)])
    await db.memory_facts.create_index([("patient_id", ASCENDING), ("status", ASCENDING)])
    await db.kb_chunks.create_index("doc_id")


def close_db() -> None:
    global _client
    if _client is not None:
        _client.close()
        _client = None
