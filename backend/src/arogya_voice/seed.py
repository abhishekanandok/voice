"""Seed demo data: doctors, two demo patients (with one upcoming appointment), and the clinic KB.

    uv run python -m arogya_voice.seed          # add demo data (idempotent for doctors/KB)
    uv run python -m arogya_voice.seed --reset  # wipe the arogya_voice DB first
"""

import asyncio
import sys
from datetime import datetime, timedelta, timezone

from . import rag, telemetry
from .config import get_settings
from .db import ensure_indexes, get_db

DOCTORS = [
    {"_id": "doc_sharma", "name": "Dr. Anil Sharma", "department": "General Medicine", "languages": ["hi", "en"],
     "schedule": {"days": [0, 1, 2, 3, 4, 5], "start": "10:00", "end": "14:00", "slot_minutes": 20}},
    {"_id": "doc_iyer", "name": "Dr. Kavya Iyer", "department": "Diabetology", "languages": ["en", "hi", "ta"],
     "schedule": {"days": [0, 2, 4], "start": "16:00", "end": "19:00", "slot_minutes": 20}},
    {"_id": "doc_khan", "name": "Dr. Imran Khan", "department": "Cardiology", "languages": ["hi", "en", "ur"],
     "schedule": {"days": [1, 3, 5], "start": "11:00", "end": "15:00", "slot_minutes": 30}},
    {"_id": "doc_rao", "name": "Dr. Sneha Rao", "department": "Pediatrics", "languages": ["en", "hi", "te"],
     "schedule": {"days": [0, 1, 2, 3, 4], "start": "09:30", "end": "13:00", "slot_minutes": 15}},
]

PATIENTS = [
    {"_id": "pat_demo_ramesh", "name": "Ramesh Kumar", "phone": "+919000000001", "dob": "1968-04-12", "gender": "Male",
     "preferred_language": "hinglish", "city": "Bengaluru", "conditions": ["Type 2 diabetes", "Hypertension"],
     "medications": [{"name": "Metformin", "dose": "500 mg", "frequency": "twice daily"}, {"name": "Amlodipine", "dose": "5 mg", "frequency": "once daily"}],
     "allergies": ["Sulfa drugs"], "notes": "Prefers morning appointments.", "consent_recording": True},
    {"_id": "pat_demo_priya", "name": "Priya Nair", "phone": "+919000000002", "dob": "1991-09-03", "gender": "Female",
     "preferred_language": "en", "city": "Bengaluru", "conditions": ["Asthma"], "medications": [{"name": "Salbutamol inhaler", "dose": "", "frequency": "as needed"}],
     "allergies": [], "notes": "", "consent_recording": True},
]

KB = [
    ("Clinic timings, address and contact", "general", """# Clinic timings
Arogya Clinic OPD is open Monday to Saturday, 9:30 AM to 7:00 PM. The clinic is closed on Sundays and national holidays.
The pharmacy and laboratory open at 8:00 AM, Monday to Saturday.

# Address and directions
Arogya Clinic, 2nd floor, 14 MG Road, near Trinity Metro Station, Bengaluru 560001. Two-wheeler and car parking is available in the basement.

# Emergencies
Arogya Clinic is an outpatient clinic and does NOT have an emergency department or ambulance. In any emergency, call 112 or 108 immediately or go to the nearest hospital emergency.

# Contact
Reception phone: 080 4736 1113 (Monday to Saturday, 9:30 AM to 7:00 PM). WhatsApp messages are not monitored for medical advice."""),
    ("Doctors, departments and consultation fees", "general", """# General Medicine
Dr. Anil Sharma, General Physician (MBBS, MD). Available Monday to Saturday, 10:00 AM to 2:00 PM. Speaks Hindi and English. Consultation fee: Rs 600. Follow-up within 7 days: free.

# Diabetology
Dr. Kavya Iyer, Diabetologist (MD, DM Endocrinology). Available Monday, Wednesday and Friday, 4:00 PM to 7:00 PM. Speaks English, Hindi and Tamil. Consultation fee: Rs 900. Follow-up within 7 days: Rs 300.

# Cardiology
Dr. Imran Khan, Cardiologist (MD, DM Cardiology). Available Tuesday, Thursday and Saturday, 11:00 AM to 3:00 PM. Speaks Hindi, English and Urdu. Consultation fee: Rs 1200. ECG at the clinic: Rs 350.

# Pediatrics
Dr. Sneha Rao, Pediatrician (MD Pediatrics). Available Monday to Friday, 9:30 AM to 1:00 PM. Speaks English, Hindi and Telugu. Consultation fee: Rs 700. Vaccinations by appointment."""),
    ("Lab test preparation instructions", "lab", """# Fasting blood sugar (FBS)
Do not eat anything for 8 to 10 hours before the test. You may drink plain water. Come to the lab between 8:00 AM and 10:00 AM. Take your regular medicines only as your doctor has told you.

# Lipid profile (cholesterol test)
Fast for 10 to 12 hours before the test; plain water is allowed. Avoid alcohol and fatty food the day before.

# HbA1c test
No fasting is needed for HbA1c. You can eat normally and come any time the lab is open.

# Thyroid profile (TSH, T3, T4)
No fasting needed. If you take thyroid medicine, ask your doctor whether to take it before or after the test.

# Report timings
Most blood test reports are ready the same day by 6:00 PM. Reports are shared on SMS with a download link, and printed copies are available at reception."""),
    ("Appointment, cancellation and payment policy", "general", """# Booking appointments
Appointments can be booked by phone, at reception, or through this phone assistant. Please arrive 10 minutes early and bring a photo ID, previous prescriptions and recent reports.

# Cancellation and rescheduling
You can cancel or reschedule free of charge up to 2 hours before the appointment. Walk-in patients are seen only if a slot is free.

# Payment
We accept cash, UPI, debit and credit cards. Cashless insurance is accepted only for Star Health and HDFC ERGO policies; for other insurers, pay and claim reimbursement. We do not currently accept CGHS.

# Teleconsultation
Video consultation is available with Dr. Anil Sharma and Dr. Kavya Iyer for follow-up patients only. The fee is the same as an in-person visit."""),
]


async def main(reset: bool) -> None:
    telemetry.setup_logging()
    db = get_db()
    if reset:
        await db.client.drop_database(get_settings().mongodb_db)
        print("database dropped")
    await ensure_indexes()
    for d in DOCTORS:
        await db.doctors.replace_one({"_id": d["_id"]}, d, upsert=True)
    now = datetime.now(timezone.utc)
    for p in PATIENTS:
        await db.patients.replace_one({"_id": p["_id"]}, {**p, "created_at": now}, upsert=True)

    # One upcoming appointment for Ramesh: next Monday/Wednesday/Friday 4:20 PM IST with Dr. Iyer
    tz = get_settings().tz
    day = datetime.now(tz).date() + timedelta(days=1)
    while day.weekday() not in (0, 2, 4):
        day += timedelta(days=1)
    starts = datetime(day.year, day.month, day.day, 16, 20, tzinfo=tz).astimezone(timezone.utc)
    await db.appointments.replace_one(
        {"_id": "apt_demo_ramesh"},
        {"_id": "apt_demo_ramesh", "patient_id": "pat_demo_ramesh", "doctor_id": "doc_iyer", "starts_at": starts,
         "status": "booked", "created_via": "seed", "created_at": now},
        upsert=True,
    )

    existing = {d["title"] async for d in db.kb_documents.find({}, {"title": 1})}
    for title, dep, text in KB:
        if title not in existing:
            r = await rag.ingest_document(title, text, dep, "en")
            print(f"KB: {title} -> {r['chunks']} chunks")
    print(f"seeded {len(DOCTORS)} doctors, {len(PATIENTS)} patients, appointment on {day}")


if __name__ == "__main__":
    asyncio.run(main("--reset" in sys.argv))
