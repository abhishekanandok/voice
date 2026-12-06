"""API schemas and small helpers."""

import re
import uuid
from datetime import date

from pydantic import BaseModel, Field, field_validator


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def normalize_indian_phone(raw: str) -> str:
    """Return +91XXXXXXXXXX for Indian mobiles/landlines; leave other E.164 numbers alone."""
    digits = re.sub(r"\D", "", raw or "")
    if raw.strip().startswith("+") and not digits.startswith("91"):
        return "+" + digits
    if digits.startswith("0091"):
        digits = digits[4:]
    elif digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    elif digits.startswith("0") and len(digits) == 11:
        digits = digits[1:]
    if len(digits) != 10:
        raise ValueError("Phone must be a 10-digit Indian number (optionally with +91)")
    return "+91" + digits


class Medication(BaseModel):
    name: str
    dose: str = ""
    frequency: str = ""


class PatientIn(BaseModel):
    name: str = Field(min_length=2)
    phone: str
    dob: date
    gender: str = ""
    preferred_language: str = "hinglish"  # hi | en | hinglish
    city: str = ""
    conditions: list[str] = []
    medications: list[Medication] = []
    allergies: list[str] = []
    notes: str = ""
    consent_recording: bool = True

    @field_validator("phone")
    @classmethod
    def _phone(cls, v: str) -> str:
        return normalize_indian_phone(v)


class KBDocIn(BaseModel):
    title: str
    department: str = "general"
    language: str = "en"
    text: str = Field(min_length=20)


class WebCallStart(BaseModel):
    patient_id: str


class PhoneCallStart(BaseModel):
    patient_id: str


class FactReview(BaseModel):
    status: str  # active | rejected
