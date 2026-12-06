"""Application settings, loaded from backend/.env."""

from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    # Google / Gemini
    gemini_api_key: str
    llm_model: str = "gemini-3.5-flash-lite"  # live call: lowest TTFT (~400 ms measured)
    postcall_model: str = "gemini-3.5-flash"  # offline: summaries, fact extraction, audit
    stt_model: str = "gemini-3.5-transcribe-live"
    tts_model: str = "gemini-3.8-flash-lite-tts"
    tts_voice: str = "Kore"
    # Google Cloud TTS (Chirp 3 HD): service-account JSON path, relative to backend/. Empty = Gemini TTS.
    google_tts_credentials: str = ""
    cloud_tts_voice: str = "Kore"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768

    # Data
    mongodb_uri: str
    mongodb_db: str = "arogya_voice"

    # Exotel
    exotel_account_sid: str = ""
    exotel_subdomain: str = "api.exotel.com"
    exotel_api_key: str = ""
    exotel_api_token: str = ""
    exotel_caller_id: str = ""
    exotel_flow_url: str = ""
    public_base_url: str = ""

    # Behaviour
    clinic_name: str = "Arogya Clinic"
    timezone: str = "Asia/Kolkata"
    require_identity_verification: bool = True
    # SmartTurn waits this long in silence before ending a turn it judged INCOMPLETE. Pipecat's default is 3 s,
    # which on phone calls added ~2.6 s to short replies ("Hello.", "Nothing.", "2002").
    turn_fallback_secs: float = 1.0
    rag_min_score: float = 0.65  # cosine threshold below which RAG returns found=false
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 7860

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
