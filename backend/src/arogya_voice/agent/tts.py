"""Text-to-speech service selection and per-language voice settings.

Two backends, chosen by config:
* Google Cloud TTS, streaming Chirp 3 HD (used when GOOGLE_TTS_CREDENTIALS is set). About 210 ms to the
  first audio chunk, measured 2026-12-06, and Cloud quotas instead of the Gemini API's 100 requests a
  day per TTS model.
* Gemini TTS through the Gemini API (fallback). 550-930 ms to first audio.

Cloud voice names carry the locale ("hi-IN-Chirp3-HD-Kore"), so a language switch changes the voice too.
"""

from pathlib import Path

from pipecat.frames.frames import TTSUpdateSettingsFrame
from pipecat.services.google.tts import GeminiTTSService, GoogleTTSService
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language

from ..config import BACKEND_DIR, get_settings

GEMINI_TTS_STYLE = (
    "Speak warmly, calmly and clearly, like a caring receptionist at an Indian clinic. "
    "Natural Indian accent, moderate pace."
)


def tts_language(lang: str) -> Language:
    return Language.EN_IN if lang == "en" else Language.HI_IN


def cloud_credentials_path() -> Path | None:
    raw = get_settings().google_tts_credentials
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else BACKEND_DIR / p


def _cloud_voice(lang: str) -> str:
    locale = "en-IN" if lang == "en" else "hi-IN"
    return f"{locale}-Chirp3-HD-{get_settings().cloud_tts_voice}"


def tts_label() -> str:
    st = get_settings()
    if cloud_credentials_path():
        return f"cloud-tts/Chirp3-HD-{st.cloud_tts_voice}"
    return f"{st.tts_model}/{st.tts_voice}"


def build_tts(lang: str) -> TTSService:
    st = get_settings()
    if creds := cloud_credentials_path():
        return GoogleTTSService(
            credentials_path=str(creds),
            settings=GoogleTTSService.Settings(voice=_cloud_voice(lang), language=tts_language(lang)),
        )
    return GeminiTTSService(
        api_key=st.gemini_api_key,
        settings=GeminiTTSService.Settings(
            model=st.tts_model, voice=st.tts_voice, language=tts_language(lang), prompt=GEMINI_TTS_STYLE
        ),
    )


def tts_switch_frame(old: str, new: str) -> TTSUpdateSettingsFrame | None:
    """Settings update for a language switch, or None when the voice stays the same."""
    if tts_language(old) == tts_language(new):
        return None
    if cloud_credentials_path():
        delta = GoogleTTSService.Settings(voice=_cloud_voice(new), language=tts_language(new))
    else:
        delta = GeminiTTSService.Settings(language=tts_language(new))
    return TTSUpdateSettingsFrame(delta=delta)
