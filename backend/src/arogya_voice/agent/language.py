"""Follow the patient's spoken language turn by turn.

Detection is deterministic (script + romanized-Hindi markers), not left to the LLM:
* Devanagari script                          -> "hi"
* Devanagari mixed with Latin (code-switch)  -> "hinglish"
* Latin with romanized Hindi words           -> "hinglish"
* Latin with enough English content words    -> "en"
* Too short / neutral ("yes", "okay", "hello", numbers) -> None = keep current language

On a change, LanguageTracker updates the session (scripted lines follow it), sends
Gemini a re-rendered system prompt ("reply ONLY in X") and switches the TTS language.
It sits before EmergencyDetector so even the emergency script uses the new language.
"""

import re

from pipecat.frames.frames import Frame, LLMUpdateSettingsFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.google.llm import GoogleLLMService

from ..telemetry import emit
from . import prompts
from .session import CallSession
from .tts import tts_switch_frame

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN = re.compile(r"[A-Za-z]")
_LATIN_WORD = re.compile(r"[A-Za-z]+")

# Romanized Hindi words that are not also common English words ("main", "me", "to", "the" excluded).
HINGLISH_MARKERS = {
    "hai", "hain", "ho", "hoon", "hu", "hun", "tha", "thi", "nahi", "nahin", "nhi", "kya", "kyun", "kyon", "kab",
    "kaise", "kaun", "kaunsi", "kaunsa", "kitna", "kitne", "kitni", "kahan", "mera", "meri", "mere", "mujhe", "mujhko",
    "aap", "aapka", "aapki", "aapke", "apna", "apni", "apne", "hum", "hamara", "humara", "tum", "yeh", "ye", "woh", "wo",
    "ka", "ki", "ke", "ko", "se", "mein", "par", "aur", "bhi", "toh", "ji", "haan", "haa", "accha", "achha", "acha",
    "theek", "thik", "chahiye", "chahta", "chahti", "karna", "karo", "kariye", "karein", "karke", "raha", "rahi", "rahe",
    "gaya", "gayi", "dard", "bukhar", "bukhaar", "dawai", "dawa", "kal", "aaj", "abhi", "bata", "batao", "bataiye",
    "batayein", "sakte", "sakta", "sakti", "lena", "loon", "lijiye", "dijiye", "wala", "wali", "kuch", "sab", "bahut",
    "thoda", "pet", "khana", "khaali", "khali", "din", "subah", "shaam", "baje", "namaste", "namaskar", "dhanyavaad",
    "dhanyawad", "shukriya", "bas", "itna", "itni", "padega", "padegi", "hoga", "hogi", "milega", "milegi", "chalega",
    # Hindi numbers, so a Hinglish date of birth ("baarah April unnees sau adsath") is not read as English
    "ek", "teen", "chaar", "char", "paanch", "panch", "chhe", "chhah", "saat", "aath", "nau", "gyarah", "barah", "baarah",
    "terah", "chaudah", "pandrah", "solah", "satrah", "atharah", "unnees", "unnis", "bees", "tees", "chaalis", "pachaas",
    "saath", "sattar", "assi", "nabbe", "sau", "hazaar", "hazar", "tarikh", "taarikh", "saal",
}
# Words that say nothing about the language: never enough on their own to switch.
NEUTRAL_WORDS = {
    "hello", "hi", "hey", "ok", "okay", "yes", "yeah", "yep", "no", "nope", "please", "thanks", "thank", "you", "sorry",
    "bye", "hmm", "hm", "uh", "um", "sir", "madam", "doctor", "dr", "appointment", "test", "clinic",
    # English numbers and months: patients say dates and numbers in English inside any language
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty",
    "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "first", "second", "third", "fourth",
    "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth",
    "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth", "thirtieth", "th", "st", "nd", "rd",
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
    "december",
}


def detect_language(text: str) -> str | None:
    """Return "hi" | "hinglish" | "en", or None when the utterance is too short/neutral to tell."""
    dev = len(_DEVANAGARI.findall(text))
    lat = len(_LATIN.findall(text))
    if dev + lat < 4:
        return None
    if dev:
        return "hi" if dev / (dev + lat) >= 0.85 else "hinglish"
    words = [w.lower() for w in _LATIN_WORD.findall(text)]
    markers = sum(w in HINGLISH_MARKERS for w in words)
    content = [w for w in words if w not in NEUTRAL_WORDS and w not in HINGLISH_MARKERS]
    if markers >= 2 or (markers == 1 and markers >= len(content)):
        return "hinglish"
    if markers == 0 and len(content) >= 3:
        return "en"
    return None


class LanguageTracker(FrameProcessor):
    def __init__(self, session: CallSession):
        super().__init__(name="LanguageTracker")
        self._s = session

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame):
            lang = detect_language(frame.text or "")
            old = self._s.language
            if lang and lang != old:
                self._s.spoken_language = lang
                self._s.set_fields(spoken_language=lang)
                emit(self._s.call_id, "context", f"language switch {old} → {lang} (patient said {frame.text!r})")
                # Downstream frames reach the LLM before this turn's context does, so the
                # very next reply already uses the new instruction and voice language.
                await self.push_frame(
                    LLMUpdateSettingsFrame(delta=GoogleLLMService.Settings(system_instruction=prompts.system_prompt(self._s)))
                )
                if tts_frame := tts_switch_frame(old, lang):
                    await self.push_frame(tts_frame)
        await self.push_frame(frame, direction)
