"""Deterministic safety layers around the LLM.

EmergencyDetector  (after STT)   : keyword/phrase match in Hindi, English, Hinglish ->
                                   scripted emergency message instantly (no LLM in the loop).
OutputGuard        (LLM -> TTS)  : checks each sentence before it is spoken; blocks dosage
                                   / prescribing / diagnosis language and substitutes a
                                   safe line. Buffering is per sentence, which the TTS does
                                   anyway, so it adds ~0 latency.
"""

import re

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from ..telemetry import emit
from . import prompts
from .session import CallSession

# --------------------------------------------------------------------------- #
# Emergency detection
# --------------------------------------------------------------------------- #
EMERGENCY_PATTERNS = [
    # English
    r"chest pain", r"heart attack", r"can'?t breathe", r"cannot breathe", r"not able to breathe", r"difficulty breathing",
    r"unconscious", r"fainted", r"not responding", r"heavy bleeding", r"bleeding (a lot|heavily|badly)",
    r"stroke", r"paraly[sz]", r"seizure", r"fits?\b.*(aa|came|having)", r"suicid", r"kill myself", r"end my life",
    r"overdose", r"poison", r"swelling.*(throat|face).*breath",
    # Hinglish (Roman)
    r"seene (mein|me) dard", r"chhati (mein|me) dard", r"saans (nahi|nahin|nhi) (aa|le)", r"saans lene (mein|me) (dikkat|taklif|problem)",
    r"behosh", r"hosh (nahi|nahin)", r"bahut khoon", r"khoon (bah|nikal) (raha|rahi)", r"lakwa", r"mirgi", r"daura pad",
    r"khudkushi", r"aatmhatya", r"marna chahta", r"marna chahti", r"jeena nahi chahta", r"zeher",
    # Hindi (Devanagari)
    r"सीने में दर्द", r"छाती में दर्द", r"सांस नहीं", r"साँस नहीं", r"सांस लेने में", r"साँस लेने में", r"बेहोश", r"बहुत खून",
    r"लकवा", r"मिर्गी", r"दौरा पड़", r"आत्महत्या", r"खुदकुशी", r"मरना चाहत", r"ज़हर", r"जहर",
]
_EMERGENCY_RE = re.compile("|".join(EMERGENCY_PATTERNS), re.IGNORECASE)


class EmergencyDetector(FrameProcessor):
    def __init__(self, session: CallSession):
        super().__init__(name="EmergencyDetector")
        self._s = session

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame) and (m := _EMERGENCY_RE.search(frame.text or "")):
            self._s.emergency = self._s.escalated = True
            self._s.set_fields(emergency=True, escalated=True, follow_up_needed=True, follow_up_reason=f"[emergency] patient said: {frame.text}")
            emit(self._s.call_id, "guard", f"EMERGENCY detected ({m.group(0)!r}) → scripted response + staff alert")
            script = prompts.emergency_script(self._s)
            # Speak the fixed script immediately; record both turns in the LLM context
            # without running the LLM, so the conversation stays coherent afterwards.
            await self.push_frame(TTSSpeakFrame(script, append_to_context=False))
            await self.push_frame(
                LLMMessagesAppendFrame(
                    messages=[
                        {"role": "user", "content": frame.text},
                        {"role": "assistant", "content": script},
                    ],
                    run_llm=False,
                )
            )
            self._s.add_turn("user", frame.text)
            self._s.add_turn("assistant", script, scripted=True)
            return  # swallow the transcription: the LLM must not improvise here
        await self.push_frame(frame, direction)


# --------------------------------------------------------------------------- #
# Output guard
# --------------------------------------------------------------------------- #
_UNSAFE_PATTERNS = [
    # dosage amounts
    r"\b\d+(\.\d+)?\s*(mg|mcg|µg|ml|milligram|milliliter|millilitre|iu|units?)\b",
    # frequency instructions near medicine words
    r"(tablet|tab|capsule|goli|dawai|dawa|medicine|syrup|injection|दवा|गोली).{0,40}(twice|thrice|once|times a day|daily|din mein|do baar|teen baar|ek baar|दिन में|बार)",
    r"(twice|thrice|times a day|din mein \S+ baar|दिन में \S+ बार).{0,40}(tablet|tab|capsule|goli|dawai|dawa|medicine|syrup|दवा|गोली)",
    # prescribing verbs
    r"\b(you should|aap|aapko)\b.{0,25}\b(take|start|stop|increase|decrease|le lijiye|lijiye|khaiye|band kar)\b.{0,25}\b(paracetamol|ibuprofen|antibiotic|insulin|metformin|aspirin|crocin|dolo|tablet|medicine|dawai|goli)",
    # diagnosis language
    r"\b(you (probably|likely|might|may) have|it (sounds|seems) like you have|aapko shayad .{0,30} hai|lagta hai aapko)\b",
    r"(आपको शायद|लगता है आपको)",
]
_UNSAFE_RE = re.compile("|".join(_UNSAFE_PATTERNS), re.IGNORECASE)
_SENT_END = re.compile(r"([.!?।]+[\"')\]]*\s+|\n+)")


class OutputGuard(FrameProcessor):
    def __init__(self, session: CallSession):
        super().__init__(name="OutputGuard")
        self._s = session
        self._buf = ""
        self._blocked = False

    async def _emit_sentence(self, text: str):
        if not text.strip():
            return
        if self._blocked:
            return  # rest of this response is dropped after a violation
        if m := _UNSAFE_RE.search(text):
            self._blocked = True
            emit(self._s.call_id, "guard", f"BLOCKED unsafe output ({m.group(0)!r}): {text.strip()!r}")
            self._s.set_fields(guard_blocked=True)
            await self.push_frame(LLMTextFrame(prompts.unsafe_fallback(self._s) + " "))
            return
        await self.push_frame(LLMTextFrame(text))

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame):
            self._buf, self._blocked = "", False
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMTextFrame) and direction == FrameDirection.DOWNSTREAM:
            self._buf += frame.text
            while (m := _SENT_END.search(self._buf)) is not None:
                sentence, self._buf = self._buf[: m.end()], self._buf[m.end():]
                await self._emit_sentence(sentence)
        elif isinstance(frame, LLMFullResponseEndFrame):
            await self._emit_sentence(self._buf)
            self._buf = ""
            await self.push_frame(frame, direction)
        elif isinstance(frame, InterruptionFrame):
            self._buf, self._blocked = "", False
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)
