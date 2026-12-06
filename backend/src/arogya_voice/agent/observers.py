"""Terminal observability: one readable line per pipeline event, tagged with call_id.

Shows: VAD, what the user said (STT), every Gemini request (+ full prompt at DEBUG),
streamed response, tool calls, TTS start, barge-ins, per-service TTFB and the
end-to-end "user stopped -> bot audio" latency breakdown.
"""

import json
import time

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ErrorFrame,
    FunctionCallInProgressFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
    TTSStartedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import LLMUsageMetricsData, TTFBMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.services.llm_service import LLMService
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService

from ..config import get_settings
from ..telemetry import emit


class TerminalLogObserver(BaseObserver):
    def __init__(self, call_id: str, llm_model: str, tts_label: str):
        super().__init__()
        self._cid = call_id
        self._llm_model = llm_model
        self._tts_label = tts_label
        self._debug = get_settings().log_level.upper() == "DEBUG"
        self._seen: set[int] = set()
        self._llm_text = ""
        self._llm_t0: float | None = None
        self._llm_first: float | None = None
        self._user_stop_t: float | None = None
        # Pipecat pushes an InterruptionFrame at the start of every user turn, even when
        # the bot is silent; it is only a real barge-in while the bot is speaking.
        self._bot_speaking = False

    def _once(self, frame) -> bool:
        # A frame is pushed through every processor, and broadcast frames have an
        # upstream+downstream sibling pair: log each logical event exactly once.
        sib = getattr(frame, "broadcast_sibling_id", None)
        if frame.id in self._seen or (sib is not None and sib in self._seen):
            return False
        self._seen.add(frame.id)
        if len(self._seen) > 5000:
            self._seen.clear()
        return True

    async def on_push_frame(self, data: FramePushed):
        f, src = data.frame, data.source
        if not self._once(f):
            return
        cid = self._cid

        if isinstance(f, UserStartedSpeakingFrame):
            emit(cid, "vad", "user started speaking")
        elif isinstance(f, UserStoppedSpeakingFrame):
            self._user_stop_t = time.perf_counter()
            emit(cid, "vad", "user turn ended (VAD + smart-turn)")
        elif isinstance(f, InterimTranscriptionFrame):
            if self._debug:
                emit(cid, "stt", f"interim: {f.text!r}")
        elif isinstance(f, TranscriptionFrame):
            lang = f" lang={f.language}" if getattr(f, "language", None) else ""
            emit(cid, "stt", f"USER SAID: {f.text!r}{lang}", text=f.text)
        elif isinstance(f, LLMContextFrame) and isinstance(data.destination, LLMService):
            msgs = f.context.get_messages()
            last_user = next((m for m in reversed(msgs) if isinstance(m, dict) and m.get("role") == "user"), None)
            preview = ""
            if last_user:
                c = last_user.get("content")
                preview = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)[:120]
            emit(cid, "llm_req", f"Gemini request model={self._llm_model} messages={len(msgs)} last_user={preview[:120]!r}")
            if self._debug:
                logger.bind(call_id=cid).debug("FULL LLM CONTEXT:\n" + json.dumps(msgs, ensure_ascii=False, indent=1, default=str)[:6000])
            self._llm_t0, self._llm_first, self._llm_text = time.perf_counter(), None, ""
        elif isinstance(f, LLMFullResponseStartFrame) and isinstance(src, LLMService):
            self._llm_text = ""
        elif isinstance(f, LLMTextFrame) and isinstance(src, LLMService):
            if self._llm_first is None and self._llm_t0:
                self._llm_first = time.perf_counter()
            self._llm_text += f.text
        elif isinstance(f, LLMFullResponseEndFrame) and isinstance(src, LLMService):
            ttft = f"{int((self._llm_first - self._llm_t0) * 1000)} ms" if self._llm_first and self._llm_t0 else "n/a"
            if self._llm_text.strip():
                emit(cid, "llm_res", f"Gemini replied (ttft {ttft}): {self._llm_text.strip()!r}", text=self._llm_text.strip())
            self._llm_text = ""
        elif isinstance(f, FunctionCallInProgressFrame):
            emit(cid, "llm_res", f"Gemini requested tool: {f.function_name}({json.dumps(f.arguments, ensure_ascii=False)})")
        elif isinstance(f, TTSStartedFrame) and isinstance(src, TTSService):
            emit(cid, "tts", f"synthesizing speech ({self._tts_label})")
        elif isinstance(f, BotStartedSpeakingFrame):
            self._bot_speaking = True
            extra = ""
            if self._user_stop_t:
                extra = f" — {int((time.perf_counter() - self._user_stop_t) * 1000)} ms after user turn ended"
                self._user_stop_t = None
            emit(cid, "tts", f"bot started speaking{extra}")
        elif isinstance(f, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            emit(cid, "tts", "bot stopped speaking")
        elif isinstance(f, InterruptionFrame):
            if self._bot_speaking:
                emit(cid, "vad", "user interrupted the bot (barge-in) → audio flushed")
        elif isinstance(f, MetricsFrame):
            for d in f.data:
                if isinstance(d, TTFBMetricsData) and d.value:
                    kind = "STT" if "STT" in d.processor else "LLM" if "LLM" in d.processor else "TTS" if "TTS" in d.processor else d.processor
                    emit(cid, "latency", f"{kind} TTFB {int(d.value * 1000)} ms ({d.processor})")
                elif isinstance(d, LLMUsageMetricsData):
                    u = d.value
                    emit(cid, "info", f"LLM tokens: prompt={u.prompt_tokens} completion={u.completion_tokens}")
        elif isinstance(f, ErrorFrame):
            emit(cid, "error", f"{f.error}")


def latency_breakdown_handler(call_id: str):
    async def on_latency_breakdown(observer, breakdown):
        parts = " | ".join(f"{c.label} {int(c.duration_secs * 1000)}" for c in breakdown.contributions)
        emit(call_id, "latency", f"USER→BOT {int(breakdown.total_secs * 1000)} ms  [{parts}]", total_ms=int(breakdown.total_secs * 1000))

    return on_latency_breakdown


__all__ = ["TerminalLogObserver", "latency_breakdown_handler", "STTService"]
