"""One pipeline for every channel. Only the transport differs (WebRTC vs Exotel WS).

  transport.in → GeminiSTT → EmergencyDetector → user ctx → Gemini LLM (+tools)
               → OutputGuard → GeminiTTS → transport.out → assistant ctx
"""

import asyncio
from datetime import datetime, timezone

from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.google.gemini_live.stt import GeminiSTTService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.context.llm_context_summarization import LLMAutoContextSummarizationConfig
from pipecat.workers.runner import WorkerRunner

from ..config import get_settings
from ..db import get_db
from ..memory import process_finished_call
from ..telemetry import emit
from . import prompts
from .guards import EmergencyDetector, OutputGuard
from .language import LanguageTracker
from .observers import TerminalLogObserver, latency_breakdown_handler
from .session import CallSession
from .tools import SLOW_TOOLS, build_tools
from .tts import build_tts, tts_label

def _vad() -> SileroVADAnalyzer:
    # stop_secs=0.2 is the recommended pairing with the SmartTurn v3 end-of-turn model
    return SileroVADAnalyzer(params=VADParams(stop_secs=0.2))


def _turn_strategies() -> UserTurnStrategies:
    # Same SmartTurn v3 end-of-turn model as Pipecat's default, with a shorter silence fallback.
    # If the patient was only pausing, they barge in and the turn continues.
    analyzer = LocalSmartTurnAnalyzerV3(params=SmartTurnParams(stop_secs=get_settings().turn_fallback_secs))
    return UserTurnStrategies(stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=analyzer)])


async def _adaptation_phrases() -> list[str]:
    db = get_db()
    names = [d["name"] async for d in db.doctors.find({}, {"name": 1})]
    return [get_settings().clinic_name, *names, "appointment", "HbA1c", "OPD"][:50]


async def run_call(transport: BaseTransport, session: CallSession, *, wait_for_client: bool = True) -> None:
    st = get_settings()
    cid = session.call_id
    lang = session.language

    # ------------------------------------------------------------ services
    stt = GeminiSTTService(
        api_key=st.gemini_api_key,
        settings=GeminiSTTService.Settings(
            model=st.stt_model,
            languages=[Language.HI_IN, Language.EN_IN],
            adaptation_phrases=await _adaptation_phrases(),
        ),
    )
    llm = GoogleLLMService(
        api_key=st.gemini_api_key,
        settings=GoogleLLMService.Settings(
            model=st.llm_model,
            temperature=0.2,
            max_tokens=300,
            system_instruction=prompts.system_prompt(session),
        ),
    )
    tts = build_tts(lang)  # Cloud TTS or Gemini TTS; voice/language switched mid-call by LanguageTracker

    # Filler speech while slower tools run, so the line is never silent
    @llm.event_handler("on_function_calls_started")
    async def on_function_calls_started(service, function_calls):
        if any(fc.function_name in SLOW_TOOLS for fc in function_calls):
            await service.push_frame(TTSSpeakFrame(prompts.filler(session), append_to_context=False))

    # ------------------------------------------------------------ context / memory
    context = LLMContext(tools=ToolsSchema(standard_tools=build_tools(session)))
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=_vad(), user_turn_strategies=_turn_strategies()),
        assistant_params=LLMAssistantAggregatorParams(
            # short-term memory: older turns are auto-summarised to keep the prompt (and TTFT) small
            enable_auto_context_summarization=True,
            auto_context_summarization_config=LLMAutoContextSummarizationConfig(max_context_tokens=6000, max_unsummarized_messages=16),
        ),
    )
    user_agg, assistant_agg = aggregators.user(), aggregators.assistant()

    @user_agg.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        if message.content:
            session.add_turn("user", message.content)

    @assistant_agg.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator, message):
        if message.content:
            session.add_turn("assistant", message.content, interrupted=message.interrupted)

    # ------------------------------------------------------------ pipeline
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            LanguageTracker(session),  # before EmergencyDetector so its script uses the new language
            EmergencyDetector(session),
            user_agg,
            llm,
            OutputGuard(session),
            tts,
            transport.output(),
            assistant_agg,
        ]
    )

    latency_obs = UserBotLatencyObserver()
    latency_obs.add_event_handler("on_latency_breakdown", latency_breakdown_handler(cid))

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[TerminalLogObserver(cid, st.llm_model, tts_label()), latency_obs],
        enable_rtvi=False,
        idle_timeout_secs=90,
    )

    async def greet():
        text = prompts.greeting(session)
        emit(cid, "tts", f"scripted greeting (no LLM round-trip): {text!r}")
        # No session.add_turn here: TTSSpeakFrame appends to the LLM context, so the
        # assistant aggregator's on_assistant_turn_stopped already records this turn.
        await worker.queue_frames([TTSSpeakFrame(text)])

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        emit(cid, "call", f"client connected ({session.channel}) → greeting")
        await greet()

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        emit(cid, "call", "client disconnected → ending pipeline")
        await worker.cancel()

    p = session.patient
    emit(
        cid,
        "call",
        f"CALL START channel={session.channel} patient={p['name']} ({session.patient_id}) lang={lang} "
        f"verified={session.verified} | stt={st.stt_model} llm={st.llm_model} tts={tts_label()}",
        patient_id=session.patient_id,
        channel=session.channel,
    )
    snap = session.snapshot
    emit(
        cid,
        "context",
        f"preloaded memory: {len(snap['appointments'])} upcoming appt(s), {len(snap['summaries'])} past-call summaries, "
        f"{len(snap['facts'])} facts, {len(p.get('medications', []))} meds ({len(session.record_text)} chars)",
    )

    started = datetime.now(timezone.utc)
    try:
        await WorkerRunner(handle_sigint=False).run(worker)
    finally:
        ended = datetime.now(timezone.utc)
        dur = int((ended - started).total_seconds())
        await get_db().calls.update_one(
            {"_id": cid},
            {"$set": {"status": "completed", "ended_at": ended, "duration_secs": dur, "emergency": session.emergency, "escalated": session.escalated}},
        )
        await session.drain()
        emit(cid, "call", f"CALL END after {dur}s, {len(session.turns)} turns recorded")
        # Long-term memory update runs in the background (off the call path)
        asyncio.create_task(process_finished_call(cid, session.record_text))
