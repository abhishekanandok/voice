# CLAUDE.md

Healthcare voice agent for Indian patients (Hindi, English, Hinglish). Pipecat pipeline, Gemini for LLM/STT/TTS/embeddings, MongoDB Atlas, Exotel telephony. Design and rationale: [project.md](project.md). Setup: [README.md](README.md).

For architecture, design or review work, use the `senior-software-engineer` skill in [.claude/skills/](.claude/skills/).

## Commands

All from `backend/` (Python 3.12, managed by `uv`; the system Python is 3.14, which Pipecat does not support):

```powershell
uv sync                                         # install
uv run arogya-voice                             # server + dashboard on http://localhost:7860
uv run python -m arogya_voice.seed [--reset]    # demo doctors, patients, KB (--reset drops the DB)
uv run python scripts/simulate_exotel_call.py   # end-to-end phone test without a phone (server must be running)
```

The server does not auto-reload. Restart it after code changes: stop whatever listens on port 7860, then start it again.

## Non-negotiable rules for this codebase

1. **Facts come from tools, never from the model.** Appointments, fees, timings, doctor info and patient data must reach the LLM only through `agent/tools.py` (deterministic DB code) or `rag.search`. Do not add prompt text that states clinic facts, and do not let the LLM "fill in" when a tool returns nothing.
2. **The bot is not a doctor.** No diagnosis, medicine, dose or report interpretation. `agent/guards.py` enforces this after the LLM. When you change prompts or add tools, keep the guards and test them (see Testing).
3. **Latency is a feature.** Nothing on the audio path may wait on MongoDB or other slow I/O:
   - persist through `CallSession.add_turn` / `set_fields`, which run in the background;
   - load patient context once at call start (`memory.load_patient_snapshot`);
   - scripted lines (greeting, filler, emergency) go straight to TTS with `TTSSpeakFrame`, with no LLM round trip.

   Check the `⏱️ LATENCY USER→BOT` log line before and after any change to the pipeline.
4. **Identity before personal data.** Tools that read patient data call `needs_verified()`. A new patient-data tool must do the same.
5. **One pipeline, two transports.** `agent/pipeline.run_call` serves both WebRTC (browser) and Exotel (phone). Don't fork the logic per channel; branch on `session.channel` only for wording (for example the recording disclosure).
6. **Secrets live only in `backend/.env`**, which is git-ignored. Never commit `.env`, `backend/logs/`, or recordings. Patient data is sensitive under the DPDP Act: don't log full phone numbers or clinical details at INFO level in new code.

## Gotchas (each cost real debugging time)

- **google-genai clients need `http_options={"api_version": "v1beta"}`.** The SDK default rejects TTS `speech_config` with "Unknown name speechConfig". Use the shared client in `genai.py`.
- **Motor returns Futures, not coroutines.** Use `asyncio.ensure_future`, not `create_task`, for fire-and-forget DB writes.
- **Pipecat 1.18 renames:**
  - `PipelineWorker` / `WorkerRunner` replace `PipelineTask` / `PipelineRunner`.
  - Tool schemas are in `pipecat.adapters.llm.schemas`.
  - A `FunctionSchema(handler=...)` registers itself, so don't also call `register_function`.
  - VAD goes in `LLMUserAggregatorParams(vad_analyzer=...)`. SmartTurn v3 is already the default end-of-turn strategy.
- **Broadcast frames arrive in pairs** (upstream and downstream siblings). Observers dedupe on `broadcast_sibling_id`.
- **Python regex `\w` does not match Devanagari vowel signs (matras).** Use `\S` or explicit `ऀ-ॿ` ranges in Hindi patterns.
- **Model choice is measured, not guessed.** `gemini-3.5-flash-lite` is the live LLM (~400 ms to first token). The 3.7 and 3.8 flash models took 1.3–4.8 s and are too slow for calls. Re-benchmark before changing `LLM_MODEL`.
- **TTS is Google Cloud TTS (Chirp 3 HD), not Gemini TTS**, when `GOOGLE_TTS_CREDENTIALS` points to a service-account key (`backend/gcp-tts-key.json`, git-ignored). Gemini API TTS models are capped at 100 requests/day per model even on paid Tier 1 (a call uses 20-40), and its first audio takes 550-930 ms against ~200 ms for Cloud TTS. Cloud voice names include the locale (`hi-IN-Chirp3-HD-Kore`), so `agent/tts.py` changes the voice on a language switch.
- **The RAG threshold (`rag_min_score=0.65`) was calibrated** on in-scope and out-of-scope questions. Recalibrate whenever the KB or embedding model changes.
- **The Exotel account is a trial:** outbound calls only reach verified numbers. Exotel needs a public `wss://` URL (cloudflared or ngrok) and bidirectional streaming enabled on the account.

## Testing

There is no test suite yet. Before calling a change done:

- **Guard changes:** run positive and negative examples through `_UNSAFE_RE` / `_EMERGENCY_RE` in Hindi (Devanagari), Hinglish and English.
- **Pipeline, prompt or tool changes:** run `scripts/simulate_exotel_call.py`. Read the server log for:
  - correct tool calls;
  - no unsupported claims (the post-call `AUDIT` line);
  - latency no worse than before.
- **RAG changes:** re-run the in-scope and out-of-scope retrieval check and report the score margin.

Report latency numbers and failures as measured. Don't round them into success.

## Conventions

- Code, identifiers, logs and prompts are in English. Patient-facing scripted lines have `hi`, `en` and `hinglish` variants (`prompts._lines`).
- Log call events through `telemetry.emit(call_id, kind, message)`, which feeds both the terminal and the dashboard. Don't use bare `print` or `logger` for call events.
- Dates are stored in UTC. Display them in `Asia/Kolkata` via `memory.fmt_dt`.
- IDs are prefixed strings (`pat_`, `call_`, `apt_`, `doc_`, `fact_`), created with `models.new_id`.
