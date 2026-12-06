# Arogya Voice

A healthcare voice agent for Indian patients. It uses Pipecat, the Gemini API (LLM, STT, TTS and embeddings), MongoDB Atlas, and Exotel for phone calls. The architecture is described in [project.md](project.md); conventions for working on the code are in [CLAUDE.md](CLAUDE.md).

<img width="1898" height="1135" alt="image" src="https://github.com/user-attachments/assets/0995c317-45d6-4fa4-87f2-ef2c6a954e34" />
<img width="1918" height="1139" alt="image" src="https://github.com/user-attachments/assets/3aaccd5f-33fa-4302-a426-22c449cfc369" />
<img width="1911" height="1078" alt="image" src="https://github.com/user-attachments/assets/11fc44c2-1212-4d2c-a9ae-7ed16b557e4a" />


## Run (web test)

Copy `backend/.env.example` to `backend/.env` and fill in the keys, then:

```powershell
cd backend
uv sync
uv run python -m arogya_voice.seed      # demo doctors, 2 patients, clinic knowledge base
uv run arogya-voice                      # http://localhost:7860
```

1. Open http://localhost:7860.
2. Pick a patient (or create one), then click **🎙️ Talk in browser** and allow the microphone.
3. Identity verification is on by default, so the bot asks for a date of birth first. For the demo patient **Ramesh Kumar**, say *"baarah April unnees sau adsath"* (12-04-1968).
4. The terminal shows every step as it happens:

```
📞 CALL     CALL START channel=web patient=Ramesh Kumar …
📝 STT      USER SAID: 'Mera agla appointment kab hai?'
🤖→ LLM_REQ Gemini request model=gemini-3.5-flash-lite messages=12 …
🔧 TOOL     → get_upcoming_appointments({})
🤖← LLM_RES Gemini replied (ttft 467 ms): '…'
⏱️ LATENCY  USER→BOT 1878 ms [endpointing wait 200 | transcription 345 | LLM inference 462 | speech synthesis 849]
💾 MEMORY   summary saved: …       (after the call)
🛡️ GUARD    AUDIT: all assistant claims grounded ✔
```

To also print the full Gemini prompt on every turn, set `LOG_LEVEL=DEBUG` in `.env`. A complete log is written to `backend/logs/app.log`.

## Test the phone path without a phone

From `backend/`, with the server running:

```powershell
uv run python scripts/simulate_exotel_call.py              # Hinglish script, patient Ramesh
uv run python scripts/simulate_exotel_call.py --from +919000000002 --lang en
```

The script acts as Exotel. It streams 8 kHz audio of patient lines (generated with Gemini TTS) to `/ws/exotel` and saves the call to `backend/logs/sim_call.wav`, with the patient on the left channel and the bot on the right.

## Real phone calls with Exotel

1. **Expose the server over HTTPS/WSS.** Run `cloudflared tunnel --url http://localhost:7860` (or `ngrok http 7860`), then set `PUBLIC_BASE_URL=https://<your-tunnel-host>` in `backend/.env`.
2. **Create a flow in Exotel.** In App Bazaar, create a new app and add a **Voicebot** applet with URL `wss://<your-tunnel-host>/ws/exotel`. Make sure Exotel support has enabled **bidirectional streaming** on the account.
3. **Copy the flow URL** into `backend/.env` as `EXOTEL_FLOW_URL=http://my.exotel.com/swaasta1/exoml/start_voice/<APP_ID>`.
4. **For inbound calls,** assign the same flow to ExoPhone `08047361113`. Callers are matched to patients by their phone number.
5. **Trial account limit.** Exotel trial accounts can only call **verified numbers**. Add your own mobile number under verified numbers in the Exotel dashboard, create a patient with that number, then click **📞 Call phone**.
6. **Restart the server** after editing `backend/.env`.

## Layout

```
project.md        architecture and design decisions
CLAUDE.md         working conventions for Claude Code
.claude/skills/   project skills (senior-software-engineer)
backend/
  pyproject.toml  dependencies (uv)
  .env.example    required settings
backend/src/arogya_voice/
  main.py         FastAPI: dashboard API, /api/offer (WebRTC), /ws/exotel, /ws/events
  agent/
    pipeline.py   shared pipeline: STT → EmergencyDetector → ctx → Gemini → OutputGuard → TTS
    prompts.py    system prompt + scripted greeting, filler, emergency and fallback lines
    tools.py      deterministic tools (verify, appointments, slots, RAG, history, escalate, end_call)
    guards.py     emergency keyword detector + output safety guard
    observers.py  terminal/dashboard logging + latency breakdown
    session.py    per-call state, transcript persistence
  memory.py       patient snapshot preload, history recall, post-call summary/facts/audit
  rag.py          chunking, Gemini embeddings, in-memory hybrid (vector + BM25) search
  telephony.py    Exotel outbound dialing + media-stream handler
  seed.py         demo data
backend/static/   dashboard (plain HTML/JS, no build step)
backend/scripts/  simulate_exotel_call.py
```
