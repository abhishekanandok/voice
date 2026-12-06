# Arogya Voice

**A multilingual AI phone receptionist for Indian clinics.** Patients call or are called, speak naturally in Hindi, English or Hinglish, and the assistant handles identity verification, appointment booking and rescheduling, and clinic questions. It answers only from the clinic's own data and never gives medical advice.

Built with [Pipecat](https://github.com/pipecat-ai/pipecat), Google Gemini, Google Cloud Text-to-Speech, MongoDB and [Exotel](https://exotel.com) telephony.

<div style="position: relative; padding-bottom: 62.5%; height: 0;"><iframe src="https://www.loom.com/embed/4c759967a5f549e9a0a07f53b3c23e38" frameborder="0" webkitallowfullscreen mozallowfullscreen allowfullscreen style="position: absolute; top: 0; left: 0; width: 100%; height: 100%;"></iframe></div>

<img width="1898" height="1135" alt="Dashboard: patients and live call transcript" src="https://github.com/user-attachments/assets/0995c317-45d6-4fa4-87f2-ef2c6a954e34" />
<img width="1918" height="1139" alt="Dashboard: knowledge base and call history" src="https://github.com/user-attachments/assets/3aaccd5f-33fa-4302-a426-22c449cfc369" />
<img width="1911" height="1078" alt="Terminal: live call log with latency breakdown" src="https://github.com/user-attachments/assets/11fc44c2-1212-4d2c-a9ae-7ed16b557e4a" />

---

## Contents

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the app](#running-the-app)
- [Phone calls with Exotel](#phone-calls-with-exotel)
- [Configuration reference](#configuration-reference)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Security and privacy](#security-and-privacy)

---

## What it does

| Capability | Details |
|---|---|
| **Talks like a receptionist** | Natural voice conversation in Hindi, English or Hinglish. Follows the patient if they switch language mid-call. |
| **Verifies identity** | Asks for the date of birth before sharing any personal information. |
| **Manages appointments** | Reads upcoming appointments, finds free slots, books, cancels and reschedules, always after the patient confirms. |
| **Answers clinic questions** | Timings, doctors, fees, test preparation and policies, from a knowledge base you upload (retrieval-augmented generation). |
| **Remembers patients** | Summaries of earlier calls and staff-approved facts are loaded at the start of each call. |
| **Stays safe** | Never diagnoses or suggests medicine. Detects emergencies and tells the caller to dial 112/108. Every call is audited afterwards for unsupported claims. |
| **Works on web and phone** | Test from the browser over WebRTC, then take real calls over Exotel. Both use the same pipeline. |
| **Shows everything** | The terminal and dashboard show live what the patient said, each Gemini request, tool calls and a per-turn latency breakdown. |

**Typical response time:** about 1.3–2.5 s from the patient finishing speaking to the bot's voice starting, measured on simulated phone calls.

## How it works

```
 Patient (browser / phone)
        │  audio
        ▼
 ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────────────┐
 │ Speech-to-   │──▶│ Language     │──▶│ Emergency    │──▶│ Gemini LLM           │
 │ text (Gemini)│   │ tracker      │   │ detector     │   │ + deterministic tools│
 └──────────────┘   └──────────────┘   └──────────────┘   └──────────┬───────────┘
                                                                     │ text
        ▲  audio    ┌──────────────┐   ┌──────────────┐              │
        └───────────│ Text-to-     │◀──│ Output       │◀─────────────┘
                    │ speech       │   │ safety guard │
                    └──────────────┘   └──────────────┘

 Tools (code, not the model) ──▶ MongoDB: patients, doctors, appointments, calls, memory
                              └─▶ Knowledge base: Gemini embeddings + BM25 hybrid search
```

Design principles:

- **Facts come from tools, never from the model.** Appointments, fees and timings reach the LLM only through database code or knowledge-base search. If a tool finds nothing, the bot says so.
- **Safety is enforced in code.** Emergency detection, the medical-advice guard and the booking-confirmation rule are not left to the prompt alone.
- **Nothing slow sits on the audio path.** Patient data is preloaded when the call starts. Database writes happen in the background.

The full design rationale is in [project.md](project.md).

## Requirements

| What | Why | Where to get it |
|---|---|---|
| **[uv](https://docs.astral.sh/uv/)** | Installs Python 3.12 and all dependencies | `pip install uv` or see the uv docs |
| **Gemini API key** | LLM, speech-to-text and embeddings | [Google AI Studio](https://aistudio.google.com/apikey) |
| **MongoDB** (6.0+) | Patients, appointments, call history and memory | [MongoDB Atlas](https://www.mongodb.com/atlas) free tier, or a local server |
| **Google Cloud service account** *(recommended)* | Low-latency text-to-speech | See [step 3](#3-recommended-set-up-google-cloud-text-to-speech) |
| **Exotel account** *(optional)* | Real phone calls | [exotel.com](https://exotel.com) |

> Pipecat does not support Python 3.13+ yet. uv installs Python 3.12 for the project automatically, whatever your system Python is.

## Installation

### 1. Clone and install

```bash
git clone https://github.com/abhishekanandok/voice.git
cd voice/backend
uv sync
```

### 2. Create your configuration

```bash
cp .env.example .env            # Windows PowerShell: Copy-Item .env.example .env
```

Open `backend/.env` and set at least:

```ini
GEMINI_API_KEY=your-gemini-api-key
MONGODB_URI=mongodb+srv://user:password@cluster.mongodb.net/
```

### 3. (Recommended) Set up Google Cloud Text-to-Speech

Without this step the app falls back to Gemini TTS. That works, but it is slower (550–930 ms before the voice starts) and the Gemini API allows only **100 TTS requests per day per model**, about 3–5 calls.

1. In the [Google Cloud Console](https://console.cloud.google.com), select or create a project with billing enabled.
2. Enable the **Cloud Text-to-Speech API**.
3. Go to **IAM & Admin → Service Accounts**, create a service account (no role needed), then open **Keys → Add key → JSON**.
4. Save the downloaded file as `backend/gcp-tts-key.json`. It is git-ignored.
5. Add to `backend/.env`:

   ```ini
   GOOGLE_TTS_CREDENTIALS=gcp-tts-key.json
   ```

The bot then uses Chirp 3 HD voices (`hi-IN` and `en-IN`), with roughly 200 ms before the voice starts.

### 4. Load demo data

```bash
uv run python -m arogya_voice.seed           # add --reset to wipe the database first
```

This creates sample doctors, slots, a clinic knowledge base, and two demo patients:

| Patient | Phone | Date of birth | Language |
|---|---|---|---|
| Ramesh Kumar | +91 90000 00001 | 12 April 1968 | Hinglish |
| Priya Nair | +91 90000 00002 | 3 September 1991 | English |

## Running the app

```bash
uv run arogya-voice
```

Open **http://localhost:7860**.

### Talk to the bot in your browser

1. Select a patient, or add your own under **Patients**.
2. Click **🎙️ Talk in browser** and allow microphone access.
3. The bot greets the patient and asks for their date of birth. For Ramesh, say *"twelfth April nineteen sixty-eight"* or *"baarah April unnees sau adsath"*.
4. Try things like:
   - *"Mera agla appointment kab hai?"*
   - *"What is the cardiologist's fee?"*
   - *"Can you reschedule my appointment?"*

### Use your own clinic data

From the dashboard you can:

- add and edit **patients** (name, phone, date of birth, preferred language, conditions, medications);
- upload **knowledge-base documents** (timings, fees, test preparation, policies) and test retrieval;
- review **facts** the bot learned from calls, which go into memory only after staff approve them;
- browse **call history** with full transcripts and summaries.

### Watch the live log

Each step of the call is printed to the terminal:

```
📞 CALL     CALL START channel=phone patient=Ramesh Kumar lang=hinglish
📝 STT      USER SAID: 'Mera agla appointment kab hai?'
🤖→ LLM_REQ Gemini request model=gemini-3.5-flash-lite messages=7
🔧 TOOL     → get_upcoming_appointments({})
🤖← LLM_RES Gemini replied (ttft 547 ms): 'Ramesh ji, aapka agla appointment kal…'
⏱️ LATENCY  USER→BOT 1560 ms [endpointing 200 | transcription 389 | LLM 541 | speech synthesis 348]
🛡️ GUARD    AUDIT: all assistant claims grounded ✔
```

Set `LOG_LEVEL=DEBUG` to also print every full prompt. The complete log is written to `backend/logs/app.log`.

### Test the phone path without a phone

With the server running, open a second terminal in `backend/`:

```bash
uv run python scripts/simulate_exotel_call.py                                  # Hinglish, Ramesh
uv run python scripts/simulate_exotel_call.py --lang en --from +919000000002   # English, Priya
uv run python scripts/simulate_exotel_call.py --lang switch                    # switches language mid-call
```

The script pretends to be Exotel. It speaks scripted patient lines over the real phone protocol and saves the conversation to `backend/logs/sim_call.wav` (patient on the left channel, bot on the right).

## Phone calls with Exotel

Exotel streams call audio to the app over a WebSocket, so the app must be reachable at a public `wss://` address.

1. **Expose the server.** For example, with a free Cloudflare tunnel:

   ```bash
   cloudflared tunnel --url http://localhost:7860
   ```

   Note the `https://<random>.trycloudflare.com` address it prints. It changes every time you restart the tunnel.

2. **Create a call flow.** In Exotel, go to **App Bazaar → Create**, add a **Voicebot** applet as the first step, and set its URL to:

   ```
   wss://<your-tunnel-host>/ws/exotel
   ```

   Save the flow and note its **App ID**.

3. **Update `backend/.env`:**

   ```ini
   EXOTEL_ACCOUNT_SID=your-account-sid
   EXOTEL_API_KEY=your-api-key
   EXOTEL_API_TOKEN=your-api-token
   EXOTEL_CALLER_ID=your-exophone-number
   EXOTEL_FLOW_URL=http://my.exotel.com/<account-sid>/exoml/start_voice/<app-id>
   PUBLIC_BASE_URL=https://<your-tunnel-host>
   ```

4. **Restart the server.** At startup it prints the exact Voicebot URL to use.

5. **Call.**
   - *Outbound:* click **📞 Call phone** on a patient in the dashboard.
   - *Inbound:* assign the flow to your ExoPhone in Exotel. Callers are matched to patients by phone number.

> **Exotel trial accounts** can only call numbers verified in the Exotel dashboard. The Voicebot applet needs **bidirectional streaming**, which Exotel support enables on request.

## Configuration reference

All settings live in `backend/.env`.

| Variable | Required | Default | Description |
|---|---|---|---|
| `GEMINI_API_KEY` | ✅ | | Gemini API key |
| `MONGODB_URI` | ✅ | | MongoDB connection string |
| `MONGODB_DB` | | `arogya_voice` | Database name |
| `GOOGLE_TTS_CREDENTIALS` | recommended | *(Gemini TTS)* | Path to a Cloud service-account JSON key, relative to `backend/` |
| `CLOUD_TTS_VOICE` | | `Kore` | Chirp 3 HD voice name |
| `EXOTEL_ACCOUNT_SID` | for phone | | Exotel account SID |
| `EXOTEL_SUBDOMAIN` | | `api.exotel.com` | Exotel API host for your region |
| `EXOTEL_API_KEY` / `EXOTEL_API_TOKEN` | for phone | | Exotel API credentials |
| `EXOTEL_CALLER_ID` | for phone | | Your ExoPhone number |
| `EXOTEL_FLOW_URL` | for phone | | URL of the flow containing the Voicebot applet |
| `PUBLIC_BASE_URL` | for phone | | Public HTTPS address of the server, used for call-status webhooks |
| `LLM_MODEL` | | `gemini-3.5-flash-lite` | Live conversation model; chosen for the lowest response time |
| `POSTCALL_MODEL` | | `gemini-3.5-flash` | Post-call summary, fact extraction and audit |
| `STT_MODEL` | | `gemini-3.5-transcribe-live` | Speech-to-text model |
| `TTS_MODEL` / `TTS_VOICE` | | `gemini-3.8-flash-lite-tts` / `Kore` | Used only when Cloud TTS is not configured |
| `CLINIC_NAME` | | `Arogya Clinic` | Name the bot uses for the clinic |
| `REQUIRE_IDENTITY_VERIFICATION` | | `true` | Ask for date of birth before sharing personal data |
| `TURN_FALLBACK_SECS` | | `1.0` | Longest silence before the bot replies when unsure the patient has finished |
| `RAG_MIN_SCORE` | | `0.65` | Knowledge-base match threshold; recalibrate if you change the KB or embedding model |
| `LOG_LEVEL` | | `INFO` | `DEBUG` prints full prompts |
| `PORT` | | `7860` | Server port |

## Project structure

```
├── README.md
├── project.md                    Architecture and design decisions
├── CLAUDE.md                     Engineering conventions and rules
└── backend/
    ├── pyproject.toml            Dependencies (managed by uv)
    ├── .env.example              Configuration template
    ├── scripts/
    │   └── simulate_exotel_call.py   Phone-call simulator
    ├── static/                   Dashboard (plain HTML/JS, no build step)
    └── src/arogya_voice/
        ├── main.py               FastAPI app: dashboard API, WebRTC, Exotel WebSocket
        ├── config.py             Settings loaded from .env
        ├── db.py / models.py     MongoDB access and data models
        ├── memory.py             Patient snapshot, call history, post-call summary and audit
        ├── rag.py                Knowledge base: chunking, embeddings, hybrid search
        ├── telephony.py          Exotel dialing and media stream
        ├── seed.py               Demo data
        └── agent/
            ├── pipeline.py       The voice pipeline shared by web and phone
            ├── prompts.py        System prompt and scripted lines (hi / en / hinglish)
            ├── tools.py          Deterministic tools: verify, appointments, slots, search…
            ├── guards.py         Emergency detector and medical-advice guard
            ├── language.py       Detects the patient's language each turn
            ├── tts.py            Text-to-speech selection (Cloud TTS or Gemini)
            ├── session.py        Per-call state and background persistence
            └── observers.py      Live logging and latency breakdown
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `429 Too Many Requests` from TTS; the bot goes silent | Gemini TTS daily quota (100 requests/model) is used up. Set up [Cloud Text-to-Speech](#3-recommended-set-up-google-cloud-text-to-speech). |
| `Unknown name "speechConfig"` | An older google-genai default API version. The shared client in `genai.py` already pins `v1beta`; use it for new code. |
| Phone rings, but nothing is said after you pick up | Exotel never reached the server. Check that the Voicebot URL starts with `wss://`, matches your **current** tunnel address and ends in `/ws/exotel`, and that `EXOTEL_FLOW_URL` points to that flow. The server log shows `Exotel stream connected` when it works. |
| Calls to your mobile fail on a trial account | Verify your number in the Exotel dashboard. |
| `uv sync` fails on Python 3.13/3.14 | Run `uv python install 3.12`; uv then uses it for the project. |
| Code changes have no effect | The server does not auto-reload. Stop it (Ctrl+C) and start it again. |

## Security and privacy

- **Keep secrets out of git.** `backend/.env`, `*-key.json`, logs and recordings are git-ignored; keep it that way.
- **The dashboard has no login.** It is meant for `localhost`. A public tunnel exposes the dashboard and patient API too, so use it only with demo data, or put authentication in front before handling real patients.
- **Patient data is sensitive** (India's DPDP Act). Phone numbers are masked in logs, and facts extracted by the AI need staff approval before they are used.
- **This is not a medical device.** The assistant handles scheduling and clinic information only. It does not diagnose or advise on treatment.
