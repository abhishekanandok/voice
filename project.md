# Arogya Voice: Healthcare Voice Agent for India

Architecture and design document, v1 (2026-12-06)

**Stack (as built):** Pipecat 1.18 · Gemini API only (LLM `gemini-3.5-flash-lite`, STT `gemini-3.5-transcribe-live`, TTS `gemini-3.8-flash-lite-tts`, embeddings `gemini-embedding-001`) · Exotel (telephony) · FastAPI · MongoDB Atlas

> **v1 implementation notes (2026-12-06).** These differ from the original design below:
> - **MongoDB Atlas** replaces Postgres + pgvector. RAG vectors are kept in an **in-process index** loaded from MongoDB. For a clinic-sized knowledge base, search takes under 1 ms with no extra network hop.
> - **No Redis in v1.** Call state lives in memory per call, and the dashboard event bus runs in-process. Add Redis when scaling to more than one worker.
> - **Gemini STT and TTS on the Gemini API key** replace Google Cloud STT and TTS, so no Google Cloud service account is needed.
> - **Measured latency** (simulated Exotel call from a laptop in India): about **1.7–2.2 s** from the patient finishing to the bot's first audio. Breakdown: end-of-turn wait 200 ms, transcription ~350 ms, LLM ~450–800 ms, Gemini TTS first audio ~550–850 ms.
>   The two biggest levers to reach ≤ 1.2 s are Google Cloud Chirp3-HD streaming TTS (~200 ms first audio, needs a GCP service account) and Gemini Live native audio. Both are listed in §16.
> - Run instructions and Exotel setup are in [README.md](README.md).

---

## 1. Goals and constraints

| # | Requirement | Design response |
|---|---|---|
| G1 | **Low latency on a phone call** (target ≤ 1.2 s from the user stopping speaking to the bot's first audio, p50) | Fully streaming pipeline, patient memory loaded *before* the call starts, RAG only when needed, servers in Mumbai (`asia-south1`), audio sent to TTS one sentence at a time |
| G2 | **No hallucination** (realistically: grounded answers, plus refusing or escalating when unsure) | Facts come only from tools or the database, RAG answers below a similarity threshold are refused, temperature is low, strict scope rules, output guard, post-call grounding audit |
| G3 | **Patient data plus short- and long-term memory** | Postgres holds patients, calls and facts. Redis holds live call state. A post-call job extracts facts and a summary into long-term memory |
| G4 | **Good RAG pipeline** | Hybrid search (pgvector + Postgres full-text), multilingual embeddings, metadata filters, a threshold gate and optional reranking |
| G5 | **Test on the web first, then telephony** | One shared `build_pipeline()`; only the **transport** changes (WebRTC for the web, a WebSocket with the Exotel serializer for phone calls) |
| G6 | **Every step visible in the terminal** | A custom Pipecat observer plus loguru, tagged with `call_id`: STT text, LLM request and response, tool calls, TTS, latency per stage |
| G7 | **Indian users** | Hindi, English and Hinglish (code-switching), Indian STT/TTS voices, Indian date and number formats, DPDP Act 2023 compliance |

Non-goals for v1: diagnosis, prescribing or dosing advice. The bot is an **administrative and informational assistant** (appointments, reminders, follow-ups, pre-visit instructions, FAQs, symptom intake that is triaged to humans). This scope decision is the single biggest anti-hallucination and liability control.

---

## 2. High-level architecture

```
                    ┌──────────────────────────── Web Dashboard (React/Vite) ─────────────────────────────┐
                    │  Patients CRUD │ Knowledge upload │ "Talk in browser" (WebRTC) │ "Call phone" │ Live transcript │
                    └───────┬───────────────────┬──────────────────────┬───────────────────┬─────────────────┘
                            │ REST              │ WebRTC (SDP offer)   │ REST              │ WS (events)
                            ▼                   ▼                      ▼                   ▼
┌──────────────────────────────────────────── FastAPI Backend (asia-south1) ───────────────────────────────────────────┐
│                                                                                                                       │
│  api/patients   api/kb   api/calls ──► Exotel REST (outbound dial)        ws/events (dashboard live feed)             │
│                                                                                                                       │
│  ┌──────────────────────────────── Call Runtime (one Pipecat pipeline per call) ──────────────────────────────────┐  │
│  │                                                                                                                 │  │
│  │  Transport IN ─► VAD(Silero) ─► STT(Google streaming) ─► UserAggregator ─► LLM(Gemini) ─► TTS(Google) ─► OUT   │  │
│  │   (WebRTC |                    + SmartTurn            (short-term ctx)    │  ▲  tools          (Chirp3 HD)      │  │
│  │    Exotel WS)                                                             ▼  │                                  │  │
│  │                                                          ┌────────────────────────────┐                         │  │
│  │                                                          │ Tool layer (deterministic) │                         │  │
│  │                                                          │ search_kb · get_appts ·    │                         │  │
│  │                                                          │ book_appt · escalate · ... │                         │  │
│  │                                                          └────────────┬───────────────┘                         │  │
│  │  Observers: TerminalLogObserver · LatencyObserver · TranscriptRecorder · DashboardPublisher                     │  │
│  └────────────────────────────────────────────────────────────────┬────────────────────────────────────────────────┘  │
│                                                                   │                                                   │
│  Post-call worker (async): summarize → extract facts → embed → store → grounding audit                               │
└───────────────┬─────────────────────────────┬──────────────────────────────┬──────────────────────────────────────────┘
                ▼                             ▼                              ▼
        Postgres + pgvector               Redis                      Google Cloud
   patients, calls, transcripts,     live call state,            Gemini (Vertex AI, asia-south1)
   memory_facts, call_summaries,     slot filling, locks,        STT v2 (Chirp), TTS (Chirp3 HD)
   kb_documents, kb_chunks           pub/sub for dashboard       Embeddings (gemini-embedding)

                ▲
                │  Phase 2
   PSTN caller ─► Exotel ─► Voicebot applet ─► wss://<host>/ws/exotel  (8 kHz PCM, base64 JSON frames)
```

### Key principle: one pipeline, two transports

```python
async def run_call(transport, call_ctx: CallContext):
    pipeline = build_pipeline(transport, call_ctx)   # identical for web and phone
    ...
```

| Phase | Transport | Audio | Use |
|---|---|---|---|
| 1 | `SmallWebRTCTransport` | 16 kHz Opus to PCM | Browser testing from the dashboard |
| 2 | `FastAPIWebsocketTransport` + `ExotelFrameSerializer` | 8 kHz 16-bit PCM | Real phone calls through Exotel |

Because of this split, everything tested on the web (prompts, tools, RAG, memory, logs) carries over to phone calls unchanged. Only audio quality and network timing differ.

---

## 3. Speech pipeline choice (the latency vs. control trade-off)

| Option | Pipeline | Voice-to-voice latency | Control and logs | Verdict |
|---|---|---|---|---|
| **A. Cascaded** (recommended) | Google STT → Gemini Flash (text) → Google TTS | ~0.9–1.3 s | Full text transcript at every stage, guardrails between stages, deterministic tools | **Default.** Meets G2 and G6 best |
| B. Speech-to-speech | Gemini Live (native audio) | ~0.5–0.8 s | Less control: transcripts are a side channel and an output guard can't run before audio plays | Optional `MODE=live` flag to A/B test later |

We build A first and keep B behind a config flag. The rest of the system (memory, RAG tools, logging, transports) is shared.

### Per-stage latency budget (cascaded, phone call)

| Stage | Budget | How we hit it |
|---|---|---|
| Exotel ↔ server network | 50–100 ms | Server in Mumbai (`asia-south1`); Exotel media is in India |
| End-of-turn detection | 200–300 ms | Silero VAD (`stop_secs≈0.2`) + SmartTurn model, so we don't wait for a long silence |
| STT final transcript | 100–250 ms | Streaming STT: interim results arrive while the user is still speaking |
| LLM time to first token | 300–500 ms | Gemini Flash-class model, short system prompt, memory preloaded, `thinking_budget=0` |
| TTS first audio | 150–250 ms | Streaming TTS, starting from the first complete sentence |
| **Total (p50)** | **~0.9–1.2 s** | |

Other latency tactics:
- **Preload, don't fetch.** When the call starts, one SQL round trip loads the patient profile, active medications, allergies, upcoming appointments and the last 3 call summaries into the system prompt. The model doesn't need a tool call for "who am I talking to".
- **Warm connections.** Create the Gemini, STT and TTS clients once at process start, not per call.
- **Filler on tools.** When a tool such as `search_knowledge_base` runs longer than about 400 ms, the bot says a short filler ("ek second, main check karti hoon…") so the line is never silent.
- **Barge-in.** `allow_interruptions=True`, so the bot stops speaking immediately when the user talks over it.
- **Context trimming.** Keep the last N turns verbatim and compress older turns into a running summary (see §5.1).
- **Metrics on by default.** `enable_metrics=True` gives time to first byte for each service, logged on every turn.

---

## 4. Pipecat pipeline (cascaded)

```python
pipeline = Pipeline([
    transport.input(),
    stt,                                   # GoogleSTTService, streaming, hi-IN + en-IN
    transcript_recorder.user(),            # writes user turns to DB and the dashboard
    context_aggregator.user(),             # short-term memory (LLMContext)
    llm,                                   # GoogleLLMService (Gemini), tools registered
    output_guard,                          # custom FrameProcessor: blocks unsafe or ungrounded text
    tts,                                   # GoogleTTSService (Chirp3-HD Indian voice)
    transport.output(),
    transcript_recorder.assistant(),
    context_aggregator.assistant(),
])

task = PipelineTask(
    pipeline,
    params=PipelineParams(
        allow_interruptions=True,
        enable_metrics=True,
        enable_usage_metrics=True,
        audio_in_sample_rate=8000 if phone else 16000,
        audio_out_sample_rate=8000 if phone else 24000,
    ),
    observers=[TerminalLogObserver(call_id), LatencyObserver(call_id), DashboardPublisher(call_id)],
)
```

Transport parameters: `vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2))` and `turn_analyzer=LocalSmartTurnAnalyzerV3()`.

### Language handling (India)
- STT: primary `hi-IN` with alternative `en-IN`. Chirp models handle Hinglish code-switching reasonably well. Pass phrase hints (doctor names, clinic name, common medicine names) to improve accuracy.
- LLM: the system prompt says *"Reply in the same language and script style the patient uses. If they mix Hindi and English, you may too. Keep replies under 2 sentences."*
- TTS: write Hindi output in Devanagari so pronunciation is correct, and Hinglish output in Latin script through an `en-IN` or `hi-IN` voice. Pick the voice from the patient's `preferred_language`.
- Read dates, times and numbers out loud in a natural form ("kal subah dus baje", "₹500"). A small text normalizer runs before TTS.
- Phase 3 can add Tamil, Telugu, Bengali, Marathi and others. Google STT and TTS support them, so only the voice and prompt mappings change.

---

## 5. Memory architecture

```
            ┌─────────────── during call ───────────────┐      ┌──── after call ────┐
 Working    │ LLMContext: last ~12 turns verbatim        │      │                    │
 memory     │ + rolling summary of older turns           │      │                    │
            ├────────────────────────────────────────────┤      │                    │
 Session    │ Redis  call:{id}  → slots (intent, date,   │ ───► │ Post-call worker   │
 state      │ doctor, confirmed?), flags (escalated),    │      │ 1. transcript →    │
            │ TTL 24h                                     │      │    summary         │
            ├────────────────────────────────────────────┤      │ 2. extract facts   │
 Long-term  │ Preloaded at call start (read-only):       │ ◄─── │    (JSON schema)   │
 memory     │ profile, meds, allergies, conditions,      │      │ 3. embed summary   │
 (Postgres) │ upcoming appts, last 3 call summaries      │      │ 4. upsert facts    │
            │ + tool `recall_patient_history(query)` for │      │    (with source    │
            │   older history (vector search)            │      │    call + turn)    │
            └────────────────────────────────────────────┘      └────────────────────┘
```

### 5.1 Short-term (in-call)
- Pipecat `LLMContext` holds the conversation messages.
- **Sliding window with a summary.** After about 12 turns, older turns are folded into a running summary message by a cheap async Gemini call that runs off the critical path, so the prompt stays small and LLM time to first token stays flat during long calls.
- **Structured slots in Redis.** Booking a slot, confirming it or flagging an escalation updates Redis. If a pipeline crashes or a call drops, a reconnect can resume.

### 5.2 Long-term (across calls)
- **Structured facts** (`memory_facts`): `type` (medication | allergy | condition | preference | social | appointment_note), `value`, `confidence`, `source_call_id`, `source_turn`, `status` (active | superseded | needs_review), `verified_by_staff`.
  - Facts the bot extracted are marked `needs_review` until a staff member confirms them in the dashboard. **Unverified clinical facts are never stated back to the patient as truth.** The prompt labels them, for example "patient mentioned on 2026-11-20 they take metformin (unverified)".
- **Episodic summaries** (`call_summaries`): a 3–5 line summary per call plus its embedding, for semantic recall.
- **Retrieval policy.** Recent and relevant history is preloaded. Older history is reachable only through the `recall_patient_history` tool, scoped to the current patient (no cross-patient leakage).

---

## 6. RAG pipeline (clinic knowledge base)

**What goes in:** clinic FAQs, doctor profiles and schedules, department info, fees, procedure prep instructions (fasting before tests, etc.), insurance and TPA info, and clinician-approved patient education content. **No open-web content.**

### Ingestion (offline, from the dashboard)
```
Upload (PDF/DOCX/MD/CSV) → parse → clean → structure-aware chunking
  (by heading/FAQ pair, 300–500 tokens, 50 overlap)
→ metadata {doc_id, title, section, department, language, version, approved_by, effective_date}
→ embed (gemini-embedding, multilingual, task_type=RETRIEVAL_DOCUMENT)
→ Postgres kb_chunks (pgvector HNSW index + tsvector GIN index)
```
For Hindi patients, store a Hindi translation of each FAQ as well. Multilingual embeddings handle cross-language queries, but same-language chunks retrieve better.

### Query time (inside the `search_knowledge_base` tool)
```
LLM calls search_knowledge_base(query, department?)
→ embed query (RETRIEVAL_QUERY)              ~80 ms
→ hybrid search in ONE SQL query:             ~20 ms
     vector top-20  ∪  full-text top-20  → Reciprocal Rank Fusion → top-4
→ threshold gate: if best score < τ  → return {"found": false}
→ return chunks WITH ids: [{"id":"kb_142","text":...,"source":"Fasting prep v3"}]
```
- Optional reranker (Vertex AI Ranking API or a small cross-encoder). Turn it on only if evaluation shows it helps, because it adds about 100–200 ms.
- **Grounding rule** in the prompt: *"Answer clinic questions only from `search_knowledge_base` results. If found=false, say you don't have that information and offer to connect to staff. Never use outside knowledge for clinic facts, fees, timings, or medical instructions."*
- Each answer records the chunk ids it used, so the post-call audit can check grounding.

### Evaluation
- A golden set of 100+ question-and-answer pairs in Hindi, English and Hinglish: recall@4, answer faithfulness (judged by an LLM), and the refusal rate on out-of-scope questions.
- Run it in CI whenever the knowledge base or prompts change.

---

## 7. Anti-hallucination and safety (defense in depth)

| Layer | Control |
|---|---|
| 1. Scope | The bot only does admin, info and intake work. It never diagnoses, prescribes or doses. Hard-coded refusal plus a handoff |
| 2. Data access | Appointments, doctors, fees and patient data come **only** from tool results (deterministic SQL). The LLM never invents slots, and it can't book without a tool returning `success` |
| 3. RAG gate | Below the similarity threshold the tool returns `found=false` and the bot says "I don't know" plus offers escalation |
| 4. Generation | `temperature=0.2`, short answers (≤ 2 sentences), the system prompt lists what *not* to do, and few-shot refusal examples |
| 5. Confirmation | Read back every action ("Dr. Sharma, Tuesday 10 December, 11 AM — confirm?") and call the tool only after a "yes" |
| 6. Output guard | A `FrameProcessor` between the LLM and TTS uses regex and rules to block dosage patterns ("500 mg twice"), diagnosis phrases and unsupported clinical claims, and swaps in a safe fallback |
| 7. Emergency detection | Keywords and intents (chest pain, saans nahi aa rahi, behosh, suicide…) trigger an immediate scripted response: "Please call 112 / 108 immediately", a staff alert and a transfer through Exotel |
| 8. Identity | Verify DOB or the last 4 digits before discussing any personal health info. Mobile number alone is not proof |
| 9. Post-call audit | An async LLM judge checks each bot turn against the tool and RAG outputs it used and flags unsupported claims on the dashboard |

---

## 8. Data model (Postgres)

```sql
patients(id uuid pk, name, phone_e164 unique, dob, gender, preferred_language,
         abha_id null, consent_recording bool, consent_at, created_at, updated_at)

patient_clinical(patient_id fk, conditions jsonb, medications jsonb, allergies jsonb,
                 notes text, updated_by, updated_at)            -- staff-entered, trusted

appointments(id, patient_id, doctor_id, starts_at, status, created_via)  -- source of truth
doctors(id, name, department, languages[], schedule jsonb)

calls(id uuid pk, patient_id, channel enum(web,phone), direction enum(in,out),
      exotel_call_sid, status, started_at, ended_at, recording_url, escalated bool)

call_turns(id, call_id, idx, role enum(user,assistant,tool), text, lang,
           stt_confidence, tool_name, tool_args jsonb, tool_result jsonb,
           latency_ms jsonb, created_at)                        -- full audit trail

call_summaries(call_id pk, patient_id, summary, embedding vector(768), created_at)

memory_facts(id, patient_id, type, value, confidence, status, verified_by_staff,
             source_call_id, source_turn, created_at, superseded_by)

kb_documents(id, title, department, language, version, approved_by, effective_date)
kb_chunks(id, doc_id, chunk_idx, text, metadata jsonb,
          embedding vector(768), tsv tsvector)                 -- HNSW + GIN indexes
```

---

## 9. Terminal observability ("see everything")

A custom `TerminalLogObserver` (Pipecat `BaseObserver`) plus loguru, one colorized line per event, every line tagged with `call_id`:

```
12:04:01.112 [c-7f3a] 📞 CALL START    channel=web patient=Ramesh Kumar (P-0012) lang=hi-IN
12:04:01.140 [c-7f3a] 🧠 CONTEXT       preloaded: profile, 2 meds, 1 allergy, 1 upcoming appt, 3 summaries (612 tokens)
12:04:03.870 [c-7f3a] 🎤 VAD           user started speaking
12:04:05.020 [c-7f3a] 🎤 VAD           user stopped speaking (smart-turn: complete, p=0.91)
12:04:05.190 [c-7f3a] 📝 STT  final    "mera appointment kab hai?"  conf=0.94  ttfb=168ms
12:04:05.192 [c-7f3a] 🤖 LLM  →        gemini-flash  msgs=7  tools=6  prompt_tokens=1034
12:04:05.540 [c-7f3a] 🤖 LLM  ←        tool_call get_upcoming_appointments({})   ttft=348ms
12:04:05.561 [c-7f3a] 🔧 TOOL ←        get_upcoming_appointments → 1 result (21ms)
12:04:05.880 [c-7f3a] 🤖 LLM  ←        "Aapka appointment Dr. Sharma ke saath 10 December, subah 11 baje hai."
12:04:06.090 [c-7f3a] 🔊 TTS           first audio ttfb=205ms  voice=hi-IN-Chirp3-HD-Kore
12:04:06.090 [c-7f3a] ⏱️  LATENCY       user-stop→bot-audio = 1070 ms  (stt 168 | llm 348+319 | tool 21 | tts 205)
```

- `LOG_LEVEL=DEBUG` additionally prints the full LLM request payload (system prompt and messages) and the raw tool JSON.
- The same events go to the dashboard through Redis pub/sub, so the browser shows a live transcript.
- In production: JSON logs and OpenTelemetry traces (Pipecat supports OTel) to Grafana or Cloud Trace. **PII redaction** happens in production logs (phone numbers masked, clinical values hashed), but full detail stays available in dev.

---

## 10. Web dashboard (Phase 1)

| Page | Features |
|---|---|
| Patients | List, search, add or edit patient (name, phone, DOB, language, conditions, meds, allergies, consent) |
| Patient detail | Profile, memory facts (with an approve/reject queue for `needs_review`), call history, summaries, transcripts |
| Knowledge base | Upload documents, view chunks, test a query and see the retrieved chunks with scores |
| Call | **"Talk in browser"** (WebRTC, uses the selected patient as context) · **"Call phone"** (Exotel outbound, Phase 2) · live transcript and latency panel |

Backend endpoints:
```
POST   /api/patients            GET /api/patients/{id}   PUT ...   DELETE ...
POST   /api/kb/documents        POST /api/kb/search (debug)
POST   /api/calls/web/offer     → WebRTC SDP answer; starts the pipeline with patient_id
POST   /api/calls/phone         → creates call row, calls Exotel API, stores CallSid
WS     /ws/exotel               ← Exotel Voicebot media stream
POST   /webhooks/exotel/status  ← call status callbacks
WS     /ws/events/{call_id}     → dashboard live feed
```

---

## 11. Telephony with Exotel (Phase 2)

### Outbound (dashboard "Call phone")
```
Dashboard ─POST /api/calls/phone {patient_id}─► Backend
Backend: insert calls row (status=dialing) ─► Exotel Calls/connect API
         (From=patient phone, CallerId=ExoPhone, Url=<App Bazaar flow with Voicebot applet>)
         ◄─ CallSid  → saved on calls row
Patient answers → Exotel flow → Voicebot applet opens wss://<host>/ws/exotel
Backend: reads "start" event → call_sid → looks up calls row → patient_id
         → preload memory → run_call(FastAPIWebsocketTransport + ExotelFrameSerializer)
```

### Inbound
Exotel number → flow → Voicebot applet → `/ws/exotel`. The backend looks up the patient by the caller's number (`from`). Unknown callers go through a short registration or verification flow.

### Exotel notes
- Media: 8 kHz, 16-bit mono PCM, base64 in JSON frames. Pipecat's `ExotelFrameSerializer` handles this and resamples.
- A WSS endpoint with a valid TLS certificate is required. In dev, use `ngrok` or `cloudflared` to reach your laptop.
- **Bidirectional streaming** must be enabled on the Exotel account (ask Exotel support). Without it you get only one-way audio.
- Human handoff: end the voicebot applet with a transfer to a Connect or call-agent applet in the flow. The bot's `escalate_to_human` tool sets a flag and closes the stream with a transfer reason.
- Exotel status webhooks update the `calls` table (answered, completed, no-answer, busy).

---

## 12. Tools exposed to the LLM

| Tool | Purpose | Notes |
|---|---|---|
| `search_knowledge_base(query, department?)` | RAG | Returns `found=false` below the threshold |
| `get_upcoming_appointments()` | Read appointments | Scoped to the verified patient |
| `find_available_slots(doctor?, department?, date_range)` | Availability | Deterministic SQL |
| `book_appointment(slot_id)` / `cancel_appointment(id)` / `reschedule_appointment(id, slot_id)` | Actions | Only after a spoken confirmation |
| `recall_patient_history(query)` | Long-term memory search | Vector search over this patient's summaries only |
| `verify_identity(dob)` | Identity check | Unlocks the personal-info tools |
| `escalate_to_human(reason, urgency)` | Handoff, emergency | Alerts staff and transfers the call |
| `end_call(reason)` | Graceful hang-up | |

All tools are typed, validated with Pydantic, time out after 1.5 s, and are logged.

---

## 13. Project structure

```
voice/
├── project.md
├── docker-compose.yml          # postgres(pgvector), redis
├── .env.example                # GOOGLE_*, EXOTEL_*, DATABASE_URL, REDIS_URL
├── backend/
│   ├── pyproject.toml          # pipecat-ai[google,silero,webrtc,local-smart-turn], fastapi, sqlalchemy, asyncpg, pgvector, redis, loguru
│   ├── app/
│   │   ├── main.py             # FastAPI app, routers, startup (warm clients)
│   │   ├── config.py           # pydantic-settings
│   │   ├── api/                # patients.py, kb.py, calls.py, webhooks.py, events.py
│   │   ├── telephony/          # exotel_client.py, exotel_ws.py
│   │   ├── agent/
│   │   │   ├── pipeline.py     # build_pipeline(transport, call_ctx)  ← shared
│   │   │   ├── runner.py       # run_web_call(), run_phone_call()
│   │   │   ├── prompts.py      # system prompt builder (persona, rules, preloaded memory)
│   │   │   ├── tools.py        # tool schemas + handlers
│   │   │   ├── guards.py       # OutputGuard, EmergencyDetector
│   │   │   ├── text_norm.py    # Indian date/number normalization for TTS
│   │   │   └── observers.py    # TerminalLogObserver, LatencyObserver, DashboardPublisher
│   │   ├── memory/             # short_term.py (window+summary), long_term.py, post_call.py
│   │   ├── rag/                # ingest.py, chunking.py, embed.py, retrieve.py
│   │   ├── db/                 # models.py, session.py, migrations/ (alembic)
│   │   └── logging.py          # loguru setup, call_id contextvar, PII redaction
│   ├── scripts/seed.py         # demo patients, doctors, KB docs
│   └── tests/                  # tools, RAG eval, guard tests, golden conversations
└── frontend/                   # React + Vite + Tailwind
    └── src/pages/              # Patients, PatientDetail, KnowledgeBase, CallConsole
```

---

## 14. Compliance and security (India)

- **DPDP Act 2023:** explicit consent (recorded in `patients.consent_*`), purpose limitation, the right to erasure (delete endpoint that cascades to embeddings), and breach-notification readiness.
- **Data residency:** use **Gemini on Vertex AI in `asia-south1`** (not the consumer AI Studio key) for production PHI. Postgres and Redis also run in Mumbai.
- **Call recording consent:** an opening line on phone calls, such as "Yeh call quality aur aapki care ke liye record ki ja sakti hai".
- Encryption at rest (Cloud SQL or KMS) and TLS everywhere. The dashboard requires auth (staff roles). Every read of patient data is audit-logged.
- Align with ABDM/ABHA identifiers later if you integrate with hospital systems.

---

## 15. Delivery plan

| Phase | Scope | Exit criteria |
|---|---|---|
| **1a. Skeleton** | docker-compose, DB schema, patient CRUD API and UI, loguru and terminal observer | Add a patient from the browser |
| **1b. Web voice** | Cascaded Pipecat pipeline over WebRTC, preloaded memory, Hindi/English voices, latency logging | Talk to the bot in the browser with full terminal logs and p50 ≤ 1.2 s |
| **1c. Brain** | Tools (appointments, identity, escalation), RAG ingestion and retrieval, guards, post-call memory | Golden-set eval passes; the bot refuses out-of-scope questions |
| **2. Telephony** | Exotel WS endpoint, outbound "Call phone", inbound routing, status webhooks, handoff | Real phone call end to end with the same behaviour as the web version |
| **3. Hardening** | Gemini Live A/B test, more Indian languages, OTel tracing, PII redaction, load test (concurrent calls per worker), staff review UI | Production readiness review |

### Scaling note
Each call is an asyncio pipeline. One 2-vCPU worker can handle about 20–40 concurrent cascaded calls, because Silero VAD and SmartTurn are the CPU-heavy parts. Scale horizontally behind a load balancer with sticky WebSocket routing. Redis holds the cross-worker state.

---

## 16. Open decisions

0. **Latency, from v1 measurements.** Options, in order of impact:
   - (a) Switch TTS to Google Cloud Chirp3-HD streaming. Saves about 500 ms. Needs a GCP service account.
   - (b) Run a `MODE=live` A/B test with Gemini Live native audio.
   - (c) Host the server in Mumbai (`asia-south1`) close to Exotel.
   - (d) Move to Vertex AI regional endpoints. This also reduces the ~430 ms embedding round trip on knowledge-base lookups.
0. **Date of birth over the phone.** Hindi number words ("unnees sau adsath") are sometimes misheard; in testing, 1968 came through as 1967. Accept the date of birth as keypad (DTMF) input on phone calls; Exotel sends `dtmf` events.

1. **Gemini model:** a Flash-class model for the live call (latency), and a larger model for post-call summaries and the audit. Pin exact model IDs in config after a quick latency benchmark in `asia-south1`.
2. **AI Studio key vs. Vertex AI:** an AI Studio key is fine for Phase 1 with dummy data. Use Vertex AI before any real patient data.
3. **Exotel account:** confirm that Voicebot or bidirectional streaming is enabled, and get an ExoPhone number for outbound calls.
4. **Clinical scope sign-off:** a doctor should approve the refusal list, the emergency keywords and all knowledge-base content.
