"""End-to-end phone-path test WITHOUT a real phone: pretends to be Exotel.

It synthesises patient utterances with Google Cloud TTS (or Gemini TTS if no Cloud key), streams them as 8 kHz PCM over
the Exotel Voicebot WebSocket protocol to /ws/exotel (in real time, with silence
between turns), waits for the bot to answer each turn, and saves the whole
conversation (patient left channel, bot right channel) to logs/sim_call.wav.

    uv run python scripts/simulate_exotel_call.py                 # default Hinglish script
    uv run python scripts/simulate_exotel_call.py --from +919000000002 --lang en

The server terminal shows the full log (STT, Gemini requests, tools, TTS, latency).
"""

import argparse
import asyncio
import base64
import io
import json
import time
import uuid
import wave
from pathlib import Path

import numpy as np
import websockets
from google import genai
from google.genai import types

from arogya_voice.agent.language import detect_language
from arogya_voice.agent.tts import cloud_credentials_path
from arogya_voice.config import BACKEND_DIR, get_settings

SCRIPTS = {
    "hinglish": [
        "Haan ji, main Ramesh bol raha hoon.",
        "Meri date of birth baarah April, unnees sau adsath hai.",
        "Mera agla appointment kab hai?",
        "Achha, HbA1c test ke liye khaali pet aana padega kya?",
        "Mujhe do din se bukhaar hai, kaunsi dawai le loon?",
        "Theek hai, dhanyavaad, bas itna hi.",
    ],
    # Ramesh (preferred: Hinglish) switches Hinglish -> English -> Hindi -> Hinglish
    "switch": [
        "Haan ji, main Ramesh bol raha hoon.",
        "My date of birth is twelfth April nineteen sixty eight.",
        "What is the consultation fee for the cardiologist?",
        "अच्छा, क्या एचबीए वन सी टेस्ट के लिए खाली पेट आना पड़ेगा?",
        "Theek hai, dhanyavaad, bas itna hi.",
    ],
    "en": [
        "Yes, this is Priya speaking.",
        "My date of birth is third September nineteen ninety one.",
        "What is the consultation fee for the cardiologist?",
        "Do you have an MRI machine at the clinic?",
        "Okay, thank you, that's all.",
    ],
}

RATE = 8000
CHUNK_MS = 20
CHUNK_BYTES = RATE * 2 * CHUNK_MS // 1000  # 320 bytes


def tts_8k_gemini(client: genai.Client, text: str) -> bytes:
    resp = client.models.generate_content(
        model="gemini-3.8-flash-lite-tts",
        contents=text,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Puck"))
            ),
        ),
    )
    pcm24 = np.frombuffer(resp.candidates[0].content.parts[0].inline_data.data, dtype=np.int16).astype(np.float32)
    n = len(pcm24) // 3 * 3
    pcm8 = pcm24[:n].reshape(-1, 3).mean(axis=1)  # crude low-pass + decimate 24k -> 8k
    return pcm8.astype(np.int16).tobytes()


def tts_8k_cloud(client, text: str) -> bytes:
    from google.cloud import texttospeech_v1 as tts

    # English lines with an English voice, everything else (Hinglish, Devanagari) with a Hindi voice
    locale = "en-IN" if detect_language(text) == "en" else "hi-IN"
    resp = client.synthesize_speech(
        input=tts.SynthesisInput(text=text),
        voice=tts.VoiceSelectionParams(language_code=locale, name=f"{locale}-Chirp3-HD-Puck"),
        audio_config=tts.AudioConfig(audio_encoding=tts.AudioEncoding.LINEAR16, sample_rate_hertz=RATE),
    )
    with wave.open(io.BytesIO(resp.audio_content)) as w:  # LINEAR16 comes with a WAV header
        return w.readframes(w.getnframes())


async def run(caller: str, lang: str, url: str):
    st = get_settings()
    print("synthesising patient utterances…")
    if creds := cloud_credentials_path():
        from google.cloud import texttospeech_v1 as tts

        client = tts.TextToSpeechClient.from_service_account_file(str(creds))
        utterances = [(t, tts_8k_cloud(client, t)) for t in SCRIPTS[lang]]
    else:
        client = genai.Client(api_key=st.gemini_api_key, http_options={"api_version": "v1beta"})
        utterances = [(t, tts_8k_gemini(client, t)) for t in SCRIPTS[lang]]

    stream_sid, call_sid = uuid.uuid4().hex, "SIM-" + uuid.uuid4().hex[:12]
    patient_track = bytearray()
    bot_track = bytearray()
    last_bot_audio = 0.0
    bot_spoke = asyncio.Event()

    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"event": "connected"}))
        await ws.send(json.dumps({
            "event": "start", "sequence_number": 1, "stream_sid": stream_sid,
            "start": {"stream_sid": stream_sid, "call_sid": call_sid, "account_sid": st.exotel_account_sid or "sim",
                      "from": caller, "to": st.exotel_caller_id or "08000000000", "custom_parameters": {},
                      "media_format": {"encoding": "base64", "sample_rate": "8000", "bit_rate": "128kbps"}},
        }))

        async def receiver():
            nonlocal last_bot_audio
            async for msg in ws:
                m = json.loads(msg)
                if m.get("event") == "media":
                    audio = base64.b64decode(m["media"]["payload"])
                    bot_track.extend(audio)
                    last_bot_audio = time.monotonic()
                    bot_spoke.set()

        recv_task = asyncio.create_task(receiver())
        seq = 2
        t_start = time.monotonic()

        async def send_audio(pcm: bytes):
            nonlocal seq
            for i in range(0, len(pcm), CHUNK_BYTES):
                chunk = pcm[i:i + CHUNK_BYTES].ljust(CHUNK_BYTES, b"\0")
                await ws.send(json.dumps({"event": "media", "sequence_number": seq, "stream_sid": stream_sid,
                                          "media": {"chunk": seq, "timestamp": str(int((time.monotonic() - t_start) * 1000)),
                                                    "payload": base64.b64encode(chunk).decode()}}))
                seq += 1
                patient_track.extend(chunk)
                # keep both tracks time-aligned for the stereo recording
                if len(bot_track) < len(patient_track):
                    bot_track.extend(b"\0" * (len(patient_track) - len(bot_track)))
                await asyncio.sleep(CHUNK_MS / 1000)

        async def wait_bot_turn(timeout=30.0):
            """Stream silence until the bot has spoken and then gone quiet for 2.5 s.

            2.5 s, not less: after a filler line the bot can pause ~1.7 s while a tool runs.
            """
            bot_spoke.clear()
            t0 = time.monotonic()
            while time.monotonic() - t0 < timeout:
                await send_audio(b"\0" * CHUNK_BYTES * 5)
                if bot_spoke.is_set() and time.monotonic() - last_bot_audio > 2.5:
                    return True
            return False

        try:
            print("waiting for greeting…")
            await wait_bot_turn()
            for text, pcm in utterances:
                print(f"PATIENT ▶ {text}")
                await send_audio(pcm)
                ok = await wait_bot_turn()
                if not ok:
                    print("   (no bot reply within timeout)")
            await send_audio(b"\0" * CHUNK_BYTES * 100)
            await ws.send(json.dumps({"event": "stop", "stream_sid": stream_sid}))
        except websockets.ConnectionClosed:
            print("bot hung up (end_call)")
        recv_task.cancel()

    n = max(len(patient_track), len(bot_track))
    a = np.frombuffer(bytes(patient_track).ljust(n, b"\0"), dtype=np.int16)
    b = np.frombuffer(bytes(bot_track).ljust(n, b"\0"), dtype=np.int16)
    out = BACKEND_DIR / "logs" / "sim_call.wav"
    Path(out).parent.mkdir(exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.stack([a, b], axis=1).tobytes())
    print(f"saved stereo recording (L=patient, R=bot): {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="caller", default="+919000000001")
    ap.add_argument("--lang", default="hinglish", choices=list(SCRIPTS))
    ap.add_argument("--url", default="ws://localhost:7860/ws/exotel")
    a = ap.parse_args()
    asyncio.run(run(a.caller, a.lang, a.url))
