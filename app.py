import base64
import json
import os
import threading
from datetime import datetime
from typing import Any, Optional

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")
AUDIO_DIR = os.path.join(STATIC_DIR, "audio")
OUTPUT_WAV = os.path.join(AUDIO_DIR, "output.wav")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
CAREGIVER_LOG_FILE = os.path.join(LOGS_DIR, "caregiver_log.json")

TRANSLATE_URL = "https://api.sarvam.ai/translate"
TTS_URL = "https://api.sarvam.ai/text-to-speech"
STT_URL = "https://api.sarvam.ai/speech-to-text"

VALID_EMOTIONS = (
    "happy",
    "sad",
    "angry",
    "fear",
    "confused",
    "whisper",
    "anxious",
    "frustrated",
    "tired",
    "neutral",
    "love",
    "joy",
    "calm",
    "urgent",
    "playful",
)
EMOTION_TAG_MAP = {
    "happy": "happy",
    "joyful": "happy",
    "warm": "happy",
    "playful": "happy",
    "love": "happy",
    "joy": "happy",
    "sad": "sad",
    "vulnerable": "sad",
    "tired": "sad",
    "fear": "fear",
    "urgent": "fear",
    "anxious": "fear",
    "angry": "angry",
    "frustrated": "angry",
    "confused": "confused",
    "whisper": "whisper",
    "calm": "",
    "peaceful": "",
    "neutral": "",
}
SPEAKER_BY_LANGUAGE = {
    "ta-IN": "gokul_ta_narration",
    "hi-IN": "anushka_hi_narrator",
    "te-IN": "kavitha_te_narration",
    "kn-IN": "suchitra_kn_narration",
}
DEFAULT_SPEAKER = "anushka_hi_narrator"

_log_lock = threading.Lock()

load_dotenv(os.path.join(BASE_DIR, ".env"))
os.makedirs(AUDIO_DIR, exist_ok=True)

app = FastAPI(title="Sollam")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)


class SpeakRequest(BaseModel):
    text: str
    language_code: str = "ta-IN"
    speaker: Optional[str] = None
    emotion: str = "happy"


class TranslateSpeakRequest(BaseModel):
    text: str
    language_code: str = "ta-IN"
    emotion: str = "happy"
    speaker: Optional[str] = None
    source_language_code: str = "auto"


class CaregiverLogRequest(BaseModel):
    emotion: str = "neutral"
    text: Optional[str] = None
    note: Optional[str] = None
    category: Optional[str] = None
    timestamp: Optional[str] = None


def get_api_key() -> str:
    """Return the Sarvam API key from environment variables."""
    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="SARVAM_API_KEY is not set in .env",
        )
    return api_key


def normalize_emotion(emotion: str) -> str:
    """Validate and normalize an emotion name."""
    cleaned = (emotion or "").strip().lower()
    if cleaned not in VALID_EMOTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported emotion '{emotion}'. Choose from: {', '.join(VALID_EMOTIONS)}",
        )
    return cleaned


def resolve_emotion_tag(emotion: str) -> str:
    """Map an emotion label to a Bulbul emotion name, or empty string for no tag."""
    return EMOTION_TAG_MAP.get((emotion or "").strip().lower(), "")


def format_bulbul_input(text: str, emotion_tag: str) -> str:
    """Prefix text with <emotion_tag> when set, otherwise return plain text."""
    return f"<{emotion_tag}>{text}" if emotion_tag else text


def resolve_speaker(language_code: str, speaker: Optional[str]) -> str:
    """Return explicit speaker if provided, otherwise pick default for language."""
    if speaker and speaker.strip():
        return speaker.strip()
    return SPEAKER_BY_LANGUAGE.get(language_code, DEFAULT_SPEAKER)


def synthesize_and_save(
    api_key: str,
    text: str,
    emotion_tag: str,
    language_code: str,
    speaker: str,
) -> str:
    """Call Bulbul TTS, save output.wav, and return the public static URL."""
    formatted_text = format_bulbul_input(text, emotion_tag)

    response = requests.post(
        TTS_URL,
        headers={"API-Subscription-Key": api_key},
        json={
            "inputs": [formatted_text],
            "target_language_code": language_code,
            "speaker": speaker,
            "model": "bulbul:v4-flash",
            "enable_preprocessing": True,
        },
        timeout=60,
    )
    if not response.ok:
        raise HTTPException(
            status_code=502,
            detail=f"TTS synthesis failed ({response.status_code}): {response.text}",
        )

    audios = response.json().get("audios")
    if not audios:
        raise HTTPException(
            status_code=502,
            detail="TTS response did not contain audio data in 'audios'",
        )

    audio_bytes = base64.b64decode(audios[0])
    os.makedirs(AUDIO_DIR, exist_ok=True)
    with open(OUTPUT_WAV, "wb") as audio_file:
        audio_file.write(audio_bytes)

    return "/static/audio/output.wav"


def read_caregiver_entries() -> list[dict[str, str]]:
    """Read stored caregiver log entries safely from disk."""
    if not os.path.exists(CAREGIVER_LOG_FILE):
        return []
    try:
        with open(CAREGIVER_LOG_FILE, "r", encoding="utf-8") as log_file:
            data = json.load(log_file)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    """Serve the Sollam web interface."""
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/speak")
def speak(payload: SpeakRequest) -> dict[str, Any]:
    """Synthesize speech via Bulbul using structured emotion_tag."""
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text must not be empty")

    api_key = get_api_key()
    emotion = (payload.emotion or "").strip().lower()
    emotion_tag = resolve_emotion_tag(emotion)
    speaker = resolve_speaker(payload.language_code, payload.speaker)
    audio_url = synthesize_and_save(
        api_key,
        text,
        emotion_tag,
        payload.language_code,
        speaker,
    )

    result: dict[str, Any] = {
        "audio_url": audio_url,
        "emotion": emotion_tag or emotion or "calm",
        "text": text,
    }
    if emotion_tag:
        result["emotion_tag"] = emotion_tag
    return result


@app.post("/translate-speak")
def translate_speak(payload: TranslateSpeakRequest) -> dict[str, Any]:
    """Translate text to target language and synthesize speech via Bulbul."""
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text must not be empty")

    api_key = get_api_key()
    emotion = (payload.emotion or "").strip().lower()
    emotion_tag = resolve_emotion_tag(emotion)
    speaker = resolve_speaker(payload.language_code, payload.speaker)

    translate_resp = requests.post(
        TRANSLATE_URL,
        headers={"API-Subscription-Key": api_key},
        json={
            "input": text,
            "source_language_code": payload.source_language_code,
            "target_language_code": payload.language_code,
            "speaker_gender": "Male",
            "mode": "formal",
        },
        timeout=30,
    )
    if not translate_resp.ok:
        raise HTTPException(
            status_code=502,
            detail=f"Translation failed ({translate_resp.status_code}): {translate_resp.text}",
        )

    translated_text = (translate_resp.json().get("translated_text") or "").strip()
    if not translated_text:
        raise HTTPException(
            status_code=502,
            detail="Translation response did not contain 'translated_text'",
        )

    audio_url = synthesize_and_save(
        api_key,
        translated_text,
        emotion_tag,
        payload.language_code,
        speaker,
    )

    result: dict[str, Any] = {
        "audio_url": audio_url,
        "emotion": emotion_tag or emotion or "calm",
        "translated_text": translated_text,
    }
    if emotion_tag:
        result["emotion_tag"] = emotion_tag
    return result


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language_code: str = Form("ta-IN"),
) -> dict[str, str]:
    """Forward uploaded audio bytes to Sarvam Saaras speech-to-text."""
    api_key = get_api_key()
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty")

    filename = file.filename or "recording.wav"
    content_type = file.content_type or "audio/wav"

    stt_resp = requests.post(
        STT_URL,
        headers={"API-Subscription-Key": api_key},
        data={"language_code": language_code},
        files={"file": (filename, audio_bytes, content_type)},
        timeout=60,
    )
    if not stt_resp.ok:
        raise HTTPException(
            status_code=502,
            detail=f"Transcription failed ({stt_resp.status_code}): {stt_resp.text}",
        )

    transcript = stt_resp.json().get("transcript")
    if transcript is None:
        raise HTTPException(
            status_code=502,
            detail="Transcription response did not contain 'transcript'",
        )

    return {"transcript": transcript}


@app.post("/call")
async def call_for_me(request: Request):
    data = await request.json()
    text = data.get("text", "")
    emotion = data.get("emotion", "calm")
    language = data.get("language", "Tamil")
    phone_number = data.get("phone_number", "")
    patient_name = data.get("patient_name", "The patient")

    if not phone_number or not text:
        return JSONResponse({"error": "phone_number and text are required"}, status_code=400)

    samvaad_key = os.environ.get("SAMVAAD_API_KEY", "")
    if not samvaad_key:
        return JSONResponse({"error": "SAMVAAD_API_KEY not set"}, status_code=500)

    payload = {
        "app_config": {
            "app_id": "Sollam-Voic-f5e64bd3-4da1",
            "app_version": 3,
            "app_type": "agent",
            "connection_config": {
                "connection_id": "7256a630-c5-355f5356-0a8d",
                "agent_phone_number": "+918064277317"
            },
            "agent_variables": {
                "patient_name": patient_name,
                "message": text,
                "emotion": emotion,
                "language": language
            },
            "app_overrides": {
                "initial_bot_message": f"I am calling on behalf of {patient_name} who cannot speak. Their message is: {text}"
            }
        },
        "user_config": {
            "user_phone_number": phone_number
        }
    }

    response = requests.post(
        "https://apps.sarvam.ai/api/outbounds/v1/orgs/019e90bc-4c7b-7035-abea-5744b69f795b/workspaces/019e90bc-4cbc-7f3b-94bf-2045d790326d/outbounds",
        headers={
            "Content-Type": "application/json",
            "X-API-Key": samvaad_key
        },
        json=payload,
        timeout=15
    )

    try:
        return response.json()
    except Exception:
        return JSONResponse({"error": response.text, "status": response.status_code}, status_code=500)


@app.post("/caregiver-log")
def add_caregiver_log(payload: CaregiverLogRequest) -> dict[str, str]:
    """Append an expression entry to logs/caregiver_log.json."""
    raw_text = payload.text if payload.text is not None else (payload.note or "")
    text = raw_text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Note or text must not be empty")

    emotion = normalize_emotion(payload.emotion)
    timestamp = (payload.timestamp or "").strip() or datetime.now().strftime("%Y-%m-%d %H:%M")

    entry: dict[str, str] = {
        "emotion": emotion,
        "text": text,
        "timestamp": timestamp,
    }
    if payload.category and payload.category.strip():
        entry["category"] = payload.category.strip()

    with _log_lock:
        os.makedirs(LOGS_DIR, exist_ok=True)
        entries = read_caregiver_entries()
        entries.append(entry)
        with open(CAREGIVER_LOG_FILE, "w", encoding="utf-8") as log_file:
            json.dump(entries, log_file, indent=2, ensure_ascii=False)

    return {"status": "logged"}


@app.get("/caregiver-log")
def get_caregiver_log() -> list[dict[str, str]]:
    """Return the last 20 caregiver log entries."""
    with _log_lock:
        entries = read_caregiver_entries()
    return entries[-20:]


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000)),
    )
