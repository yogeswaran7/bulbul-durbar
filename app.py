import base64
import json
import os
import threading
from datetime import datetime
from typing import Any, Optional

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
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
BULBUL_EMOTION_MAP = {
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "fear": "fear",
    "confused": "confused",
    "whisper": "whisper",
    "anxious": "fear",
    "frustrated": "angry",
    "tired": "sad",
    "neutral": "",
    "love": "happy",
    "joy": "happy",
    "calm": "",
    "urgent": "fear",
    "playful": "happy",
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


class CallRequest(BaseModel):
    text: Optional[str] = None
    message: Optional[str] = None
    emotion: str = "happy"
    language_code: Optional[str] = None
    language: Optional[str] = None
    phone_number: str
    patient_name: Optional[str] = None
    recipient_name: Optional[str] = None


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


def get_samvaad_api_key() -> str:
    """Return the Samvaad API key from environment variables."""
    api_key = os.getenv("SAMVAAD_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="SAMVAAD_API_KEY is not set in .env",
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


def wrap_emotion_tag(text: str, emotion: str) -> str:
    """Wrap text with the corresponding Bulbul emotion tag when applicable."""
    tag = BULBUL_EMOTION_MAP.get(emotion, "")
    return f"<{tag}>{text}</{tag}>" if tag else text


def resolve_speaker(language_code: str, speaker: Optional[str]) -> str:
    """Return explicit speaker if provided, otherwise pick default for language."""
    if speaker and speaker.strip():
        return speaker.strip()
    return SPEAKER_BY_LANGUAGE.get(language_code, DEFAULT_SPEAKER)


def synthesize_and_save(
    api_key: str,
    tagged_text: str,
    language_code: str,
    speaker: str,
) -> str:
    """Call Bulbul TTS, save output.wav, and return the public static URL."""
    response = requests.post(
        TTS_URL,
        headers={"API-Subscription-Key": api_key},
        json={
            "inputs": [tagged_text],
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
def speak(payload: SpeakRequest) -> dict[str, str]:
    """Wrap text with the chosen emotion tag and synthesize speech via Bulbul."""
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text must not be empty")

    api_key = get_api_key()
    emotion = normalize_emotion(payload.emotion)
    speaker = resolve_speaker(payload.language_code, payload.speaker)
    tagged_text = wrap_emotion_tag(text, emotion)
    audio_url = synthesize_and_save(api_key, tagged_text, payload.language_code, speaker)

    return {
        "audio_url": audio_url,
        "emotion": emotion,
        "tagged_text": tagged_text,
    }


@app.post("/translate-speak")
def translate_speak(payload: TranslateSpeakRequest) -> dict[str, str]:
    """Translate text to target language, wrap with emotion, and synthesize speech."""
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text must not be empty")

    api_key = get_api_key()
    emotion = normalize_emotion(payload.emotion)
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

    tagged_text = wrap_emotion_tag(translated_text, emotion)
    audio_url = synthesize_and_save(api_key, tagged_text, payload.language_code, speaker)

    return {
        "audio_url": audio_url,
        "emotion": emotion,
        "translated_text": translated_text,
        "tagged_text": tagged_text,
    }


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
def call_for_me(payload: CallRequest) -> Any:
    """Place an expressive Samvaad outbound voice call."""
    raw_text = payload.text if payload.text is not None else (payload.message or "")
    text = raw_text.strip()
    phone_number = payload.phone_number.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text must not be empty")
    if not phone_number:
        raise HTTPException(status_code=400, detail="Phone number must not be empty")

    samvaad_api_key = get_samvaad_api_key()
    emotion = normalize_emotion(payload.emotion)
    language = (payload.language_code or payload.language or "ta-IN").strip()
    patient_name = (payload.patient_name or "").strip() or "someone"

    response = requests.post(
        "https://apps.sarvam.ai/api/outbounds/v1/orgs/019e90bc-4c7b-7035-abea-5744b69f795b/workspaces/019e90bc-4cbc-7f3b-94bf-2045d790326d/outbounds",
        headers={
            "Content-Type": "application/json",
            "X-API-Key": samvaad_api_key,
        },
        json={
            "app_config": {
                "app_id": "Sollam-Voic-f5e64bd3-4da1",
                "app_version": 1,
                "app_type": "agent",
                "connection_config": {
                    "connection_id": "7256a630-c5-355f5356-0a8d",
                    "agent_phone_number": "+918064277317",
                },
                "agent_variables": {
                    "patient_name": patient_name,
                    "message": text,
                    "emotion": emotion,
                    "language": language,
                },
                "app_overrides": {
                    "initial_bot_message": f"I am calling on behalf of {patient_name} who cannot speak. Their message is: {text}",
                },
            },
            "user_config": {
                "user_phone_number": phone_number,
            },
        },
        timeout=30,
    )
    if not response.ok:
        raise HTTPException(
            status_code=502,
            detail=f"Voice agent call failed ({response.status_code}): {response.text}",
        )

    return response.json()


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
