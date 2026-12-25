import base64
import os
import re

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")
AUDIO_DIR = os.path.join(STATIC_DIR, "audio")
OUTPUT_WAV = os.path.join(AUDIO_DIR, "output.wav")

CHAT_URL = "https://api.sarvam.ai/v1/chat/completions"
TTS_URL = "https://api.sarvam.ai/text-to-speech"

VALID_EMOTIONS = ("happy", "sad", "angry", "fear", "confused", "whisper")
EMOTION_PATTERN = re.compile(
    r"\b(" + "|".join(VALID_EMOTIONS) + r")\b",
    re.IGNORECASE,
)

load_dotenv(os.path.join(BASE_DIR, ".env"))
os.makedirs(AUDIO_DIR, exist_ok=True)

app = FastAPI(title="Sollam")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)


class SpeakRequest(BaseModel):
    text: str
    language_code: str = "ta-IN"
    speaker: str = "gokul_ta_narration"


def get_api_key() -> str:
    """Return the Sarvam API key from environment variables."""
    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="SARVAM_API_KEY is not set in .env",
        )
    return api_key


def detect_emotion(api_key: str, text: str) -> str:
    """Infer one emotion word from text using Sarvam 105B."""
    prompt = (
        "One word only from: happy sad angry fear confused whisper. "
        f"What emotion is this: {text}"
    )
    response = requests.post(
        CHAT_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "sarvam-105b",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 5,
        },
        timeout=30,
    )
    if not response.ok:
        raise HTTPException(
            status_code=502,
            detail=f"Emotion detection failed ({response.status_code}): {response.text}",
        )

    choices = response.json().get("choices") or []
    raw_content = ""
    if choices:
        raw_content = (choices[0].get("message") or {}).get("content") or ""

    emotion = raw_content.strip().lower()
    if emotion in VALID_EMOTIONS:
        return emotion

    match = EMOTION_PATTERN.search(emotion)
    return match.group(1).lower() if match else "happy"


def synthesize_speech(
    api_key: str,
    tagged_text: str,
    language_code: str,
    speaker: str,
) -> bytes:
    """Synthesize expressive WAV audio via Sarvam Bulbul TTS."""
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
    return base64.b64decode(audios[0])


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    """Serve the Sollam web interface."""
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/speak")
def speak(payload: SpeakRequest) -> dict[str, str]:
    """Detect emotion, tag text, synthesize WAV audio, and return result metadata."""
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text must not be empty")

    api_key = get_api_key()
    emotion = detect_emotion(api_key, text)
    tagged_text = f"<{emotion}>{text}</{emotion}>"
    audio_bytes = synthesize_speech(
        api_key,
        tagged_text,
        payload.language_code,
        payload.speaker,
    )

    os.makedirs(AUDIO_DIR, exist_ok=True)
    with open(OUTPUT_WAV, "wb") as audio_file:
        audio_file.write(audio_bytes)

    return {
        "audio_url": "/static/audio/output.wav",
        "emotion": emotion,
        "tagged_text": tagged_text,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000)),
    )
