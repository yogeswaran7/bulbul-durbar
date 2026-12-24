import base64
import os

import requests
from dotenv import load_dotenv

API_URL = "https://api.sarvam.ai/text-to-speech"
OUTPUT_DIR = "outputs"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "test_01.wav")


def main() -> None:
    """Synthesize Tamil speech via Sarvam Bulbul TTS and save the WAV output."""
    load_dotenv()
    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise ValueError("SARVAM_API_KEY is not set in .env")

    headers = {
        "API-Subscription-Key": api_key,
    }
    payload = {
        "inputs": [
            "<happy>நான்கு நாட்கள் விடாமல் மருந்து எடுத்தீர்கள்! [LAUGH] பாராட்டுகள்.</happy>"
        ],
        "target_language_code": "ta-IN",
        "speaker": "gokul_ta_narration",
        "model": "bulbul:v4-flash",
        "enable_preprocessing": True,
    }

    response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
    if not response.ok:
        print(f"HTTP status code: {response.status_code}")
        print(f"Error response: {response.text}")
        response.raise_for_status()

    data = response.json()
    audios = data.get("audios")
    if not audios:
        raise ValueError("Response JSON did not contain audio data in 'audios'")

    audio_bytes = base64.b64decode(audios[0])

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_FILE, "wb") as audio_file:
        audio_file.write(audio_bytes)

    print(f"Filename: {OUTPUT_FILE}")
    print(f"HTTP status code: {response.status_code}")


if __name__ == "__main__":
    main()
