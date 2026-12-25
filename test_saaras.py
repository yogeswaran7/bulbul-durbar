import os

import requests
from dotenv import load_dotenv

API_URL = "https://api.sarvam.ai/speech-to-text"
INPUT_FILE = os.path.join("outputs", "test_01.wav")


def main() -> None:
    """Transcribe Tamil speech audio via Sarvam Saaras STT."""
    load_dotenv()
    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise ValueError("SARVAM_API_KEY is not set in .env")

    headers = {
        "API-Subscription-Key": api_key,
    }
    data = {
        "language_code": "ta-IN",
    }

    with open(INPUT_FILE, "rb") as audio_file:
        files = {
            "file": (os.path.basename(INPUT_FILE), audio_file, "audio/wav"),
        }
        response = requests.post(
            API_URL,
            headers=headers,
            data=data,
            files=files,
            timeout=60,
        )

    if not response.ok:
        print(f"HTTP status code: {response.status_code}")
        print(f"Error response: {response.text}")
        response.raise_for_status()

    result = response.json()
    transcript = result.get("transcript")
    if transcript is None:
        raise ValueError("Response JSON did not contain 'transcript'")

    print(transcript)


if __name__ == "__main__":
    main()
