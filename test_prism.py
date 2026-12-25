import json
import os

import requests
from dotenv import load_dotenv

API_URL = "https://api.sarvam.ai/text-analytics/topic"


def main() -> None:
    """Run topic analytics via Sarvam Prism and print the response JSON."""
    load_dotenv()
    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise ValueError("SARVAM_API_KEY is not set in .env")

    headers = {
        "API-Subscription-Key": api_key,
    }
    payload = {
        "input": "The audio emotion tag test passed. The transcription matched the input text.",
        "input_language": "en-IN",
    }

    response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
    if not response.ok:
        print(f"HTTP status code: {response.status_code}")
        print(f"Error response: {response.text}")
        response.raise_for_status()

    print(json.dumps(response.json(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
