# Bulbul Durbar — Sollam (சொல்லம்)

An emotion-aware voice assistant for Indians who can type but cannot speak with emotion — ALS, stroke, autism, Parkinson's.

Type what you feel. Sollam infers the emotion and speaks it in your language with the right emotional voice.

## Sarvam Products Used
- Bulbul (beta TTS) — speaks with emotion tags
- Sarvam 105B — infers emotion from typed text
- Saaras STT — captures partial/dysarthric speech
- Mayura Translate — translates to user's language
- Dictate — cleans rough voice input
- Voice Agents — makes calls in the user's emotional voice

## Supported Languages
Tamil, Hindi, Telugu, Kannada, Malayalam, Marathi, Bengali, Gujarati, Punjabi, Odia

## Setup
1. Clone the repo
2. Add SARVAM_API_KEY to .env
3. pip install -r requirements.txt
4. python app.py