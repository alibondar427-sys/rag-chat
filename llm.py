"""Thin wrapper around the LLM provider, so the rest of the project never
depends on one specific SDK. To switch provider later, only this file changes."""
import os
import time

from dotenv import load_dotenv

load_dotenv()

RETRY_CODES = (429, 500, 503)
_client = {}


def model_name():
    return os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def get_client():
    if "c" not in _client:
        from google import genai

        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not found in .env")
        _client["c"] = genai.Client(api_key=key)
    return _client["c"]


def generate(prompt, system="", temperature=0.2, retries=2):
    """Send one prompt to the LLM and return the answer text."""
    from google.genai import types

    config = types.GenerateContentConfig(
        system_instruction=system or None,
        temperature=temperature,
    )
    for attempt in range(retries + 1):
        try:
            resp = get_client().models.generate_content(
                model=model_name(), contents=prompt, config=config
            )
            return (resp.text or "").strip()
        except Exception as e:
            code = getattr(e, "code", None)
            if code in RETRY_CODES and attempt < retries:
                time.sleep(2 ** (attempt + 1))  # wait 2s, then 4s
                continue
            raise