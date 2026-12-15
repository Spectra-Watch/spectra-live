"""Gemini API key from the environment (GEMINI_API_KEY, or GOOGLE_API_KEY).

The key is never logged, written to traces, or sent to the UI.
"""

import os


def api_key(provider: str = "gemini") -> str | None:
    if provider != "gemini":
        raise ValueError(f"unsupported provider {provider}")
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
