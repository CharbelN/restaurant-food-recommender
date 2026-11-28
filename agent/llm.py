"""LLM client: Groq first, Gemini as backup, both through their OpenAI-compatible endpoints.

API keys are read from .env (GROQ_API_KEY, GEMINI_API_KEY). Without a key, ask() returns None
and the recommender uses its machine-learning choice only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Provider:
    name: str
    model: str
    base_url: str
    key_env: str

    @property
    def key(self) -> str | None:
        return (os.getenv(self.key_env) or "").strip() or None


PROVIDERS = [
    Provider("Groq", "openai/gpt-oss-120b", "https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    Provider("Gemini", "gemini-flash-lite-latest", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
]


def llm_available() -> bool:
    return any(p.key for p in PROVIDERS)


@lru_cache(maxsize=256)
def ask(prompt: str, system: str) -> tuple[str, str] | None:
    """Send one prompt to the first provider that answers. Returns (text, provider name) or None.

    Cached, so a page refresh with the same order does not call the API again.
    """
    from openai import OpenAI

    for provider in PROVIDERS:
        if not provider.key:
            continue
        try:
            client = OpenAI(api_key=provider.key, base_url=provider.base_url, timeout=30.0, max_retries=0)
            response = client.chat.completions.create(
                model=provider.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                max_tokens=2000,
                reasoning_effort="low",
            )
        except Exception:  # network, authentication or rate limit: try the next provider
            continue
        text = (response.choices[0].message.content or "").strip()
        if text:
            return text, provider.name
    return None
