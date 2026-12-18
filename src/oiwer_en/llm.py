"""Text-in, text-out LLM clients for the verified lattice (verified.py): OpenRouter (default) and the Gemini API.

Both give `name` (it identifies the model and the thinking level, and is stored with the lattice) and
`complete(prompt, temperature) -> (text, usage)`. No key is stored: OpenRouter reads OPENROUTER_API_KEY, Gemini reads
GEMINI_API_KEY (or GOOGLE_API_KEY), unless api_key= is given.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

OPENROUTER_MODEL = "google/gemini-3.8-flash"
GEMINI_MODEL = "gemini-3.8-flash"
THINKING = "low"


class OpenRouterLLM:
    """OpenRouter chat completions (no extra dependency). Default: Gemini 3.8 Flash, thinking low."""

    url = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        model: str = OPENROUTER_MODEL,
        thinking: str = THINKING,
        api_key: str | None = None,
        timeout_s: int = 180,
        max_tokens: int = 6000,
        retries: int = 4,
    ):
        self.model = model
        self.thinking = thinking
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self.retries = retries
        self.name = f"openrouter:{model}/{thinking}"
        self._key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self._key:
            raise RuntimeError("no OpenRouter key: pass api_key=... or set OPENROUTER_API_KEY")

    def complete(self, prompt: str, temperature: float = 0.0) -> tuple[str, dict]:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": self.max_tokens,
            "reasoning": {"effort": self.thinking},
            "usage": {"include": True},
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode(),
            headers={"Authorization": "Bearer " + self._key, "Content-Type": "application/json"},
        )
        err = None
        for k in range(self.retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    d = json.load(r)
                u = d.get("usage") or {}
                return d["choices"][0]["message"]["content"] or "", {
                    "input": u.get("prompt_tokens", 0),
                    "output": u.get("completion_tokens", 0),
                    "cost": u.get("cost", 0.0),
                }
            except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError) as e:
                err = e
                time.sleep(min(2**k, 20))
        raise RuntimeError(f"OpenRouter request failed: {err!r}"[:300])


class GeminiLLM:
    """The Gemini API through google-genai (pip install "oiwer-en[judge]")."""

    def __init__(
        self,
        model: str = GEMINI_MODEL,
        thinking: str = THINKING,
        api_key: str | None = None,
        timeout_s: int = 180,
        retries: int = 4,
        client=None,
    ):
        from .judge import api_key_from_env

        self.model = model
        self.thinking = thinking
        self.retries = retries
        self.name = f"gemini:{model}/{thinking}"
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:
            raise ImportError('the Gemini client needs google-genai: pip install "oiwer-en[judge]"') from e
        self._types = types
        self._client = client or genai.Client(
            api_key=api_key or api_key_from_env(), http_options=types.HttpOptions(timeout=timeout_s * 1000)
        )

    def complete(self, prompt: str, temperature: float = 0.0) -> tuple[str, dict]:
        t = self._types
        cfg = t.GenerateContentConfig(
            thinking_config=t.ThinkingConfig(thinking_level=self.thinking),
            response_mime_type="application/json",
            temperature=temperature,
        )
        err = None
        for k in range(self.retries):
            try:
                r = self._client.models.generate_content(model=self.model, contents=prompt, config=cfg)
                m = r.usage_metadata
                out = (getattr(m, "candidates_token_count", 0) or 0) + (getattr(m, "thoughts_token_count", 0) or 0)
                return r.text or "", {"input": getattr(m, "prompt_token_count", 0) or 0, "output": out}
            except Exception as e:
                err = e
                time.sleep(min(2**k, 20))
        raise RuntimeError(f"Gemini request failed: {err!r}"[:300])
