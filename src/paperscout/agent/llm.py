"""Pluggable text-generation backends.

``get_backend()`` picks, in order:
1. ``ClaudeBackend``  if ``ANTHROPIC_API_KEY`` is set (key is read from the
   environment by the SDK; it is never stored or logged here),
2. ``OllamaBackend``  if an Ollama server answers on localhost:11434,
3. ``None``           meaning "no generative model": the agent then uses its
   extractive, non-LLM code path (see ``agent.loop``).

Every backend exposes one method, ``complete(system, prompt) -> str``.
"""

from __future__ import annotations

import os
from typing import Protocol

import httpx


class LLM(Protocol):
    name: str

    def complete(self, system: str, prompt: str, max_tokens: int = 600) -> str: ...


class ClaudeBackend:
    def __init__(self, model: str | None = None) -> None:
        import anthropic

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        self.model = model or os.environ.get("PAPERSCOUT_CLAUDE_MODEL", "claude-sonnet-5-5")
        self.name = f"claude:{self.model}"

    def complete(self, system: str, prompt: str, max_tokens: int = 600) -> str:
        msg = self.client.messages.create(model=self.model, max_tokens=max_tokens, system=system,
                                          messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if b.type == "text")


class OllamaBackend:
    URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.environ.get("PAPERSCOUT_OLLAMA_MODEL", "qwen2.5:1.5b")
        self.name = f"ollama:{self.model}"

    @classmethod
    def available(cls) -> bool:
        try:
            return httpx.get(f"{cls.URL}/api/tags", timeout=1.0).status_code == 200
        except httpx.HTTPError:
            return False

    def complete(self, system: str, prompt: str, max_tokens: int = 600) -> str:
        r = httpx.post(f"{self.URL}/api/generate", timeout=300, json={
            "model": self.model, "system": system, "prompt": prompt, "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0}})
        r.raise_for_status()
        return r.json()["response"]


def get_backend(prefer: str | None = None) -> LLM | None:
    """Choose a backend; ``prefer`` in {"claude", "ollama", "none"} forces one."""
    prefer = prefer or os.environ.get("PAPERSCOUT_LLM")
    if prefer == "none":
        return None
    if prefer == "claude" or (prefer is None and os.environ.get("ANTHROPIC_API_KEY")):
        return ClaudeBackend()
    if prefer == "ollama" or (prefer is None and OllamaBackend.available()):
        return OllamaBackend()
    return None
