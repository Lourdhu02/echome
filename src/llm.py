"""Local LLM access for ECHOME.

A minimal, dependency-free client for a local `Ollama <https://ollama.com>`_
server (``100% local, zero cloud`` is an architectural property of ECHOME, so
all generation goes through a localhost endpoint).

Every consumer of this module must handle :class:`LLMError`: the language
model is treated as an *optional accelerator*, never a hard requirement.
Callers implement deterministic fallbacks (keyword rules, extractive
summaries) so the system keeps working when Ollama is not running.

Example
-------
>>> llm = OllamaLLM(model="llama3.2:3b")
>>> if llm.is_available():
...     print(llm.generate("Say hello."))
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Protocol

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2:3b"


class LLMError(RuntimeError):
    """Raised when the local LLM backend cannot be reached or fails."""


class LLMClient(Protocol):
    """Structural interface every ECHOME LLM backend satisfies."""

    def generate(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        ...


class OllamaLLM:
    """Client for a local Ollama server's ``/api/generate`` endpoint.

    Args:
        model: Model tag understood by the local Ollama install
            (e.g. ``"llama3.2:3b"``).
        base_url: Root URL of the Ollama server.
        timeout: Per-request timeout in seconds.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: float = 60.0,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    # ------------------------------------------------------------------ #
    # Availability
    # ------------------------------------------------------------------ #

    def is_available(self) -> bool:
        """Returns True if the Ollama server answers a lightweight tags probe."""
        try:
            request = urllib.request.Request(
                f"{self.base_url}/api/tags", method="GET"
            )
            with urllib.request.urlopen(request, timeout=min(self.timeout, 5.0)):
                return True
        except (urllib.error.URLError, OSError):
            return False

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #

    def generate(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        """Generates a completion for ``prompt``.

        Raises:
            LLMError: If the server is unreachable, times out, or returns a
                non-200 response. Callers are expected to catch this and use
                their deterministic fallback path.
        """
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if system:
            payload["system"] = system

        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise LLMError(
                f"Ollama returned HTTP {exc.code} for model '{self.model}'."
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMError(
                f"Cannot reach Ollama at {self.base_url}: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise LLMError(f"Ollama returned malformed JSON: {exc}") from exc

        text = str(body.get("response", "")).strip()
        if not text:
            raise LLMError("Ollama returned an empty completion.")
        return text


__all__ = ["DEFAULT_MODEL", "DEFAULT_OLLAMA_URL", "LLMClient", "LLMError", "OllamaLLM"]
