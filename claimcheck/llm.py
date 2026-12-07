"""A small, provider-agnostic LLM client.

Why write our own instead of using LangChain?
  * We only need one thing: "send a prompt, get JSON text back".
  * Owning this layer makes it easy to swap providers (Groq today, local Ollama later)
    and to record tokens and latency for every call (monitoring, Weekend 10).

Every client returns an LLMResponse with the text plus usage numbers.
"""
import os
import re
import time
from dataclasses import dataclass
from typing import Protocol

import httpx


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    # "stop" = finished normally, "length" = cut off by the token limit,
    # "invalid_json" = the provider's JSON mode rejected the output (text holds what it generated)
    finish_reason: str = "stop"


class LLMUnavailableError(RuntimeError):
    """The provider cannot be used right now (no network, quota used up, bad key).
    This says nothing about the bill, so an evaluation should stop, not score it as a failure."""


class LLMAuthError(LLMUnavailableError):
    """Bad or revoked API key."""


MAX_ATTEMPTS = 6
MAX_WAIT_S = 120  # rate-limit waits longer than this (daily quota) stop the run instead
_TRY_AGAIN = re.compile(r"try again in (?:(\d+)m)?([\d.]+)s")


def _wait_seconds(resp: httpx.Response, attempt: int) -> float:
    """How long the provider asks us to wait: the retry-after header, else the
    'Please try again in 1m19.2s' text in Groq's message, else exponential backoff."""
    header = resp.headers.get("retry-after")
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    m = _TRY_AGAIN.search(resp.text)
    if m:
        return 60 * int(m.group(1) or 0) + float(m.group(2))
    return float(2 ** (attempt + 2))  # 4, 8, 16, 32, 64 s


class LLMClient(Protocol):
    def complete_json(self, system: str, user: str) -> LLMResponse: ...


class GroqClient:
    """Groq's API follows the OpenAI chat-completions format."""

    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: float = 60):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Put it in the .env file.")
        # Model names change over time: check Groq's model list and set GROQ_MODEL in .env.
        self.model = model or os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
        self.timeout = timeout
        # Tuned on dev bills 1-20 (eval/results/pipeline_groq_dev_low_psm6.json): "low" reasoning
        # was faster and more accurate than the default, and 16k output tokens stops long bills
        # being cut off. Set either to "none" in .env to fall back to the provider default.
        effort = os.environ.get("GROQ_REASONING_EFFORT", "low")
        self.reasoning_effort = None if effort.lower() == "none" else effort
        max_tokens = os.environ.get("GROQ_MAX_TOKENS", "16000")
        self.max_tokens = None if max_tokens.lower() == "none" else int(max_tokens)

    def complete_json(self, system: str, user: str) -> LLMResponse:
        start = time.perf_counter()
        resp = None
        last = MAX_ATTEMPTS - 1
        for attempt in range(MAX_ATTEMPTS):  # retry on rate limits, server hiccups, network blips
            try:
                resp = self._post(system, user)
            except httpx.TransportError as e:  # DNS failure, connection refused, timeout...
                if attempt == last:
                    raise LLMUnavailableError(f"Cannot reach Groq: {e}") from e
                time.sleep(2 ** (attempt + 1))
                continue
            if resp.status_code not in (429, 500, 502, 503) or attempt == last:
                break
            wait = _wait_seconds(resp, attempt)
            if resp.status_code == 429 and wait > MAX_WAIT_S:
                break  # e.g. the daily quota: waiting minutes per bill is pointless, so stop
            time.sleep(wait + 1)  # per-minute limit: clears in seconds, so wait and carry on
        latency_ms = (time.perf_counter() - start) * 1000
        if resp.status_code in (401, 403):
            raise LLMAuthError(f"Groq rejected the API key ({resp.status_code}). Update GROQ_API_KEY in .env.")
        if resp.status_code == 429:  # still limited after waiting, e.g. the daily token quota is used up
            raise LLMUnavailableError(f"Groq rate limit: {resp.text[:300]}")
        if resp.status_code == 400:
            # Groq checks JSON mode output itself and returns 400 if it is not valid JSON.
            # That is a bad *answer*, not a bad request: hand it back so the caller's
            # retry-with-feedback loop can deal with it like any other invalid JSON.
            error = (resp.json() if resp.headers.get("content-type", "").startswith("application/json")
                     else {}).get("error", {})
            if error.get("code") == "json_validate_failed":
                return LLMResponse(text=error.get("failed_generation") or "", model=self.model,
                                   latency_ms=latency_ms, finish_reason="invalid_json")
        if resp.status_code != 200:
            # Show Groq's own error message (e.g. "model not found") instead of a bare status code
            raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text[:500]}")
        data = resp.json()
        usage = data.get("usage", {})
        choice = data["choices"][0]
        return LLMResponse(
            text=choice["message"]["content"] or "",
            model=self.model,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            latency_ms=latency_ms,
            finish_reason=choice.get("finish_reason") or "stop",
        )

    def _payload(self, system: str, user: str) -> dict:
        payload = {
            "model": self.model,
            "temperature": 0,  # same input -> (nearly) same output; important for evaluation
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.max_tokens:
            payload["max_completion_tokens"] = self.max_tokens
        return payload

    def _post(self, system: str, user: str) -> httpx.Response:
        return httpx.post(self.URL, headers={"Authorization": f"Bearer {self.api_key}"},
                          json=self._payload(system, user), timeout=self.timeout)


class OllamaClient:
    """Runs a model on your own machine (used in Weekend 11 for the local vs hosted comparison)."""

    def __init__(self, model: str | None = None, host: str | None = None, timeout: float = 300):
        self.model = model or os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
        self.host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.timeout = timeout

    def complete_json(self, system: str, user: str) -> LLMResponse:
        start = time.perf_counter()
        resp = httpx.post(
            f"{self.host}/api/chat",
            json={"model": self.model, "stream": False, "format": "json",
                  "options": {"temperature": 0},
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": user}]},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return LLMResponse(
            text=data["message"]["content"],
            model=self.model,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            latency_ms=(time.perf_counter() - start) * 1000,
        )


def get_client(provider: str) -> LLMClient:
    if provider == "groq":
        return GroqClient()
    if provider == "ollama":
        return OllamaClient()
    raise ValueError(f"Unknown provider '{provider}' (use 'groq' or 'ollama')")
