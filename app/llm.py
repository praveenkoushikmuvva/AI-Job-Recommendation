"""HTTPX clients for Groq LLM (chat + native tool calling) and Gemini embeddings."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import httpx

from app.config import Settings
from app.logging_utils import get_logger, log_event

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class ExternalAPIError(RuntimeError):
    """Raised when an external API call fails or is unconfigured."""

    def __init__(self, provider: str, message: str, status_code: int | None = None):
        super().__init__(f"{provider} API error: {message}")
        self.provider = provider
        self.status_code = status_code


def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return min(max(float(retry_after), 0.5), 15.0)
            except ValueError:
                pass
        # Check Google API JSON error details for RetryInfo / "Please retry in Xs"
        try:
            body_text = response.text
            import re

            m = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", body_text, re.IGNORECASE)
            if m:
                return min(max(float(m.group(1)) + 0.5, 1.0), 25.0)
        except Exception:
            pass
    return min(2.0 * (2**attempt), 15.0)


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


class GroqClient:
    """Resilient REST client for Groq Chat Completions API."""

    def __init__(self, settings: Settings, http_client: httpx.Client | None = None):
        self.api_key = settings.groq_api_key
        self.model = settings.groq_model
        self.timeout = settings.request_timeout_seconds
        self.max_retries = settings.max_retries
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(connect=10.0, read=self.timeout, write=15.0, pool=10.0),
            limits=httpx.Limits(max_keepalive_connections=5, keepalive_expiry=10.0),
        )
        self._owns_client = http_client is None
        self.logger = get_logger("app.llm.groq", settings.log_level)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        response_format: dict[str, str] | None = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        """Call Groq chat completions with bounded retries and safe error logging."""
        if not self.api_key:
            raise ExternalAPIError("Groq", "GROQ_API_KEY is not configured.")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
        if response_format:
            payload["response_format"] = response_format

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(GROQ_CHAT_URL, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    delay = _retry_delay(resp, attempt)
                    log_event(
                        self.logger,
                        logging.WARNING,
                        "Groq transient HTTP error; retrying",
                        status_code=resp.status_code,
                        attempt=attempt + 1,
                        delay_seconds=delay,
                    )
                    time.sleep(delay)
                    continue
                if resp.status_code >= 400:
                    raise ExternalAPIError(
                        "Groq",
                        f"HTTP {resp.status_code}: {resp.text[:300]}",
                        status_code=resp.status_code,
                    )
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    raise ExternalAPIError("Groq", "Response returned no choices.")
                return choices[0]["message"]
            except httpx.TransportError as exc:
                last_err = exc
                if attempt < self.max_retries:
                    delay = _retry_delay(None, attempt)
                    log_event(
                        self.logger,
                        logging.WARNING,
                        "Groq transport error; retrying",
                        attempt=attempt + 1,
                        error=str(exc),
                    )
                    time.sleep(delay)
                    continue
                raise ExternalAPIError("Groq", f"Transport failure: {exc}") from exc

        raise ExternalAPIError("Groq", f"Failed after retries: {last_err}")

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        """Request structured JSON output from Groq and parse it."""
        msg = self.chat_completion(
            messages=messages,
            response_format={"type": "json_object"},
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = (msg.get("content") or "").strip()
        if not content:
            raise ExternalAPIError("Groq", "Model returned empty JSON content.")
        cleaned = _strip_json_fences(content)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ExternalAPIError("Groq", f"Invalid JSON response: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ExternalAPIError("Groq", "Expected JSON object from Groq.")
        return parsed


class GeminiEmbeddingClient:
    """REST client for Google Gemini gemini-embedding-001 embeddings."""

    def __init__(self, settings: Settings, http_client: httpx.Client | None = None):
        self.api_key = settings.gemini_api_key
        self.model = settings.gemini_embedding_model
        self.timeout = settings.request_timeout_seconds
        self.max_retries = settings.max_retries
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(connect=10.0, read=self.timeout, write=15.0, pool=10.0),
            limits=httpx.Limits(max_keepalive_connections=5, keepalive_expiry=10.0),
        )
        self._owns_client = http_client is None
        self.logger = get_logger("app.llm.gemini", settings.log_level)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    @staticmethod
    def _truncate_text(text: str, max_chars: int = 8000) -> str:
        clean = " ".join(text.split())
        return clean[:max_chars] if len(clean) > max_chars else clean

    def _post_with_retry(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.api_key:
            raise ExternalAPIError("Gemini", "GEMINI_API_KEY is not configured.")

        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(url, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    delay = _retry_delay(resp, attempt)
                    log_event(
                        self.logger,
                        logging.WARNING,
                        "Gemini transient HTTP error; retrying",
                        status_code=resp.status_code,
                        attempt=attempt + 1,
                        delay_seconds=delay,
                    )
                    time.sleep(delay)
                    continue
                if resp.status_code >= 400:
                    raise ExternalAPIError(
                        "Gemini",
                        f"HTTP {resp.status_code}: {resp.text[:300]}",
                        status_code=resp.status_code,
                    )
                return resp.json()
            except httpx.TransportError as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(_retry_delay(None, attempt))
                    continue
                raise ExternalAPIError("Gemini", f"Transport failure: {exc}") from exc

        raise ExternalAPIError("Gemini", f"Failed after retries: {last_err}")

    def embed_text(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
        """Generate a single embedding vector using gemini-embedding-001."""
        cleaned = self._truncate_text(text)
        if not cleaned:
            raise ExternalAPIError("Gemini", "Cannot embed empty text.")
        url = f"{GEMINI_API_BASE}/{self.model}:embedContent"
        payload = {
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": cleaned}]},
            "taskType": task_type,
        }
        data = self._post_with_retry(url, payload)
        values = (data.get("embedding") or {}).get("values")
        if not values or not isinstance(values, list):
            raise ExternalAPIError("Gemini", "Missing embedding values in response.")
        return [float(x) for x in values]

    def embed_batch(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        batch_size: int = 20,
    ) -> list[list[float]]:
        """Generate embedding vectors in batches using batchEmbedContents."""
        if not texts:
            return []
        url = f"{GEMINI_API_BASE}/{self.model}:batchEmbedContents"
        all_vectors: list[list[float]] = []

        for start in range(0, len(texts), batch_size):
            if start > 0:
                time.sleep(0.4)
            chunk = texts[start : start + batch_size]
            requests_payload = [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": self._truncate_text(t) or "empty"}]},
                    "taskType": task_type,
                }
                for t in chunk
            ]
            data = self._post_with_retry(url, {"requests": requests_payload})
            embeddings = data.get("embeddings") or []
            if len(embeddings) != len(chunk):
                raise ExternalAPIError(
                    "Gemini",
                    f"Batch embedding count mismatch: expected {len(chunk)}, got {len(embeddings)}",
                )
            for item in embeddings:
                vals = item.get("values") or []
                if not vals:
                    raise ExternalAPIError("Gemini", "Empty vector inside batchEmbedContents response.")
                all_vectors.append([float(x) for x in vals])

        return all_vectors
