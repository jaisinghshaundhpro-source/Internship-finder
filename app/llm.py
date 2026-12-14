from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from typing import Any, Awaitable, Callable

import httpx

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

DEFAULT_GROQ_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
]
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
TRANSIENT_STATUS_CODES = {500, 502, 503, 504}


class LLMError(RuntimeError):
    """Raised when all configured LLM providers/models fail."""


class LLMClient:
    def __init__(
        self,
        groq_api_key: str | None = None,
        groq_models: list[str] | None = None,
        gemini_api_key: str | None = None,
        gemini_model: str | None = None,
        concurrency: int = 3,
        timeout: float = 45.0,
    ) -> None:
        self.groq_api_key = (groq_api_key or os.getenv("GROQ_API_KEY", "")).strip()
        env_models = [
            m.strip()
            for m in os.getenv("GROQ_MODELS", "").split(",")
            if m.strip()
        ]
        self.groq_models = groq_models or env_models or list(DEFAULT_GROQ_MODELS)
        self.gemini_api_key = (gemini_api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        self.gemini_model = (
            gemini_model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        ).strip()

        self._sem = asyncio.Semaphore(concurrency)
        self._timeout = timeout
        self._model_idx = 0
        self._cache: dict[str, dict[str, Any]] = {}
        self.llm_calls = 0
        self.cache_hits = 0

    def configured_targets(self) -> list[tuple[str, str]]:
        targets: list[tuple[str, str]] = []
        if self.groq_api_key:
            targets.extend(("groq", m) for m in self.groq_models)
        if self.gemini_api_key and self.gemini_model:
            targets.append(("gemini", self.gemini_model))
        return targets

    def _build_request(
        self,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_completion_tokens: int,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        if "json" not in (system_prompt + " " + user_prompt).lower():
            system_prompt = system_prompt.rstrip() + " Respond with valid JSON."

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        if provider == "groq":
            url = GROQ_URL
            headers = {
                "Authorization": f"Bearer {self.groq_api_key}",
                "Content-Type": "application/json",
            }
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "response_format": {"type": "json_object"},
                "max_completion_tokens": max_completion_tokens,
            }
            if "gpt-oss" in model.lower():
                payload["reasoning_effort"] = "low"
            return url, headers, payload

        if provider == "gemini":
            url = GEMINI_URL
            headers = {
                "Authorization": f"Bearer {self.gemini_api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": model,
                "messages": messages,
                "response_format": {"type": "json_object"},
                "max_tokens": max_completion_tokens,
            }
            return url, headers, payload

        raise LLMError(f"Unknown provider: {provider}")

    async def _call_once(
        self,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_completion_tokens: int,
    ) -> tuple[httpx.Response, dict[str, Any]]:
        url, headers, payload = self._build_request(
            provider, model, system_prompt, user_prompt, max_completion_tokens
        )
        async with self._sem:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                for attempt in range(2):
                    try:
                        resp = await client.post(url, headers=headers, json=payload)
                        if resp.status_code in TRANSIENT_STATUS_CODES and attempt == 0:
                            await asyncio.sleep(1.5)
                            continue
                        if resp.status_code == 429:
                            return resp, {}
                        resp.raise_for_status()
                        self.llm_calls += 1
                        return resp, resp.json()
                    except (httpx.TimeoutException, httpx.TransportError) as exc:
                        if attempt == 0:
                            await asyncio.sleep(1.5)
                            continue
                        raise LLMError(f"{provider}/{model} transport error: {exc}") from exc
                    except httpx.HTTPStatusError as exc:
                        body = exc.response.text[:300]
                        raise LLMError(
                            f"{provider}/{model} HTTP {exc.response.status_code}: {body}"
                        ) from exc
        raise LLMError(f"{provider}/{model} failed unexpectedly")

    async def probe_model(
        self,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_completion_tokens: int = 200,
    ) -> dict[str, Any]:
        """Single-model call used by smoke.py to inspect raw response keys."""
        resp, raw = await self._call_once(
            provider, model, system_prompt, user_prompt, max_completion_tokens
        )
        if resp.status_code == 429:
            raise LLMError(f"{provider}/{model} HTTP 429: {resp.text[:200]}")
        parsed = _extract_json_content(raw)
        return {"raw": raw, "parsed": parsed}

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        cache_key: str | None = None,
        bypass_cache: bool = False,
        max_completion_tokens: int = 1500,
        on_progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        key = cache_key or hashlib.sha256(
            f"{system_prompt}\n---\n{user_prompt}".encode("utf-8")
        ).hexdigest()

        if not bypass_cache and key in self._cache:
            self.cache_hits += 1
            return self._cache[key]

        targets: list[tuple[str, str]] = []
        if self.groq_api_key and self.groq_models:
            start = self._model_idx % len(self.groq_models)
            self._model_idx += 1
            rotated = self.groq_models[start:] + self.groq_models[:start]
            targets.extend(("groq", m) for m in rotated)
        if self.gemini_api_key and self.gemini_model:
            targets.append(("gemini", self.gemini_model))

        if not targets:
            raise LLMError("Neither GROQ_API_KEY nor GEMINI_API_KEY is configured.")

        errors: list[str] = []
        retry_wait: float | None = None

        for provider, model in targets:
            try:
                resp, raw = await self._call_once(
                    provider, model, system_prompt, user_prompt, max_completion_tokens
                )
                if resp.status_code == 429:
                    retry_wait = _parse_retry_after(resp)
                    errors.append(f"{provider}/{model}: 429")
                    continue
                parsed = _extract_json_content(raw)
                self._cache[key] = parsed
                return parsed
            except LLMError as exc:
                errors.append(str(exc))

        if retry_wait is not None and targets:
            if on_progress:
                await on_progress("waiting for LLM limit")
            await asyncio.sleep(retry_wait)
            provider, model = targets[0]
            resp, raw = await self._call_once(
                provider, model, system_prompt, user_prompt, max_completion_tokens
            )
            if resp.status_code != 429:
                parsed = _extract_json_content(raw)
                self._cache[key] = parsed
                return parsed
            errors.append(f"{provider}/{model} after retry-after: 429")

        raise LLMError("All LLM targets failed: " + " | ".join(errors))

    def stats(self) -> dict[str, int]:
        return {"llm_calls": self.llm_calls, "cache_hits": self.cache_hits}


def _parse_retry_after(resp: httpx.Response) -> float:
    ra = resp.headers.get("retry-after")
    if ra:
        try:
            return min(max(float(ra), 1.0), 20.0)
        except ValueError:
            pass
    return 5.0


def _extract_json_content(raw: dict[str, Any]) -> dict[str, Any]:
    choices = raw.get("choices") or []
    if not choices:
        raise LLMError(f"No choices in LLM response: {list(raw.keys())}")
    content = (choices[0].get("message") or {}).get("content") or ""
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Invalid JSON from LLM: {text[:200]}") from exc
    if not isinstance(parsed, dict):
        raise LLMError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed