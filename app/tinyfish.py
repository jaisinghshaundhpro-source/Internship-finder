from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Awaitable, Callable

import httpx

SEARCH_URL = "https://api.search.tinyfish.ai"
FETCH_URL = "https://api.fetch.tinyfish.ai"
AGENT_SSE_URL = "https://agent.tinyfish.ai/v1/automation/run-sse"

TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}

AGENT_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": ["success", "auth_required", "blocked", "incomplete"],
        },
        "reason": {"type": "string"},
        "jobs": {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "location": {"type": "string", "nullable": True},
                    "detail_url": {"type": "string"},
                },
                "required": ["title", "detail_url"],
            },
        },
    },
    "required": ["status", "reason"],
}


class TinyFishError(RuntimeError):
    """Raised on TinyFish API failures."""


class TinyFishClient:
    def __init__(self, api_key: str | None = None, concurrency: int = 3) -> None:
        self.api_key = (api_key or os.getenv("TINYFISH_API_KEY", "")).strip()
        self._sem = asyncio.Semaphore(concurrency)
        self._search_cache: dict[str, dict[str, Any]] = {}
        self._fetch_cache: dict[str, dict[str, Any]] = {}
        self.searches = 0
        self.fetched_urls = 0
        self.agent_runs = 0
        self.cache_hits = 0

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise TinyFishError("TINYFISH_API_KEY is not set.")
        return {"X-API-Key": self.api_key}

    async def _request_with_one_retry(
        self,
        method: str,
        url: str,
        *,
        timeout: float,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        last_err: Exception | None = None
        async with self._sem:
            async with httpx.AsyncClient(timeout=timeout) as client:
                for attempt in range(2):
                    try:
                        resp = await client.request(
                            method,
                            url,
                            headers=self._headers(),
                            params=params,
                            json=json_body,
                        )
                        if resp.status_code in TRANSIENT_STATUS_CODES and attempt == 0:
                            delay = _retry_delay(resp)
                            await asyncio.sleep(delay)
                            continue
                        resp.raise_for_status()
                        return resp.json()
                    except (httpx.TimeoutException, httpx.TransportError) as exc:
                        last_err = exc
                        if attempt == 0:
                            await asyncio.sleep(1.5)
                            continue
                        raise TinyFishError(f"{method} {url} failed: {exc}") from exc
                    except httpx.HTTPStatusError as exc:
                        body = exc.response.text[:300]
                        raise TinyFishError(
                            f"{method} {url} HTTP {exc.response.status_code}: {body}"
                        ) from exc
        raise TinyFishError(f"{method} {url} failed: {last_err}")

    async def search(
        self,
        query: str,
        *,
        purpose: str = "Find live student internships",
        location: str = "IN",
        language: str = "en",
        include_domains: list[str] | None = None,
        bypass_cache: bool = False,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "query": query,
            "purpose": purpose,
            "location": location,
            "language": language,
        }
        if include_domains:
            params["include_domains"] = ",".join(d.strip() for d in include_domains if d.strip())

        cache_key = json.dumps(params, sort_keys=True)
        if not bypass_cache and cache_key in self._search_cache:
            self.cache_hits += 1
            return self._search_cache[cache_key]

        data = await self._request_with_one_retry(
            "GET", SEARCH_URL, timeout=30.0, params=params
        )
        self.searches += 1
        self._search_cache[cache_key] = data
        return data

    async def fetch(
        self,
        urls: list[str],
        *,
        ttl: int | None = None,
        per_url_timeout_ms: int = 30000,
        bypass_cache: bool = False,
    ) -> dict[str, Any]:
        clean_urls = [u.strip() for u in urls if u and u.strip()]
        if not clean_urls:
            return {"results": [], "errors": []}

        skip_local = bypass_cache or ttl == 0
        cached_results: list[dict[str, Any]] = []
        to_fetch: list[str] = []

        for u in clean_urls:
            if not skip_local and u in self._fetch_cache:
                self.cache_hits += 1
                cached_results.append(self._fetch_cache[u])
            else:
                to_fetch.append(u)

        if not to_fetch:
            return {"results": cached_results, "errors": []}

        all_results = list(cached_results)
        all_errors: list[dict[str, Any]] = []
        raw_single: dict[str, Any] | None = None

        for i in range(0, len(to_fetch), 10):
            batch = to_fetch[i : i + 10]
            payload: dict[str, Any] = {
                "urls": batch,
                "format": "markdown",
                "links": True,
                "per_url_timeout_ms": per_url_timeout_ms,
            }
            if ttl is not None:
                payload["ttl"] = ttl

            data = await self._request_with_one_retry(
                "POST", FETCH_URL, timeout=60.0, json_body=payload
            )
            self.fetched_urls += len(batch)

            if len(to_fetch) <= 10 and not cached_results:
                raw_single = data

            for item in data.get("results") or []:
                all_results.append(item)
                item_url = item.get("url")
                if not skip_local and item_url:
                    self._fetch_cache[item_url] = item

            for err in data.get("errors") or []:
                all_errors.append(err)

        if raw_single is not None:
            return raw_single
        return {"results": all_results, "errors": all_errors}

    async def run_agent(
        self,
        url: str,
        goal: str,
        *,
        browser_profile: str = "lite",
        max_duration_seconds: int = 75,
        output_schema: dict[str, Any] | None = None,
        on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Run TinyAgent SSE once. Never retries automatically."""
        payload: dict[str, Any] = {
            "url": url,
            "goal": goal,
            "browser_profile": browser_profile,
            "agent_config": {"max_duration_seconds": max_duration_seconds},
            "output_schema": output_schema or AGENT_OUTPUT_SCHEMA,
        }
        headers = {**self._headers(), "Accept": "text/event-stream"}
        timeout = httpx.Timeout(120.0, connect=15.0)
        events: list[dict[str, Any]] = []
        streaming_url: str | None = None
        final_event: dict[str, Any] | None = None

        async with self._sem:
            self.agent_runs += 1
            try:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    async with client.stream(
                        "POST", AGENT_SSE_URL, headers=headers, json=payload
                    ) as resp:
                        if resp.status_code >= 400:
                            body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                            raise TinyFishError(f"Agent HTTP {resp.status_code}: {body}")

                        current_event: str | None = None
                        data_lines: list[str] = []

                        async for line in resp.aiter_lines():
                            if line.startswith("event:"):
                                current_event = line[6:].strip()
                            elif line.startswith("data:"):
                                data_lines.append(line[5:].strip())
                            elif line == "" and (current_event or data_lines):
                                raw_data = "\n".join(data_lines)
                                parsed = _parse_sse_data(raw_data)
                                evt = {"event": current_event, "data": parsed}
                                events.append(evt)
                                if isinstance(parsed, dict):
                                    s_url = parsed.get("streamingUrl") or parsed.get("streaming_url")
                                    if s_url and not streaming_url:
                                        streaming_url = str(s_url)
                                    evt_type = (parsed.get("type") or current_event or "").upper()
                                    if evt_type == "COMPLETE":
                                        final_event = evt
                                if on_event:
                                    await on_event(evt)
                                current_event = None
                                data_lines = []
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                raise TinyFishError(f"Agent stream failed for {url}: {exc}") from exc

        return {
            "events": events,
            "streaming_url": streaming_url,
            "final_event": final_event or (events[-1] if events else None),
        }

    def stats(self) -> dict[str, int]:
        return {
            "searches": self.searches,
            "fetched_urls": self.fetched_urls,
            "agent_runs": self.agent_runs,
            "cache_hits": self.cache_hits,
        }


def _retry_delay(resp: httpx.Response) -> float:
    ra = resp.headers.get("retry-after")
    if ra:
        try:
            return min(max(float(ra), 0.5), 15.0)
        except ValueError:
            pass
    return 1.5


def _parse_sse_data(raw: str) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw