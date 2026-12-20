"""DeepSeek Flash streaming adapter (OpenAI-compatible)."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx

from . import __version__
from .config import Settings
from .llm import LLMDelta
from .logging import get_logger
from .protocol import ToolCall

logger = get_logger("echobridge.deepseek")

# Backoff between attempts.  A stall is retried immediately: the previous
# request was already silent for the whole first-token budget, so waiting
# another second only stretches the silence the user hears.
RETRY_DELAYS: tuple[float, float] = (1.0, 2.0)
STALL_RETRY_DELAYS: tuple[float, float] = (0.0, 2.0)


class FirstContentTimeout(TimeoutError):
    """The stream opened but produced nothing in time -- safe to retry."""


def _uses_opencode_go(url: httpx.URL) -> bool:
    return (
        url.scheme == "https"
        and url.host == "opencode.ai"
        and url.port is None
        and url.raw_path.startswith((b"/inference/go/", b"/zen/go/"))
    )


class DeepSeekLLM:
    def __init__(self, settings: Settings, *, session_id: str | None = None) -> None:
        if not settings.llm_api_key:
            raise ValueError("ECHOBRIDGE_LLM_API_KEY is required for llm_backend=deepseek")
        self._settings = settings
        self._headers = {
            "Authorization": f"Bearer {settings.llm_api_key}",
            "User-Agent": "curl/8.0",
        }
        if _uses_opencode_go(httpx.URL(settings.llm_url)):
            self._headers["User-Agent"] = f"EchoBridge/{__version__}"
            self._headers["x-opencode-session"] = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        # httpx's default keep-alive expiry is 5 s.  Conversation gaps are
        # usually longer, which forced a new TLS handshake (about 270 ms on
        # this link) before nearly every turn.
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                settings.llm_total_timeout_s,
                connect=5.0,
                read=settings.llm_total_timeout_s,
            ),
            limits=httpx.Limits(
                max_connections=4,
                max_keepalive_connections=4,
                keepalive_expiry=max(5.0, settings.llm_keepalive_s),
            ),
        )
        self._warm_lock = asyncio.Lock()
        self._last_warm = 0.0

    @staticmethod
    def _models_url(url: str) -> str:
        if _uses_opencode_go(httpx.URL(url)):
            return "https://opencode.ai/inference/go/v1/models"
        for suffix in ("/chat/completions", "/completions"):
            if url.endswith(suffix):
                return url[: -len(suffix)] + "/models"
        return url.rstrip("/") + "/models"

    async def warm(self) -> None:
        """Open the TLS/HTTP connection while the user is still speaking.

        A cheap GET is enough: the handshake and connection-pool entry are the
        expensive part.  /models is supported by OpenAI-compatible gateways;
        even a 401/404 leaves a warm keep-alive connection behind.
        """
        if not self._settings.llm_prewarm:
            return
        now = time.monotonic()
        if now - self._last_warm < 5.0:
            return
        async with self._warm_lock:
            now = time.monotonic()
            if now - self._last_warm < 5.0:
                return
            self._last_warm = now
            started = time.perf_counter()
            try:
                response = await self._client.get(
                    self._models_url(self._settings.llm_url),
                    headers=self._headers,
                    timeout=3.0,
                )
                await response.aread()
                logger.debug(
                    "llm warm %d in %.0f ms",
                    response.status_code,
                    (time.perf_counter() - started) * 1000.0,
                )
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                logger.debug("llm warm failed in %.0f ms: %s", elapsed_ms, exc)

    async def stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AsyncIterator[LLMDelta]:
        payload: dict[str, Any] = {
            "model": self._settings.llm_model,
            "messages": messages,
            "stream": True,
            "max_tokens": self._settings.llm_max_tokens,
            "temperature": self._settings.llm_temperature,
        }
        if self._settings.llm_thinking == "enabled":
            payload["thinking"] = {"type": "enabled"}
            payload["reasoning_effort"] = "low"
        else:
            # reasoning_effort=low only reduces depth; thinking stays on and
            # still adds 200-400 ms before the first spoken character.
            payload["thinking"] = {"type": "disabled"}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {
            **self._headers,
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

        started = time.perf_counter()
        for attempt in range(3):
            attempt_started = time.perf_counter()
            # Set once a delta reached the caller.  Retrying after that point
            # would speak the beginning of the answer twice.
            emitted = False
            try:
                async with self._client.stream(
                    "POST", self._settings.llm_url, json=payload, headers=headers
                ) as response:
                    if response.status_code in (429, 500, 502, 503, 504):
                        body = (await response.aread()).decode("utf-8", "replace")
                        if attempt < 2:
                            delay = RETRY_DELAYS[attempt]
                            logger.warning(
                                "llm http %d, retry in %.1fs", response.status_code, delay
                            )
                            await asyncio.sleep(delay)
                            continue
                        raise RuntimeError(
                            f"DeepSeek HTTP {response.status_code}: {body[:200]}"
                        )
                    if response.status_code != 200:
                        body = (await response.aread()).decode("utf-8", "replace")
                        raise RuntimeError(
                            f"DeepSeek HTTP {response.status_code}: {body[:200]}"
                        )
                    async for delta in self._parse_sse(response, attempt_started):
                        emitted = True
                        yield delta
                    logger.info("llm stream done in %.0f ms", (time.perf_counter() - started) * 1000)
                    return
            except FirstContentTimeout:
                # The provider answered 200 and then never streamed a token.
                # That is a wedged upstream connection, not a slow model: retry
                # instead of dropping the turn and leaving the user in silence.
                if emitted or attempt == 2:
                    raise
                delay = STALL_RETRY_DELAYS[attempt]
                logger.warning(
                    "llm stalled %.0f ms before first content, retry %d in %.1fs",
                    (time.perf_counter() - attempt_started) * 1000.0,
                    attempt + 1,
                    delay,
                )
                await asyncio.sleep(delay)
            except (httpx.TimeoutException, httpx.NetworkError):
                if emitted or attempt == 2:
                    raise
                await asyncio.sleep(RETRY_DELAYS[attempt])
        raise RuntimeError("DeepSeek request failed after retries")

    async def _parse_sse(
        self, response: httpx.Response, request_started: float | None = None
    ) -> AsyncIterator[LLMDelta]:
        lines = response.aiter_lines().__aiter__()
        started = time.monotonic()
        if request_started is None:
            request_started = time.perf_counter()
        first_content = False
        first_tool = False
        accumulated: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        first_content_deadline = started + self._settings.llm_first_token_timeout_s
        total_deadline = started + self._settings.llm_total_timeout_s

        while True:
            now = time.monotonic()
            if now >= total_deadline:
                raise TimeoutError("DeepSeek total timeout")
            timeout = total_deadline - now
            if not first_content and not first_tool:
                timeout = min(timeout, max(0.1, first_content_deadline - now))
            try:
                line = await asyncio.wait_for(anext(lines), timeout=timeout)
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError as exc:
                if not first_content and not first_tool:
                    raise FirstContentTimeout("DeepSeek first content timeout") from exc
                raise TimeoutError("DeepSeek stream timeout") from exc
            if not line:
                continue
            if line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                logger.debug("bad SSE JSON ignored")
                continue
            if event.get("error"):
                raise RuntimeError(f"DeepSeek error: {event['error']}")
            choices = event.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            # reasoning_content is deliberately never forwarded.
            content = delta.get("content")
            if isinstance(content, str) and content:
                if not first_content:
                    first_content = True
                    # Measure from the request write, not from the SSE parser:
                    # the old number excluded connect + provider first token.
                    logger.info(
                        "llm first content %.0f ms",
                        (time.perf_counter() - request_started) * 1000,
                    )
                yield LLMDelta(text=content)
            for tool_delta in delta.get("tool_calls") or []:
                if not isinstance(tool_delta, dict):
                    continue
                index = int(tool_delta.get("index") or 0)
                slot = accumulated.setdefault(
                    index, {"id": "", "name": "", "arguments": ""}
                )
                if tool_delta.get("id"):
                    slot["id"] = str(tool_delta["id"])
                function = tool_delta.get("function") or {}
                if function.get("name"):
                    slot["name"] = str(function["name"])
                if function.get("arguments"):
                    slot["arguments"] += str(function["arguments"])
                first_tool = True
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])

        calls: list[ToolCall] = []
        for index in sorted(accumulated):
            slot = accumulated[index]
            if not slot.get("name"):
                continue
            calls.append(
                ToolCall(
                    call_id=slot.get("id") or f"call_{index}",
                    name=slot["name"],
                    arguments=slot.get("arguments") or "{}",
                )
            )
        if calls:
            logger.info("llm tool_calls=%d finish=%s", len(calls), finish_reason or "-")
            yield LLMDelta(tool_calls=calls, done=True)
        else:
            yield LLMDelta(done=True)

    async def close(self) -> None:
        await self._client.aclose()
