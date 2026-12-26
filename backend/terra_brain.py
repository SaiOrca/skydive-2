"""ChatGPT GPT-6.1 Terra multimodal (vision + voice + desktop tools) brain for Skydive 2.0.

Authenticates via official 'Sign in with ChatGPT' OAuth 2.0 Bearer tokens (with automatic
token refresh), Codex CLI session reuse, or an OpenAI API key, and calls OpenAI's standard
`/v1/chat/completions` (for GPT-6.1 Terra vision + batched tool calling) and
`/v1/audio/transcriptions` (for standalone live PipeWire mic hearing).
"""

from __future__ import annotations

import asyncio
import io
import logging
import time
from typing import Any
import wave

import httpx

from chatgpt_auth import ChatGPTAuthManager, DEFAULT_TERRA_MODEL
from groq_brain import (
    GroqFastBrain,
    MAX_SUMMARY_CHARS,
    _parse_answer,
    _retry_delay,
    extract_groq_thought,
)

LOG = logging.getLogger("skydive.terra")

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_TRANSCRIBE_URL = "https://api.openai.com/v1/audio/transcriptions"
DEFAULT_TRANSCRIBE_MODEL = "gpt-4o-mini-transcribe"


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw 16kHz mono int16 PipeWire PCM bytes in a minimal WAV header in memory."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class ChatGPTTerraBrain(GroqFastBrain):
    """Live multimodal GPT-6.1 Terra brain backed by official ChatGPT OAuth / OpenAI auth."""

    provider_name: str = "ChatGPT Terra"
    chat_url: str = OPENAI_CHAT_URL
    default_timeout = 5.5
    extra_headers: dict[str, str] = {}

    def __init__(
        self,
        *,
        auth: ChatGPTAuthManager | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ) -> None:
        self.auth = auth or ChatGPTAuthManager()
        initial_key = api_key if api_key is not None else self.auth.current_token_sync()
        chosen_model = (model or self.auth.selected_model() or DEFAULT_TERRA_MODEL).strip()
        super().__init__(api_key=initial_key, model=chosen_model, timeout=timeout)
        self._skip_reasoning_param = False

    @property
    def supports_vision(self) -> bool:
        return True

    @property
    def enabled(self) -> bool:
        return bool(self.api_key or self.auth.has_active_session())

    def reload_auth(self) -> bool:
        """Refresh cached token & selected Terra model immediately after browser sign-in or sign-out."""
        self.api_key = self.auth.current_token_sync()
        self.model = self.auth.selected_model() or DEFAULT_TERRA_MODEL
        self._cooldown_until = 0.0
        return self.enabled

    async def _post_with_token(self, payload: dict[str, Any], token: str) -> tuple[int, Any]:
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout, connect=min(2.5, self.timeout)),
                limits=httpx.Limits(max_connections=6, max_keepalive_connections=4),
            )
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        resp = await self._async_client.post(self.chat_url, json=payload, headers=headers)
        try:
            body = resp.json()
        except ValueError:
            body = {"error": {"message": resp.text[:240]}}
        if resp.status_code == 429:
            delay = _retry_delay(resp.headers.get("retry-after"))
            if delay > 0:
                self._cooldown_until = max(self._cooldown_until, time.monotonic() + min(delay, 30.0))
        return resp.status_code, body

    async def reason_text(
        self,
        prompt: str,
        *,
        instruction: str = "",
        jpeg_bytes: bytes | None = None,
    ) -> tuple[str, str]:
        """Direct high-speed GPT-6.1 Terra reasoning/solving (works standalone without Gemini key)."""
        if self._closed or not self.enabled:
            return "", ""
        token = await self.auth.ensure_valid_access_token() or self.api_key
        if not token:
            return "", ""
        self.api_key = token
        self.model = self.auth.selected_model() or self.model
        messages: list[dict[str, Any]] = []
        if instruction:
            messages.append({"role": "system", "content": instruction})
        if jpeg_bytes:
            import base64

            b64 = base64.b64encode(jpeg_bytes).decode("ascii")
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "auto"},
                        },
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "max_completion_tokens": 512,
        }
        try:
            status, data = await self._post_with_token(payload, token)
            if status == 401:
                refreshed = await self.auth.ensure_valid_access_token(force_refresh=True)
                if refreshed and refreshed != token:
                    self.api_key = refreshed
                    status, data = await self._post_with_token(payload, refreshed)
            if status == 200 and isinstance(data, dict):
                choices = data.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    text = str(((choices[0].get("message") or {}).get("content")) or "").strip()
                    if text:
                        return text, self.model
        except (httpx.HTTPError, OSError, ValueError):
            pass
        return "", ""

    async def transcribe_audio(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int = 16000,
    ) -> str:
        """Transcribe a live PipeWire speech utterance via OpenAI so Terra hears live even without Gemini."""
        if not pcm_bytes or len(pcm_bytes) < 1600:
            return ""
        token = await self.auth.ensure_valid_access_token() or self.api_key
        if not token:
            return ""
        wav_data = pcm16_to_wav_bytes(pcm_bytes, sample_rate=sample_rate)
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                timeout=httpx.Timeout(10.0, connect=3.0),
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            )
        for model_name in (DEFAULT_TRANSCRIBE_MODEL, "whisper-1"):
            try:
                resp = await self._async_client.post(
                    OPENAI_TRANSCRIBE_URL,
                    headers={"Authorization": f"Bearer {token}"},
                    data={"model": model_name, "response_format": "json"},
                    files={"file": ("speech.wav", wav_data, "audio/wav")},
                )
                if resp.status_code == 401:
                    refreshed = await self.auth.ensure_valid_access_token(force_refresh=True)
                    if refreshed and refreshed != token:
                        token = refreshed
                        self.api_key = refreshed
                        resp = await self._async_client.post(
                            OPENAI_TRANSCRIBE_URL,
                            headers={"Authorization": f"Bearer {token}"},
                            data={"model": model_name, "response_format": "json"},
                            files={"file": ("speech.wav", wav_data, "audio/wav")},
                        )
                if resp.status_code == 200:
                    text = str((resp.json() or {}).get("text") or "").strip()
                    if text:
                        return text
                if resp.status_code not in (400, 404):
                    break
            except (httpx.HTTPError, OSError, ValueError):
                break
        return ""

    async def decide(
        self,
        user_prompt: str,
        *,
        jpeg_bytes: bytes | None,
        ui_summary: str = "",
        memory_context: str = "",
    ) -> dict[str, Any]:
        """Run one multimodal GPT-6.1 Terra vision+tool turn with automatic OAuth refresh."""
        if self._closed or not self.enabled or self.is_cooling_down:
            return {"ok": False, "error": "ChatGPT Terra unavailable"}
        token = await self.auth.ensure_valid_access_token() or self.api_key
        if not token:
            return {"ok": False, "error": "ChatGPT sign-in required"}
        self.api_key = token
        self.model = self.auth.selected_model() or self.model

        started = time.perf_counter()
        messages = self._build_messages(
            user_prompt,
            jpeg_bytes=jpeg_bytes,
            ui_summary=ui_summary[:MAX_SUMMARY_CHARS],
            memory_context=memory_context,
        )
        if messages and messages[0].get("role") == "system":
            messages[0]["content"] = (
                f"Active model identity: You are running on OpenAI {self.model} inside Skydive 2.0.\n"
                + str(messages[0]["content"])
            )
        # Use low-latency vision detail for rapid Set-of-Mark reflexes (~3-5x faster TTFT on OpenAI)
        last_msg = messages[-1] if messages else None
        if isinstance(last_msg, dict) and isinstance(last_msg.get("content"), list):
            for part in last_msg["content"]:
                if isinstance(part, dict) and part.get("type") == "image_url" and isinstance(part.get("image_url"), dict):
                    part["image_url"].setdefault("detail", "low")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": self.tools,
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "temperature": 0.0,
            "max_completion_tokens": 360,
        }
        if not self._skip_reasoning_param and "terra" in self.model.lower():
            payload["reasoning_effort"] = "minimal"

        def elapsed() -> float:
            return round((time.perf_counter() - started) * 1000, 1)

        def failed(message: str, status: int | None = None) -> dict[str, Any]:
            LOG.warning("%s turn failed in %.1f ms (%s)", self.provider_name, elapsed(), message)
            return {
                "ok": False,
                "error": f"{self.provider_name} {message}",
                "status": status,
                "rate_limited": status == 429,
                "elapsed_ms": elapsed(),
            }

        if self._request is not None:
            self._request.cancel()
        self._request = request = asyncio.create_task(self._post_with_token(payload, token))
        try:
            try:
                async with asyncio.timeout(self.timeout) as deadline:
                    status, data = await request
            finally:
                owner = asyncio.current_task()
                if self._request is not request or self._closed or (owner and owner.cancelling()):
                    raise asyncio.CancelledError
            if deadline.expired() or time.perf_counter() - started >= self.timeout:
                raise TimeoutError
            # Auto-drop reasoning_effort once if a specific OpenAI endpoint variant rejects it with HTTP 400
            if status == 400 and "reasoning_effort" in payload:
                self._skip_reasoning_param = True
                payload.pop("reasoning_effort", None)
                status, data = await self._post_with_token(payload, self.api_key)
            # Transparently refresh expired OAuth token once on HTTP 401
            if status == 401:
                refreshed = await self.auth.ensure_valid_access_token(force_refresh=True)
                if refreshed and refreshed != token:
                    self.api_key = refreshed
                    status, data = await self._post_with_token(payload, refreshed)
        except (TimeoutError, httpx.TimeoutException):
            self._cooldown_until = time.monotonic() + 3.0
            return failed("timed out")
        except (httpx.HTTPError, OSError):
            self._cooldown_until = time.monotonic() + 3.0
            return failed("connection failed")
        except (ValueError, RecursionError):
            return failed("invalid response")
        finally:
            if self._request is request:
                self._request = None

        if status != 200:
            err_msg = ""
            if isinstance(data, dict):
                err_obj = data.get("error")
                if isinstance(err_obj, dict):
                    err_msg = str(err_obj.get("message") or err_obj.get("code") or "")[:120]
                elif isinstance(err_obj, str):
                    err_msg = err_obj[:120]
            pause = 12 if status == 429 else (30 if status in (401, 403) else 3 if status >= 500 else 0)
            if pause:
                self._cooldown_until = max(self._cooldown_until, time.monotonic() + pause)
            detail = f"HTTP {status}: {err_msg}" if err_msg else f"HTTP {status}"
            return failed(detail, status)

        try:
            tool_calls, text = _parse_answer(data)
        except (ValueError, RecursionError, OverflowError):
            return failed("invalid or incomplete decision")

        elapsed_ms = elapsed()
        LOG.info("%s (%s) · %d tools in %.1f ms", self.provider_name, self.model, len(tool_calls), elapsed_ms)
        return {
            "ok": True,
            "model": self.model,
            "thought": extract_groq_thought(tool_calls, text),
            "tool_calls": tool_calls,
            "text": text,
            "elapsed_ms": elapsed_ms,
        }
