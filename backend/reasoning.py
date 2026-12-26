"""Read-only problem solving with bounded, cancellable provider calls."""

from __future__ import annotations

import asyncio
import base64
import logging
import os

import httpx
from google.genai import types

from groq_brain import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_OPENROUTER_FREE_MODEL,
    GROQ_CHAT_URL,
    OPENROUTER_CHAT_URL,
)

LOG = logging.getLogger("skydive.reasoning")
STRATEGIC_FALLBACK_MODELS = ("gemini-4-hydrogen", "gemini-3.5-flash-lite")
BACKUP_SECONDS = 4.0


async def _backup(prompt: str, instruction: str, jpeg: bytes | None) -> tuple[str, str]:
    """Text uses Groq first. Only the free vision router may receive image data."""
    providers = []
    if not jpeg and (key := os.getenv("GROQ_API_KEY", "").strip()):
        providers.append((GROQ_CHAT_URL, key, DEFAULT_GROQ_MODEL))
    if key := os.getenv("OPENROUTER_API_KEY", "").strip():
        providers.append((OPENROUTER_CHAT_URL, key, DEFAULT_OPENROUTER_FREE_MODEL))
    if not providers:
        return "", ""

    content = prompt
    if jpeg:
        data = base64.b64encode(jpeg).decode("ascii")
        content = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{data}"},
            },
        ]
    async with httpx.AsyncClient(trust_env=False) as transport:
        for url, key, model in providers:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": content},
                ],
                "max_completion_tokens": 1024,
            }
            if url == GROQ_CHAT_URL:
                payload.update(reasoning_effort="medium", include_reasoning=False)
            try:
                async with asyncio.timeout(
                    2.0 if url == GROQ_CHAT_URL else BACKUP_SECONDS
                ):
                    response = await transport.post(
                        url, headers={"Authorization": f"Bearer {key}"}, json=payload
                    )
                if response.status_code != 200:
                    LOG.warning("Reasoning fallback HTTP %d", response.status_code)
                    continue
                choice = response.json()["choices"][0]
                if choice.get("finish_reason") == "content_filter":
                    return "", ""
                if choice.get("finish_reason") != "stop" or choice.get("error"):
                    continue
                text = choice["message"]["content"]
                if isinstance(text, str) and text.strip():
                    return text.strip(), model
            except (
                TimeoutError,
                httpx.HTTPError,
                OSError,
                ValueError,
                KeyError,
                AttributeError,
                TypeError,
                IndexError,
            ) as exc:
                LOG.warning("Reasoning fallback failed (%s)", type(exc).__name__)
    return "", ""


async def reason(
    client,
    prompt: str,
    *,
    instruction: str,
    model: str,
    jpeg_bytes: bytes | None = None,
    depth: str = "medium",
    search: bool = False,
) -> tuple[str, str]:
    """Return (answer, model). The caller explicitly authorizes any Google Search."""
    level = depth.strip().upper()
    if level not in {"LOW", "MEDIUM", "HIGH"}:
        level = "MEDIUM"
    config = types.GenerateContentConfig(
        system_instruction=instruction,
        max_output_tokens=1536 if level == "HIGH" else 1024,
        thinking_config=types.ThinkingConfig(thinking_level=level),
        tools=[types.Tool(google_search=types.GoogleSearch())] if search else None,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    contents = prompt
    if jpeg_bytes:
        contents = [
            types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
            prompt,
        ]

    try:
        # All Gemini candidates share a deadline. Switch IDs for missing models
        # only, since another ID won't fix a transport or account failure.
        async with asyncio.timeout(9.0 if level == "HIGH" else 6.0):
            for candidate in dict.fromkeys((model, *STRATEGIC_FALLBACK_MODELS)):
                try:
                    result = await client.aio.models.generate_content(
                        model=candidate, contents=contents, config=config
                    )
                except Exception as exc:
                    if getattr(exc, "code", None) == 404:
                        continue
                    raise
                if getattr(
                    getattr(result, "prompt_feedback", None), "block_reason", None
                ):
                    return "", ""
                candidates = getattr(result, "candidates", None)
                if candidates:
                    finish = candidates[0].finish_reason
                    if finish == "MAX_TOKENS":
                        break
                    if finish != "STOP":
                        return "", ""
                text = (result.text or "").strip()
                if text:
                    return text, candidate
                break
    except Exception as exc:
        LOG.warning("Gemini reasoning failed (%s)", type(exc).__name__)

    # A generic text model cannot replace a requested web-grounded answer.
    if search:
        return "", ""
    try:
        async with asyncio.timeout(BACKUP_SECONDS):
            return await _backup(prompt, instruction, jpeg_bytes)
    except TimeoutError:
        LOG.warning("Reasoning backup deadline reached")
        return "", ""
