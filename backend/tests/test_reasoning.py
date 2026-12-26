"""All reasoning transports run against synthetic, offline fixtures."""

import asyncio
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import httpx
from google.genai import types

import reasoning


class ReasonTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.generate = AsyncMock(return_value=NS(text=" 42 "))
        self.client = NS(aio=NS(models=NS(generate_content=self.generate)))
        self.enterContext(
            patch.dict(os.environ, GROQ_API_KEY="fake-g", OPENROUTER_API_KEY="fake-o")
        )
        self.post = self.enterContext(
            patch.object(httpx.AsyncClient, "post", new_callable=AsyncMock)
        )

    async def ask(self, **kwargs):
        return await reasoning.reason(
            self.client,
            "private question",
            model="candidate",
            instruction="solve",
            **kwargs,
        )

    @staticmethod
    def complete(text="42", finish="stop"):
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": finish, "message": {"content": text}}]},
        )

    async def test_text_returns_short_answer_no_tools(self):
        self.assertEqual(await self.ask(depth="high"), ("42", "candidate"))
        args = self.generate.await_args.kwargs
        self.assertEqual(args["contents"], "private question")
        self.assertEqual(args["config"].system_instruction, "solve")
        self.assertEqual(
            args["config"].thinking_config.thinking_level, types.ThinkingLevel.HIGH
        )
        self.assertFalse(args["config"].tools)
        self.post.assert_not_awaited()

    async def test_image_and_search_only_when_explicit(self):
        self.assertEqual(
            await self.ask(jpeg_bytes=b"image", search=True), ("42", "candidate")
        )
        args = self.generate.await_args.kwargs
        self.assertEqual(args["contents"][0].inline_data.data, b"image")
        self.assertEqual(args["contents"][1], "private question")
        self.assertIsNotNone(args["config"].tools[0].google_search)
        self.generate.side_effect = TimeoutError
        self.assertEqual(await self.ask(search=True), ("", ""))
        self.post.assert_not_awaited()

    async def test_unavailable_model_uses_compatible_gemini(self):
        missing = RuntimeError("missing candidate")
        missing.code = 404
        self.generate.side_effect = [missing, NS(text="result")]
        self.assertEqual(
            await self.ask(), ("result", reasoning.STRATEGIC_FALLBACK_MODELS[0])
        )
        self.post.assert_not_awaited()

    async def test_text_fallback_redacts_failures_and_omits_tools(self):
        self.generate.side_effect = RuntimeError("private question fake-g")
        self.post.return_value = self.complete()
        with self.assertLogs(reasoning.LOG, level="WARNING") as logs:
            self.assertEqual(await self.ask(), ("42", "openai/gpt-oss-20b"))
        self.assertNotIn("private question", str(logs.output))
        self.assertNotIn("fake-g", str(logs.output))
        self.assertEqual(self.generate.await_count, 1)
        args = self.post.await_args.kwargs
        self.assertEqual(args["json"]["model"], "openai/gpt-oss-20b")
        self.assertNotIn("tools", args["json"])
        self.assertEqual(args["headers"]["Authorization"], "Bearer fake-g")

    async def test_image_fallback_only_uses_free_vision_provider(self):
        self.generate.return_value = NS(text=None)
        self.post.return_value = self.complete()
        with patch.dict(os.environ, OPENROUTER_MODEL="not-a-free-model"):
            self.assertEqual(
                await self.ask(jpeg_bytes=b"abc"), ("42", "openrouter/free")
            )
        self.post.assert_awaited_once()
        args = self.post.await_args.kwargs
        self.assertEqual(args["headers"]["Authorization"], "Bearer fake-o")
        self.assertEqual(args["json"]["model"], "openrouter/free")
        content = args["json"]["messages"][-1]["content"]
        self.assertEqual(content[1]["image_url"]["url"], "data:image/jpeg;base64,YWJj")

    async def test_do_not_use_truncated_model_output(self):
        self.generate.return_value = NS(
            text="incomplete", candidates=[NS(finish_reason="MAX_TOKENS")]
        )
        self.post.side_effect = [
            self.complete("truncated", "length"),
            self.complete("invalid", "tool_calls"),
        ]
        self.assertEqual(await self.ask(), ("", ""))

    async def test_no_fallback_after_safety_block(self):
        self.generate.return_value = NS(
            text=None, candidates=[NS(finish_reason="SAFETY")]
        )
        self.assertEqual(await self.ask(), ("", ""))
        self.post.assert_not_awaited()

    async def test_no_backup_keys(self):
        self.generate.return_value = NS(text="")
        with patch.dict(os.environ, GROQ_API_KEY="", OPENROUTER_API_KEY=""):
            self.assertEqual(await self.ask(), ("", ""))
        self.post.assert_not_awaited()

    async def test_fallback_timeout_budget_shared_between_backups(self):
        self.generate.return_value = NS(text="")
        cancelled = asyncio.Event()

        async def slow(*args, **kwargs):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        self.post.side_effect = slow
        with patch.object(reasoning, "BACKUP_SECONDS", 0.1):
            self.assertEqual(await asyncio.wait_for(self.ask(), timeout=1), ("", ""))
        self.assertTrue(cancelled.is_set())
        self.post.assert_awaited_once()

    async def test_cancellation_never_starts_fallback(self):
        started = asyncio.Event()

        async def slow(**kwargs):
            started.set()
            await asyncio.Event().wait()

        self.generate.side_effect = slow
        turn = asyncio.create_task(self.ask())
        await asyncio.wait_for(started.wait(), 1)
        turn.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await turn
        self.post.assert_not_awaited()
