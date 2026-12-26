"""Offline provider transport regressions. Requests never leave MockTransport."""

import asyncio
import json
import os
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from groq_brain import GroqFastBrain, OpenRouterFastBrain


def tool(name, **args):
    return {
        "type": "function",
        "function": {"name": name, "arguments": json.dumps({"thought": "Showing the answer", **args})},
    }


def completion(*tools, reason="tool_calls", text="", **extra):
    return {
        "choices": [
            {"finish_reason": reason, "message": {"content": text, "tool_calls": list(tools), **extra}}
        ]
    }


class FastTransport(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))

    def provider(self, cls=GroqFastBrain, **kwargs):
        client = cls(api_key="offline", **kwargs)
        self.addAsyncCleanup(client.close)
        return client

    async def test_real_request_shape_uses_warm_client_and_one_post_per_turn(self):
        sent = []

        def handle(request):
            sent.append((request.url.host, json.loads(request.content)))
            return httpx.Response(200, json=completion(tool("open_app", app_name="Settings")))

        live_class = httpx.AsyncClient

        def create(**kwargs):
            return live_class(transport=httpx.MockTransport(handle), **kwargs)

        for cls, host in [(GroqFastBrain, "api.groq.com"), (OpenRouterFastBrain, "openrouter.ai")]:
            client = self.provider(cls, model="example-vision" if cls is GroqFastBrain else None)
            self.assertTrue(client.supports_vision)

            with patch("httpx.AsyncClient", side_effect=create) as factory:
                for _ in range(2):
                    result = await client.decide("Open Settings", jpeg_bytes=b"ab")
                    self.assertTrue(result["ok"])
                    self.assertEqual(result["tool_calls"][0][1]["app_name"], "Settings")
                self.assertEqual(factory.call_count, 1)
                self.assertGreaterEqual(factory.call_args.kwargs["limits"].keepalive_expiry, 20)
            self.assertEqual([s[0] for s in sent[-2:]], [host, host])
            self.assertEqual(
                sent[-1][1]["messages"][-1]["content"][1]["image_url"]["url"], "data:image/jpeg;base64,YWI="
            )
        self.assertEqual(len(sent), 4)

    async def test_one_wall_clock_timeout_cancels_stalled_provider(self):
        client = self.provider(timeout=0.04)
        stopped = asyncio.Event()

        async def stall(_):
            try:
                await asyncio.sleep(0.4)
                return 200, completion(tool("open_app", app_name="Settings"))
            finally:
                stopped.set()

        client._post_json = stall
        with self.assertLogs("skydive.groq", level="WARNING"):
            result = await client.decide("Open Settings", jpeg_bytes=None)
        self.assertFalse(result["ok"])
        self.assertTrue(stopped.is_set())
        self.assertLess(result["elapsed_ms"], 300)
        self.assertTrue(client.is_cooling_down)

    async def test_aborted_or_superseded_turn_never_dispatches(self):
        client = self.provider()
        running = asyncio.Event()

        async def run(payload):
            if payload["messages"][-1]["content"] == "prior":
                running.set()
                await asyncio.sleep(0.2)
                return 200, completion(tool("open_app", app_name="Settings"))
            return 200, completion(tool("show_message", text="Updated goal"))

        client._post_json = run
        prior = asyncio.create_task(client.decide("prior", jpeg_bytes=None))
        await asyncio.wait_for(running.wait(), 1)
        second = await client.decide("latest", jpeg_bytes=None)
        self.assertEqual(second["tool_calls"][0][0], "show_message")
        with self.assertRaises(asyncio.CancelledError):
            await prior
        self.assertFalse(client.is_cooling_down)

    async def test_never_execute_partial_invalid_or_ambiguous_batches(self):
        good = tool("open_app", app_name="Settings")
        broken = {"function": {"name": "type_text", "arguments": "{"}}
        click = {"expected_change": "Focused", "target_description": "Editor"}
        for body in [
            completion(good, reason="length"),
            completion(good, reason="content_filter"),
            completion(reason="stop"),
            completion(good, broken),
            completion(tool("click_at", x=800, **click)),
            completion(tool("click_at", element_id=0, **click)),
            completion(tool("click_at", x=200, y=300, double_click="false", **click)),
            completion(tool("click_at", x=200, y=float("inf"), **click)),
            completion(tool("type_text", text="Hello", press_enter="false", **click)),
            completion(tool("unknown")),
            completion(good, good, good, good),
            completion(tool("ask_confirmation", action_summary="Approve"), good),
            completion(tool("analyze_and_strategize", goal="Choose the app first"), good),
            completion(tool("press_hotkey", keys="Ctrl+V", count=10000)),
            completion(tool("press_hotkey", keys="Enter", hold_ms=-1)),
            completion(tool("show_message", text="Hi") | {"id": "call1"}, good | {"id": "call1"}),
            completion(good, error={"message": "error"}) | {"error": {"message": "error"}},
            completion(reason="stop", text='<function=open_app>{"app_name":"Settings"}</function>'),
            {"choices": [None]},
            {"choices": [{"message": "invalid"}]},
            [42],
        ]:
            with self.subTest(body=body):
                client = self.provider()
                client._post_json = AsyncMock(return_value=(200, body))
                with self.assertLogs("skydive.groq", level="WARNING"):
                    result = await client.decide("test", jpeg_bytes=None)
                self.assertFalse(result["ok"])
                self.assertNotIn("tool_calls", result)

    async def test_text_and_strategy_responses_preserve_intent_and_hide_reasoning(self):
        client = self.provider()
        client._post_json = AsyncMock(
            side_effect=[
                (200, completion(tool("analyze_and_strategize", goal="Compare routes", depth="high"))),
                (200, completion(text="42", reason="stop", reasoning="hidden")),
                (
                    200,
                    completion(
                        tool(
                            "type_text",
                            text="Line 1\nLine 2",
                            target_description="Editor",
                            expected_change="Two lines",
                        )
                    ),
                ),
            ]
        )
        strategy = await client.decide("compare", jpeg_bytes=None)
        self.assertFalse(strategy["tool_calls"][0][1]["search_web"])
        answer = await client.decide("answer", jpeg_bytes=None)
        self.assertEqual(answer["text"], "42")
        self.assertNotIn("hidden", str(answer))
        typing = await client.decide("type this", jpeg_bytes=None)
        self.assertEqual(typing["tool_calls"][0][1]["text"], "Line 1\nLine 2")

    async def test_retry_after_honored_without_sleep_or_credential_leaks(self):
        client = self.provider(OpenRouterFastBrain)
        seen = []

        def handler(request):
            seen.append(request.url.host)
            return httpx.Response(
                429, headers={"retry-after": "15"}, json={"error": {"message": "private-note"}}
            )

        client._async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with self.assertLogs("skydive.groq", level="INFO") as log:
            first = await client.decide("A", jpeg_bytes=None)
            second = await client.decide("B", jpeg_bytes=None)
        self.assertTrue(first["rate_limited"])
        self.assertFalse(second["ok"])
        self.assertNotIn("private-note", str(log.output) + str(first))
        self.assertEqual(seen, ["openrouter.ai"])
        self.assertTrue(client.is_cooling_down)

    async def test_connection_failure_does_not_replay_or_expose_backend_message(self):
        client = self.provider()
        client._post_json = AsyncMock(side_effect=httpx.ReadError("private-note"))
        with self.assertLogs("skydive.groq", level="WARNING") as log:
            result = await client.decide("A", jpeg_bytes=None)
        self.assertNotIn("private-note", str(log.output) + str(result))
        self.assertEqual(client._post_json.await_count, 1)
        self.assertFalse(result["ok"])
        self.assertTrue(client.is_cooling_down)

    async def test_closing_transport_cancels_inflight_turn(self):
        client = self.provider()
        started = asyncio.Event()

        async def request(_):
            started.set()
            await asyncio.sleep(0.2)
            return 200, completion(tool("open_app", app_name="Settings"))

        client._post_json = request
        task = asyncio.create_task(client.decide("test", jpeg_bytes=None))
        await asyncio.wait_for(started.wait(), 1)
        await client.close()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse((await client.decide("after", jpeg_bytes=None))["ok"])

    async def test_missing_retry_after_does_not_lock_out_new_requests(self):
        client = self.provider()
        client._post_json = AsyncMock(side_effect=[(429, {}), (200, completion(reason="stop", text="Ready"))])
        with self.assertLogs("skydive.groq", level="WARNING"):
            first = await client.decide("first", jpeg_bytes=None)
        second = await client.decide("second", jpeg_bytes=None)
        self.assertTrue(first["rate_limited"])
        self.assertEqual(second["text"], "Ready")

    async def test_cancelled_transport_cannot_return_a_late_success_after_deadline(self):
        client = self.provider(timeout=0.02)

        async def slow(_):
            try:
                await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                return 200, completion(tool("press_hotkey", keys="Enter"))

        client._post_json = slow
        with self.assertLogs("skydive.groq", level="WARNING"):
            result = await client.decide("test", jpeg_bytes=None)
        self.assertFalse(result["ok"])
        self.assertNotIn("tool_calls", result)

    async def test_old_request_cancel_race_cannot_mark_new_request_as_a_failure(self):
        client = self.provider()
        started = asyncio.Event()

        async def run(payload):
            if payload["messages"][-1]["content"] == "prior":
                started.set()
                try:
                    await asyncio.sleep(0.5)
                except asyncio.CancelledError:
                    raise httpx.ReadError("cancelled during TLS read") from None
            return 200, completion(tool("show_message", text="OK"))

        client._post_json = run
        prior = asyncio.create_task(client.decide("prior", jpeg_bytes=None))
        await asyncio.wait_for(started.wait(), 1)
        latest = await client.decide("latest", jpeg_bytes=None)
        with self.assertRaises(asyncio.CancelledError):
            await prior
        self.assertTrue(latest["ok"])
        self.assertFalse(client.is_cooling_down)

    async def test_if_agent_message_includes_both_id_and_pixels_use_id_only(self):
        client = self.provider()
        client._post_json = AsyncMock(
            return_value=(
                200,
                completion(
                    tool(
                        "click_at",
                        element_id=5,
                        x=92,
                        y=90,
                        expected_change="focused",
                        target_description="search bar",
                    )
                ),
            )
        )
        result = await client.decide("select search", jpeg_bytes=None, ui_summary='[5] text "Search"')
        self.assertNotIn("x", result["tool_calls"][0][1])
        self.assertNotIn("y", result["tool_calls"][0][1])
        self.assertEqual(result["tool_calls"][0][1]["element_id"], 5)

    async def test_poisoned_late_response_after_user_interrupt_is_not_actionable(self):
        client = self.provider()
        started = asyncio.Event()

        async def run(_):
            started.set()
            try:
                await asyncio.sleep(0.3)
            except asyncio.CancelledError:
                return 200, completion(tool("open_app", app_name="Settings"))

        client._post_json = run
        pending = asyncio.create_task(client.decide("launch", jpeg_bytes=None))
        await asyncio.wait_for(started.wait(), 1)
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending
        self.assertFalse(client.is_cooling_down)

    async def test_groq_oss_uses_accessibility_ids_without_sending_image_data(self):
        for model in [None, "meta-llama/llama-4-scout-17b-16e-instruct", "openai/gpt-oss-20b"]:
            client = self.provider(model=model)
            self.assertFalse(client.supports_vision)
            self.assertEqual(client.model, "openai/gpt-oss-20b")
            click = tool("click_at", element_id=2, target_description="Blue", expected_change="Selected")
            client._post_json = AsyncMock(return_value=(200, completion(click)))
            result = await client.decide("Choose blue", jpeg_bytes=b"ab", ui_summary='[2] button "Blue"')
            self.assertTrue(result["ok"])
            payload = client._post_json.await_args.args[0]
            self.assertEqual(payload["reasoning_effort"], "low")
            self.assertFalse(payload["include_reasoning"])
            self.assertIsInstance(payload["messages"][-1]["content"], str)
            self.assertIn('[2] button "Blue"', payload["messages"][-1]["content"])
            self.assertNotIn("image_url", json.dumps(payload))
            schema = {tool["function"]["name"]: tool["function"]["parameters"] for tool in payload["tools"]}
            self.assertIn("element_id", schema["click_at"]["required"])
            self.assertNotIn("drag_at", schema)

    async def test_groq_oss_cannot_guess_targets_outside_the_supplied_summary(self):
        client = self.provider()
        for target in [{"element_id": 99}, {"x": 2, "y": 50}]:
            click = tool("click_at", target_description="Blue", expected_change="Selected", **target)
            client._post_json = AsyncMock(return_value=(200, completion(click)))
            with self.assertLogs("skydive.groq", level="WARNING"):
                result = await client.decide("Choose blue", jpeg_bytes=None, ui_summary='[2] button "Blue"')
            self.assertFalse(result["ok"])
