"""Provider selection and late-result handling with a synthetic desktop only."""

import asyncio
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image, ImageDraw

from capture_portal import LiveFrame, encode_jpeg, frame_fingerprint
from gemini_live_brain import GeminiLiveBrain
from groq_brain import DEFAULT_GROQ_MODEL
from main import OverlayBridge


def decision(*tools, text=""):
    return {"ok": True, "text": text, "tool_calls": list(tools), "elapsed_ms": 10.0}


class DispatchTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.messages = []

        async def send(raw):
            payload = json.loads(raw)
            self.messages.extend(payload if isinstance(payload, list) else [payload])

        self.brain = brain = GeminiLiveBrain(
            OverlayBridge(SimpleNamespace(send=send)),
            api_key="test",
            groq_api_key="test",
            openrouter_api_key="test",
            enable_voice=False,
            memory_path=Path(tmp.name) / "lessons.db",
        )
        self.addAsyncCleanup(brain.shutdown)
        brain.groq.model = DEFAULT_GROQ_MODEL
        self.live = brain._session = SimpleNamespace(
            send_realtime_input=AsyncMock(), send_client_content=AsyncMock()
        )
        self.groq = brain.groq.decide = AsyncMock(
            return_value=decision(text="Available")
        )
        self.router = brain.openrouter.decide = AsyncMock(
            return_value=decision(text="Available")
        )
        self.execute = brain._execute_tool = AsyncMock(return_value={"ok": True})
        self.reason = self.enterContext(
            patch(
                "gemini_live_brain.reason",
                AsyncMock(return_value=("", "")),
            )
        )
        image = Image.new("RGB", (640, 360), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((240, 145, 400, 215), fill="red")
        draw.rectangle((240, 70, 400, 110), outline="gray")
        jpeg, size = encode_jpeg(image)
        target = dict(
            id=1,
            role="button",
            name="Continue",
            norm_center=[500, 500],
            clickable=True,
            enabled=True,
            rect=[240, 145, 160, 70],
        )
        field = dict(
            id=2,
            role="text",
            name="Input",
            norm_center=[500, 250],
            clickable=True,
            enabled=True,
            editable=True,
            rect=[240, 70, 160, 40],
        )
        state = dict(
            ok=True, pid=123, app="Example", window="Form", nodes=[target, field]
        )
        self.frame = LiveFrame(
            jpeg,
            size,
            image.size,
            state,
            '[1] button "Continue" (500,500)\n[2] text "Input" (500,250)',
            frame_fingerprint(image),
            time.monotonic(),
            [target, field],
        )
        brain._ensure_capture = AsyncMock(return_value=True)
        brain.capture = SimpleNamespace(
            is_ready=True,
            latest_state=state,
            latest_image=image,
            latest_som={1: target, 2: field},
            access=SimpleNamespace(generation=1),
            pull_live_frame=AsyncMock(return_value=self.frame),
            refresh_tree=AsyncMock(return_value=state),
            close=AsyncMock(),
        )

    def assert_no_live_retry(self):
        self.live.send_realtime_input.assert_not_awaited()
        self.live.send_client_content.assert_not_awaited()
        self.reason.assert_not_awaited()

    async def test_simple_launch_uses_model_without_screen(self):
        self.groq.return_value = decision(("open_app", {"app_name": "Example Notes"}))
        await self.brain.submit_text_prompt("Open Example Notes")
        self.brain._ensure_capture.assert_not_awaited()
        self.brain.capture.pull_live_frame.assert_not_awaited()
        self.groq.assert_awaited_once()
        self.assertIsNone(self.groq.await_args.kwargs.get("jpeg_bytes"))
        self.assertFalse(self.groq.await_args.kwargs.get("ui_summary"))
        self.execute.assert_awaited_once_with("open_app", {"app_name": "Example Notes"})
        self.router.assert_not_awaited()
        self.assert_no_live_retry()

    async def test_protected_window_never_reaches_providers(self):
        self.frame.state["protected"] = True
        await self.brain.submit_text_prompt("Highlight the red button")
        self.brain.capture.pull_live_frame.assert_awaited_once()
        self.execute.assert_not_awaited()
        self.groq.assert_not_awaited()
        self.router.assert_not_awaited()
        self.assert_no_live_retry()

    async def test_live_connection_does_not_hide_sibling_fallback(self):
        providers = Mock()
        providers.attach_mock(self.groq, "groq")
        providers.attach_mock(self.router, "router")
        self.groq.return_value = {"ok": False, "error": "rate limited"}
        await self.brain.submit_text_prompt("Click Continue")
        self.assertEqual([c[0] for c in providers.mock_calls], ["groq", "router"])
        self.assert_no_live_retry()

    async def test_gemini_receives_one_request_when_both_providers_fail(self):
        providers = Mock()
        providers.attach_mock(self.groq, "groq")
        providers.attach_mock(self.router, "router")
        providers.attach_mock(self.live.send_realtime_input, "gemini")
        self.groq.return_value = {"ok": False, "error": "rate limited"}
        self.router.return_value = {"ok": False, "error": "timeout"}
        await self.brain.submit_text_prompt("Click Continue")
        requests = [
            c[0]
            for c in providers.mock_calls
            if c[0] != "gemini" or c.kwargs.get("text") == "Click Continue"
        ]
        self.assertEqual(requests, ["groq", "router", "gemini"])
        self.execute.assert_not_awaited()

    async def test_primary_cooldown_uses_available_sibling(self):
        self.brain.groq._cooldown_until = time.monotonic() + 60
        await self.brain.submit_text_prompt("Click Continue")
        self.groq.assert_not_awaited()
        self.router.assert_awaited_once()
        self.assert_no_live_retry()

    async def test_short_answer_is_visible(self):
        self.groq.return_value = decision(text="42")
        await self.brain.submit_text_prompt("What is six times seven?")
        self.groq.assert_awaited_once()
        self.assertIn(
            "42", [m["text"] for m in self.messages if m["type"] == "draw_text"]
        )

    async def test_visual_task_prefers_provider_with_vision(self):
        self.router.return_value = decision(
            (
                "draw_annotation",
                {"shape": "highlight", "points": [[375, 400], [625, 600]]},
            )
        )
        await self.brain.submit_text_prompt("Highlight the red button")
        self.groq.assert_not_awaited()
        self.router.assert_awaited_once()
        self.assertEqual(
            self.router.await_args.kwargs["jpeg_bytes"], self.frame.jpeg_bytes
        )
        self.execute.assert_awaited_once()
        self.assertEqual(self.execute.await_args.args[0], "draw_annotation")
        self.assert_no_live_retry()

    async def test_partial_write_aborts_batch_without_success_or_retry(self):
        self.groq.return_value = decision(
            ("click_at", {"element_id": 2, "target_description": "Input"}),
            ("type_text", {"text": "hello", "press_enter": False}),
            ("press_hotkey", {"keys": "Enter"}),
        )
        self.execute.side_effect = [
            {"ok": True},
            {"ok": False, "error": "Focus changed", "characters_typed": 2},
        ]
        await self.brain.submit_text_prompt(
            'Click the input and type "hello" and press Enter'
        )
        self.assertEqual(
            [call.args[0] for call in self.execute.await_args_list],
            ["click_at", "type_text"],
        )
        self.groq.assert_awaited_once()
        self.router.assert_not_awaited()
        self.assert_no_live_retry()
        states = [m for m in self.messages if m["type"] == "set_pill_state"]
        self.assertTrue(states)
        for state in states:
            self.assertNotEqual(state["status"], "done")
            self.assertNotIn("done", state["statusText"].casefold())

    async def test_late_decision_cannot_click_reused_element_number(self):
        async def late_response(*args, **kwargs):
            capture = self.brain.capture
            capture.access.generation += 1
            replacement = {**capture.latest_som[1], "name": "Delete"}
            capture.latest_som = {1: replacement}
            capture.latest_state = dict(
                pid=456, app="Files", window="Delete", nodes=[replacement]
            )
            return decision(
                ("click_at", {"element_id": 1, "target_description": "Continue"})
            )

        self.groq.side_effect = late_response
        await self.brain.submit_text_prompt("Click Continue")
        self.groq.assert_awaited_once()
        self.execute.assert_not_awaited()
        self.router.assert_not_awaited()
        self.assert_no_live_retry()

    async def test_superseded_request_cannot_execute_delayed_action(self):
        waiting = asyncio.Event()

        async def decide(prompt, **kwargs):
            if prompt == "Click Continue":
                waiting.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    # A late provider response can race cancellation.
                    return decision(("click_at", {"element_id": 1}))
            return decision(("click_at", {"element_id": 2}))

        self.groq.side_effect = decide
        self.brain.schedule_prompt("Click Continue")
        await asyncio.wait_for(waiting.wait(), 1)
        self.brain.schedule_prompt("Click Input")
        await asyncio.wait_for(self.brain._groq_task, 1)
        self.execute.assert_awaited_once()
        self.assertEqual(self.execute.await_args.args[1]["element_id"], 2)
        self.router.assert_not_awaited()
        self.assert_no_live_retry()
