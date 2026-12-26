import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from command_policy import Command, safe_focus, is_stop
from gemini_live_brain import GeminiLiveBrain
from main import OverlayBridge


def editor(count=0):
    return dict(
        pid=12,
        app="Editor",
        window="Notes",
        nodes=[
            dict(
                enabled=True,
                editable=True,
                focused=True,
                name="Body",
                role="text",
                focus_id="/body",
                character_count=count,
                caret_offset=count,
                selected_length=0,
                rect=[1, 1, 300, 100],
            )
        ],
    )


class PermissionTests(unittest.TestCase):
    def test_no_implicit_typing(self):
        for text in (
            "search for dogs",
            "how do I type this?",
            "don't type that",
            "open Calculator",
            'explain "type hello"',
            "type faster",
            "Sky stop typing",
            "write me a song",
            "solve this",
            "a type of cat",
            "do not click it and type this",
        ):
            with self.subTest(text=text):
                self.assertFalse(Command.parse(text).may_type)
        self.assertTrue(is_stop("Sky, stop!"))
        self.assertFalse(is_stop("type stop"))

    def test_literal_and_enter(self):
        command = Command.parse('Sky, please type "Xx  42!" and press Enter')
        self.assertTrue(command.may_type)
        self.assertEqual(command.literal, "Xx  42!")
        self.assertTrue(command.enter)
        self.assertFalse(command.allow_write("different", True))
        self.assertTrue(command.allow_write("Xx  42!", True))
        self.assertFalse(Command.parse('type "hello and press enter"').enter)
        self.assertTrue(Command.parse("solve this and type the answer").may_type)
        self.assertIsNone(Command.parse("type the answer").literal)

    def test_editable_required(self):
        state = editor()
        self.assertTrue(safe_focus(state))
        self.assertFalse(safe_focus({**state, "protected": True}))
        for key, val in (
            ("editable", False),
            ("focused", False),
            ("enabled", False),
            ("role", "terminal"),
            ("role", "password text"),
        ):
            self.assertFalse(
                safe_focus({**state, "nodes": [{**state["nodes"][0], key: val}]})
            )


class CommandTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.send = AsyncMock()
        b = self.brain = GeminiLiveBrain(
            OverlayBridge(NS(send=self.send)),
            api_key="test",
            groq_api_key="test",
            openrouter_api_key="",
            enable_voice=False,
            memory_path=Path(tmp.name) / "db",
        )
        self.addAsyncCleanup(b.shutdown)
        b.capture.refresh_tree = AsyncMock(return_value=editor())
        b.input.type_text = AsyncMock(return_value={"ok": True, "characters_typed": 5})
        b.input.press_hotkey = AsyncMock(return_value={"ok": True})
        b._ensure_capture = AsyncMock(return_value=True)
        b.groq.decide = AsyncMock(side_effect=AssertionError("unexpected network"))
        b.capture.pull_live_frame = AsyncMock(
            side_effect=AssertionError("unexpected screen upload")
        )

    async def test_literal_immediate_no_model_no_duplicate(self):
        b = self.brain
        await b.submit_text_prompt('type "Ab c!"')
        b.input.type_text.assert_awaited_once_with("Ab c!", press_enter=False)
        b.groq.decide.assert_not_awaited()
        b.capture.pull_live_frame.assert_not_awaited()
        self.assertFalse((await b._execute_tool("type_text", {"text": "Ab c!"}))["ok"])
        b.input.type_text.assert_awaited_once()
        b.capture.refresh_tree.side_effect = [editor(), editor(5)]
        await b.submit_text_prompt("type hello and press enter")
        b.input.type_text.assert_awaited_with("hello", press_enter=False)
        b.input.press_hotkey.assert_awaited_once_with(
            "Enter", count=1, hold_ms=0, action="tap"
        )

    async def test_denied_without_typed_intent(self):
        b = self.brain
        for keys in (
            "a",
            "Shift+A",
            "Ctrl+V",
            "Ctrl+Shift+V",
            "Shift+Insert",
            "Enter",
            "KP1",
        ):
            self.assertFalse(
                (await b._execute_tool("press_hotkey", {"keys": keys}))["ok"], keys
            )
        b.input.press_hotkey.assert_not_awaited()
        self.assertFalse((await b._execute_tool("type_text", {"text": "a"}))["ok"])
        b.input.type_text.assert_not_awaited()
        self.assertTrue(
            (await b._execute_tool("press_hotkey", {"keys": "Ctrl+L"}))["ok"]
        )

    async def test_untrusted_focus_observe_and_stop(self):
        b = self.brain
        b.capture.refresh_tree.return_value = None
        await b.submit_text_prompt("type hello")
        b.capture.refresh_tree.return_value = editor()
        b.enable_control = False
        await b.submit_text_prompt("type hello")
        b.input.type_text.assert_not_awaited()
        b.enable_control = True
        await b.emergency_stop()
        self.assertFalse((await b._execute_tool("type_text", {"text": "hello"}))["ok"])

    async def test_no_retry_on_partial_write(self):
        b = self.brain
        b.input.type_text.side_effect = ConnectionError()
        await b.submit_text_prompt("type hello")
        b.input.type_text.assert_awaited_once()
        self.assertFalse((await b._execute_tool("type_text", {"text": "hello"}))["ok"])

    async def test_stop_while_typing(self):
        b = self.brain
        started = asyncio.Event()

        async def blocked(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()

        b.input.type_text.side_effect = blocked
        b.schedule_prompt("type hello")
        await asyncio.wait_for(started.wait(), 1)
        task = b._groq_task
        await asyncio.wait_for(b.emergency_stop(), 0.3)
        self.assertTrue(task.done())
        b.input.type_text.assert_awaited_once()

    async def test_problem_no_screen_no_typing(self):
        b = self.brain
        with patch(
            "gemini_live_brain.reason", AsyncMock(return_value=("42", "test"))
        ) as route:
            await b.submit_text_prompt("Solve 2x + 5 = 89 for x")
            route.assert_awaited_once()
            self.assertIsNone(route.await_args.kwargs.get("jpeg_bytes"))
        b._ensure_capture.assert_not_awaited()
        b.input.type_text.assert_not_awaited()
        self.assertIn("42", str(self.send.await_args_list))

    async def test_voice_boundary_types_only_once(self):
        b = self.brain
        b._mic_muted = False
        from google.genai import types

        def chunk(text, finished=False):
            return types.LiveServerContent(
                input_transcription=types.Transcription(text=text, finished=finished)
            )

        await b._accept_transcript(chunk('Sky, type "Ab'))
        self.assertIsNone(b._groq_task)
        await b._accept_transcript(chunk(' c!"', True))
        await b._accept_transcript(types.LiveServerContent(turn_complete=True))
        await b._groq_task
        b.input.type_text.assert_awaited_once_with("Ab c!", press_enter=False)
        b.groq.decide.assert_not_awaited()

    async def test_stopped_voice_does_not_reuse_old_grant(self):
        b = self.brain
        b._mic_muted = False
        b._begin_command('type "hello"')
        await b._accept_transcript(
            NS(input_transcription=NS(text="Sky, stop!"), turn_complete=False)
        )
        self.assertIsNone(b._groq_task)
        self.assertFalse((await b._execute_tool("type_text", {"text": "hello"}))["ok"])
        b.input.type_text.assert_not_awaited()

    async def test_enter_cannot_follow_failed_write(self):
        b = self.brain
        b._begin_command("type hello and press enter")
        b.input.type_text.return_value = {"ok": False, "characters_typed": 2}
        result = await b._execute_tool("type_text", {"text": "hello"})
        self.assertFalse(result["ok"])
        self.assertFalse(
            (await b._execute_tool("press_hotkey", {"keys": "Enter"}))["ok"]
        )
        b.input.press_hotkey.assert_not_awaited()

    async def test_muted_voice_cannot_send_input(self):
        b = self.brain
        await b._accept_transcript(
            NS(input_transcription=NS(text="type a", finished=True), turn_complete=True)
        )
        self.assertIsNone(b._groq_task)
        b.input.type_text.assert_not_awaited()

    async def test_single_printable_key_has_no_hold_or_repeat(self):
        b = self.brain
        b._begin_command("press A")
        call = {"keys": "A", "count": 15, "action": "hold"}
        self.assertTrue((await b._execute_tool("press_hotkey", call))["ok"])
        self.assertFalse((await b._execute_tool("press_hotkey", call))["ok"])
        b.input.press_hotkey.assert_awaited_once_with(
            "A", count=1, hold_ms=0, action="tap"
        )

    async def test_approved_confirmation_does_not_block_overlay_input(self):
        b = self.brain
        ready = asyncio.Event()

        async def user_task(text):
            ready.set()
            self.approved = await b.bridge.confirm("Approve", text, timeout=1)

        b.submit_text_prompt = user_task
        b.schedule_prompt("test")
        await asyncio.wait_for(ready.wait(), 1)
        token, fut = b.bridge._pending_confirm
        fut.set_result(True)
        await b._groq_task
        self.assertTrue(self.approved)

    async def test_no_false_success_or_enter_when_app_ignores_input(self):
        b = self.brain
        await b.submit_text_prompt("Sky, type hello and press Enter")
        b.input.type_text.assert_awaited_once_with("hello", press_enter=False)
        b.input.press_hotkey.assert_not_awaited()
        self.assertFalse(b._write_complete)
        self.assertIn("unconfirmed", str(self.send.await_args_list))
        self.assertNotIn('"done"', str(self.send.await_args_list))

    async def test_user_literal_wins_and_unrequested_enter_dropped(self):
        b = self.brain
        b._begin_command('Click the box and type "hello"')
        b.capture.refresh_tree.side_effect = [editor(), editor(5)]
        outcome = await b._execute_tool(
            "type_text", dict(text="Hello.", press_enter=True)
        )
        self.assertTrue(outcome["verified"])
        b.input.type_text.assert_awaited_once_with("hello", press_enter=False)
        b.input.press_hotkey.assert_not_awaited()

    async def test_silent_transcription_and_status(self):
        from google.genai import types

        b = self.brain
        b._mic_muted = False
        await b._accept_transcript(
            types.LiveServerContent(
                input_transcription=types.Transcription(
                    text="private speech", finished=False
                )
            )
        )
        self.assertNotIn("private speech", str(self.send.await_args_list))
        for name in ("Groq", "Grok", "Gemini Live", "OpenRouter"):
            self.assertNotIn(
                name, b.bridge.pill_payload("thinking", name)["statusText"]
            )

    async def test_display_literal_is_not_keyboard_input(self):
        b = self.brain
        await b.submit_text_prompt('Sky, show "Hello" in big letters on screen')
        payload = str(self.send.await_args_list)
        self.assertIn("Hello", payload)
        self.assertIn("caption", payload)
        self.assertIn("76", payload)
        b.input.type_text.assert_not_awaited()
        b.groq.decide.assert_not_awaited()

    async def test_local_screenshot_preview_never_sent_to_models(self):
        b = self.brain
        b.capture.capture_screenshot = AsyncMock(return_value=(b"pixels", {}))
        b.preview.show = AsyncMock(return_value=True)
        await b.submit_text_prompt("Sky, take a screenshot and show it to me")
        b.preview.show.assert_awaited_once_with(b"pixels")
        b.capture.capture_screenshot.assert_awaited_once_with(
            save_file=True, ruler=False
        )
        b.groq.decide.assert_not_awaited()
        b.capture.pull_live_frame.assert_not_awaited()
        b.input.type_text.assert_not_awaited()

    async def test_strategy_tool_reaches_solver_and_does_not_type(self):
        with patch(
            "gemini_live_brain.reason", AsyncMock(return_value=("42", "test"))
        ) as solve:
            result = await self.brain._execute_tool(
                "analyze_and_strategize", {"goal": "check 6 times 7"}
            )
            self.assertEqual(result["plan"], "42")
            solve.assert_awaited_once()
        self.brain.input.type_text.assert_not_awaited()

    async def test_type_solved_answer_once_in_same_field(self):
        b = self.brain
        b.input.type_text.return_value = {"ok": True, "characters_typed": 2}
        b.capture.refresh_tree.side_effect = [editor(), editor(), editor(2)]
        with patch("gemini_live_brain.reason", AsyncMock(return_value=("42", "test"))):
            await b.submit_text_prompt("Solve 2x = 84 and type the answer")
        b.input.type_text.assert_awaited_once_with("42", press_enter=False)
        self.assertTrue(b._write_complete)

    async def test_no_submission_if_field_changed(self):
        b = self.brain
        other = editor(5)
        other["nodes"][0]["focus_id"] = "/other"
        b.capture.refresh_tree.side_effect = [editor(), other, other]
        await b.submit_text_prompt("type hello and press enter")
        self.assertFalse(b._write_complete)
        b.input.press_hotkey.assert_not_awaited()
