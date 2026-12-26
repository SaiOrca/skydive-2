"""Isolated keyboard checks. Never connect to a desktop or the user's clipboard."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from wayland_input import WaylandInput


class Keyboard:
    def __init__(self):
        self.ctx = object()
        self.mods = (0, 0, 0, 0)
        self.events = []
        self.pressed = asyncio.Event()
        self.on_key = None

    def dispatch(self):
        if not self.ctx:
            raise ConnectionError("Disconnected")

    def key_state(self, code, down):
        self.dispatch()
        self.events.append(code if down else -code)
        if down:
            self.pressed.set()
        if self.on_key:
            self.on_key(code, down)

    async def ensure_device(self, capability):
        self.dispatch()
        return 1

    def keymap(self):
        return b"isolated-keyboard"

    def close(self):
        self.ctx = None


class ManualTyping(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.capture = SimpleNamespace(
            monitor=None,
            access=SimpleNamespace(generation=1),
            portal=SimpleNamespace(eis=1, props={}),
            is_ready=True,
        )
        self.keyboard = Keyboard()
        self.keys = WaylandInput()
        self.enterContext(patch.dict("os.environ", {"SKYDIVE_TYPING_CPS": "90"}))

        async def ready(**kwargs):
            self.keyboard.dispatch()

        self.keyboard.wait_ready = ready
        with patch("wayland_input.Sender", return_value=self.keyboard):
            await self.keys.attach_portal(self.capture)
        self.enterContext(
            patch(
                "wayland_input.layout_keys",
                return_value={
                    "a": (30, False),
                    "A": (30, True),
                    "b": (48, False),
                    "!": (2, True),
                    "v": (47, False),
                    " ": (57, False),
                },
            )
        )
        self.addCleanup(self.keys.detach)

    async def test_paced_letters_and_explicit_submission(self):
        delays = []

        async def track(seconds):
            delays.append(seconds)

        with (
            patch("wayland_input.asyncio.sleep", side_effect=track),
            patch("wayland_input.time", SimpleNamespace(monotonic=lambda: sum(delays))),
        ):
            result = await self.keys.type_text("Aabb!", press_enter=True)
        self.assertEqual(
            self.keyboard.events,
            [42, 30, -30, -42, 30, -30, 48, -48, 48, -48, 42, 2, -2, -42, 28, -28],
        )
        self.assertEqual(result["characters_typed"], 5)
        self.assertTrue(result["pressed_enter"])
        self.assertGreater(sum(delays), 0.05)
        self.assertLess(sum(delays), 0.075)

    async def test_visible_speed_can_be_configured_with_bounds(self):
        for configured, slow, fast in (
            ("5", 0.5, 1.1),
            ("9999", 0.035, 0.055),
            ("0", 0.65, 1.1),
            ("not-a-number", 0.04, 0.060),
        ):
            delays = []

            async def track(seconds, delays=delays):
                delays.append(seconds)

            with (
                patch.dict("os.environ", {"SKYDIVE_TYPING_CPS": configured}),
                patch("wayland_input.asyncio.sleep", side_effect=track),
                patch(
                    "wayland_input.time",
                    SimpleNamespace(monotonic=lambda delays=delays: sum(delays)),
                ),
            ):
                await self.keys.type_text("aaaaa")
            self.assertGreater(sum(delays), slow)
            self.assertLess(sum(delays), fast)

    async def test_unsupported_text_cannot_be_partially_entered_or_submitted(self):
        for sample in ("a🙂b", "a\x00b", "a\x1bb"):
            result = await self.keys.type_text(sample, press_enter=True)
            self.assertFalse(result["ok"])
            self.assertEqual(result["characters_typed"], 0)
            self.assertFalse(result["pressed_enter"])
        self.assertEqual(self.keyboard.events, [])

    async def test_focus_change_after_key_blocks_the_rest_and_enter(self):
        def change(code, down):
            if down:
                self.capture.access.generation += 1

        self.keyboard.on_key = change
        result = await self.keys.type_text("ab", press_enter=True)
        self.assertFalse(result["ok"])
        self.assertEqual(result["characters_typed"], 1)
        self.assertFalse(result["pressed_enter"])
        self.assertEqual(self.keyboard.events, [30, -30])

    async def test_focus_change_during_shift_never_lands_on_another_field(self):
        def change(code, down):
            if down and code == 42:
                self.capture.access.generation += 1

        self.keyboard.on_key = change
        result = await self.keys.type_text("Ab", press_enter=True)
        self.assertFalse(result["ok"])
        self.assertEqual(self.keyboard.events, [42, -42])

    async def test_modifier_prevents_unintended_shortcuts(self):
        self.keyboard.mods = (4, 0, 0, 0)
        result = await self.keys.type_text("v")
        self.assertFalse(result["ok"])
        self.assertEqual(self.keyboard.events, [])
        self.keyboard.mods = (0, 0, 0, 0)
        await self.keys.press_hotkey("Ctrl+V")
        self.assertEqual(self.keyboard.events, [29, 47, -47, -29])

    async def test_disconnect_after_one_key_cannot_retry_an_entire_passage(self):
        def change(code, down):
            if not down:
                self.keyboard.ctx = None

        self.keyboard.on_key = change
        result = await self.keys.type_text("ab")
        self.assertFalse(result["ok"])
        self.assertEqual(result["characters_typed"], 1)
        self.assertEqual(self.keyboard.events, [30, -30])

    async def test_cancellation_releases_a_down_key_immediately(self):
        task = asyncio.create_task(self.keys.type_text("abb", press_enter=True))
        await asyncio.wait_for(self.keyboard.pressed.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.keyboard.events, [30, -30])

    async def test_stop_releases_transient_keys_and_blocks_the_next(self):
        task = asyncio.create_task(self.keys.type_text("ab", press_enter=True))
        await asyncio.wait_for(self.keyboard.pressed.wait(), 1)
        self.keys.release_all_keys()
        self.assertEqual(self.keyboard.events, [30, -30])
        result = await asyncio.wait_for(task, 1)
        self.assertFalse(result["ok"])
        self.assertEqual(self.keyboard.events, [30, -30])

    async def test_unrecognized_app_never_types_into_an_unverified_window(self):
        with patch.object(self.keys.launcher, "match", return_value=None):
            result = await self.keys.open_app("a")
        self.assertFalse(result["ok"])
        self.assertEqual(self.keyboard.events, [])

    async def test_scheduling_jitter_does_not_accumulate_or_cause_bursts(self):
        clock = 0.0
        starts = []

        async def oversleep(delay):
            nonlocal clock
            clock += delay + 0.001

        def observe(code, down):
            if down:
                starts.append(clock)

        self.keyboard.on_key = observe
        self.keys.typing_cps = 100
        with (
            patch("wayland_input.asyncio.sleep", side_effect=oversleep),
            patch("wayland_input.time", SimpleNamespace(monotonic=lambda: clock)),
        ):
            await self.keys.type_text("a" * 100)
        self.assertEqual(len(starts), 100)
        self.assertLess(clock, 1.08)
        self.assertGreater(
            min(t - s for t, s in zip(starts[1:], starts[:-1], strict=True)), 0.005
        )

    async def test_stalled_loop_never_holds_a_character_between_ticks(self):
        held = set()

        def track(code, down):
            if down:
                held.add(code)
            else:
                held.remove(code)

        self.keyboard.on_key = track

        async def tick(delay):
            self.assertFalse(held, "A slow event loop would auto-repeat this key")

        with patch("wayland_input.asyncio.sleep", side_effect=tick):
            receipt = await self.keys.type_text("Aabb!", press_enter=True)
        self.assertTrue(receipt["ok"])
        self.assertFalse(held)

    async def test_address_text_remains_exact_with_a_long_scheduling_stall(self):
        text = "https://web.example.test"
        codes = {
            "h": 35,
            "t": 20,
            "p": 25,
            "s": 31,
            ":": 39,
            "/": 53,
            "w": 17,
            "e": 18,
            "b": 48,
            ".": 52,
            "x": 45,
            "a": 30,
            "l": 38,
            "m": 50,
        }
        self.keys._keymap_cache = (
            0,
            0,
            {letter: (code, letter == ":") for letter, code in codes.items()},
        )
        clock = 0.0
        typed = []
        held = set()

        def track(code, down):
            if down:
                held.add(code)
                if code != 42:
                    typed.append(code)
            else:
                held.remove(code)

        self.keyboard.on_key = track

        async def stall(delay):
            nonlocal clock
            if typed[-1:] == [18]:
                clock += 1.2
                if 18 in held:
                    typed.extend([18] * 20)
            clock += delay

        with (
            patch("wayland_input.asyncio.sleep", side_effect=stall),
            patch("wayland_input.time", SimpleNamespace(monotonic=lambda: clock)),
        ):
            result = await self.keys.type_text(text)
        self.assertTrue(result["ok"])
        self.assertFalse(result["pressed_enter"])
        self.assertEqual(typed, [codes[ch] for ch in text])
        self.assertFalse(held)
