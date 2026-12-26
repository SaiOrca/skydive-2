"""Comprehensive offline & live-environment tests for the Skydive 2.0 Gemini Live backend."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image, ImageDraw

from atspi_tree import Monitor, _focus_node, find_element_by_label, summarize_elements
from capture_portal import (
    Capture,
    build_som_elements,
    encode_jpeg,
    extract_target_label,
    format_som_summary,
    frame_fingerprint,
    local_region_changed,
    resolve_som_target,
)
from chatgpt_auth import (
    ChatGPTAuthManager,
    DEFAULT_TERRA_MODEL,
    OPENAI_AUTHORIZE_URL,
    build_authorize_url,
    decode_jwt_claims,
    generate_pkce_pair,
)
from free_providers import active_free_providers, format_search_summary, free_web_search
from groq_brain import (
    DEFAULT_GROQ_VISION_MODEL,
    DEFAULT_OPENROUTER_FREE_MODEL,
    GROQ_REFLEX_SYSTEM_PROMPT,
    MAX_BATCH_ACTIONS,
    GroqFastBrain,
    OpenRouterFastBrain,
    build_openai_tools,
    parse_groq_tool_calls,
    trim_thought,
)
from gemini_live_brain import (
    AUTONOMOUS_GOAL_RE,
    AudioPlayer,
    ENABLE_PAID_GOOGLE_SEARCH,
    GeminiLiveBrain,
    STRATEGIC_FALLBACK_MODELS,
    _should_suppress_overlay_text,
    active_focus_signature,
    build_annotation_commands,
    build_message_commands,
    build_tool_declarations,
    normalize_thinking_level,
    parse_task_duration_sec,
)
from main import OverlayBridge, VALID_COMMANDS, decode_overlay_event
from memory_store import AVOID_TTL_SEC, LessonMemory
from shortcuts import SHORTCUT_BOOK, format_shortcut_book, match_instant_command, parse_spoken_hotkey
from terra_brain import ChatGPTTerraBrain, pcm16_to_wav_bytes
from wayland_input import (
    DesktopAppLauncher,
    UNICODE_ASCII_MAP,
    WaylandInput,
    minimum_jerk,
    parse_hotkey,
    parse_key_chord,
)


class GeminiBackendTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # Never inherit personal provider credentials in an offline fixture.
        self.enterContext(patch.dict("os.environ", GEMINI_API_KEY="", GROQ_API_KEY="",
                                     OPENROUTER_API_KEY="", GROQ_VISION_MODEL="",
                                     OPENROUTER_MODEL="", OPENAI_API_KEY="",
                                     OPENAI_OAUTH_CLIENT_ID="", OPENAI_TERRA_MODEL=""))

    def test_tool_declarations_and_live_config(self):
        decls = build_tool_declarations()
        names = [d.name for d in decls]
        self.assertEqual(
            names,
            [
                "open_app",
                "click_at",
                "type_text",
                "press_hotkey",
                "drag_at",
                "take_screenshot",
                "scroll_page",
                "draw_annotation",
                "show_message",
                "show_image",
                "ask_confirmation",
                "record_lesson",
                "forget_lessons",
                "start_continuous_task",
                "stop_continuous_task",
                "analyze_and_strategize",
                "web_search",
                "save_strategy_playbook",
            ],
        )
        # Autonomous intent triggers on real multi-step/play/fix goals, NOT casual questions
        self.assertIsNotNone(AUTONOMOUS_GOAL_RE.search("find a path and just play"))
        self.assertIsNotNone(AUTONOMOUS_GOAL_RE.search("fix this error for me"))
        self.assertIsNone(AUTONOMOUS_GOAL_RE.search("what is the capital of France"))

        # Free-tier defaults: paid-only models & paid-only Google Search must stay off by default
        self.assertFalse(ENABLE_PAID_GOOGLE_SEARCH)
        self.assertNotIn("gemini-4-neon", STRATEGIC_FALLBACK_MODELS)
        self.assertIn("gemini-free", active_free_providers())
        self.assertFalse(free_web_search("")["ok"])
        txt, urls = format_search_summary(
            {
                "answer": "Hold W and steer with A/D.",
                "results": [{"title": "Guide", "url": "https://example.com/guide", "snippet": "Controls"}],
            }
        )
        self.assertIn("Hold W", txt)
        self.assertEqual(urls, ["https://example.com/guide"])
        # All declarations must be NON_BLOCKING; click_at & type_text require pre-action reasoning fields
        for d in decls:
            self.assertEqual(str(getattr(d.behavior, "value", d.behavior)).upper(), "NON_BLOCKING")
        decl_map = {d.name: d for d in decls}
        self.assertIn("element_id", decl_map["click_at"].parameters.properties)
        self.assertIn("target_description", decl_map["click_at"].parameters.required)
        self.assertIn("expected_change", decl_map["click_at"].parameters.required)
        self.assertIn("target_description", decl_map["type_text"].parameters.required)
        self.assertIn("expected_change", decl_map["type_text"].parameters.required)

        with tempfile.TemporaryDirectory() as tmp:
            sock = NS(send=AsyncMock())
            bridge = OverlayBridge(sock)
            brain = GeminiLiveBrain(
                bridge,
                api_key="test-key",
                enable_voice=False,
                memory_path=Path(tmp) / "lessons.db",
            )
            cfg = brain._build_config()
            self.assertEqual(cfg.tools[0].function_declarations[0].name, "open_app")
            self.assertIsNotNone(cfg.context_window_compression)
            self.assertIsNotNone(cfg.session_resumption)
            # Default is MINIMAL (omitted thinking_config) for instant reflexes
            self.assertIsNone(cfg.thinking_config)
            brain.thinking_level = normalize_thinking_level("low")
            low_cfg = brain._build_config()
            self.assertIsNotNone(low_cfg.thinking_config)
            self.assertEqual(
                str(getattr(low_cfg.thinking_config.thinking_level, "value", low_cfg.thinking_config.thinking_level)).upper(),
                "LOW",
            )
            brain.memory.close()

    def test_lesson_memory_persistence_and_secret_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem = LessonMemory(Path(tmp) / "lessons.db")
            try:
                self.assertTrue(mem.record("Chrome", "Wait for expanding quiz card before clicking Next.", kind="fix"))
                self.assertTrue(mem.record("Chrome", "Wait for expanding quiz card before clicking Next.", kind="fix"))
                self.assertTrue(mem.record("global", "Keep status messages short and concise.", kind="preference"))
                # Secrets and too-short inputs must be rejected
                self.assertFalse(mem.record("Chrome", "My password is hunter2", kind="mistake"))
                self.assertFalse(mem.record("Chrome", "API_KEY=AIzaSyDummySecretValue12345", kind="fix"))
                self.assertFalse(mem.record("Chrome", "tiny", kind="mistake"))
                self.assertEqual(mem.count(), 2)
                ctx = mem.format_context("chrome")
                self.assertIn("[LEARNED_LESSONS", ctx)
                self.assertIn("[USE · chrome]", ctx)
                self.assertIn("[PREF · all]", ctx)
                self.assertEqual(mem.forget_all(), 2)
                self.assertEqual(mem.count(), 0)

                # Verify RL experience replay, strictly scoped (app, window, element) 10-min avoid rules & playbooks
                self.assertTrue(
                    mem.upsert_playbook(
                        "sunset drive",
                        rules="W accelerates, A/D steers, S brakes/reverses.",
                        strategy="Hold W and steer with short W+A / W+D chords ahead of curves.",
                        reward_delta=1.0,
                    )
                )
                base_ts = 1_700_000_000.0
                # Generic / coordinate-only avoid rules must be REJECTED so screen regions never poison future turns
                self.assertFalse(mem.record_avoid("Chrome", "Quiz", "450, 320", "bad click", now=base_ts))
                self.assertFalse(mem.record_avoid("global", "Quiz", "Next", "bad click", now=base_ts))
                self.assertFalse(mem.record_avoid("Chrome", "", "Next", "bad click", now=base_ts))

                exp1 = mem.record_experience(
                    "sunset drive",
                    "click_at(Retry)",
                    "no change",
                    -1,
                    window_title="Sunset Drive - Google Chrome",
                    element_text="Retry",
                    now=base_ts,
                )
                self.assertTrue(exp1["recorded"])
                self.assertFalse(exp1["auto_lesson_created"])
                exp2 = mem.record_experience(
                    "sunset drive",
                    "click_at(Retry)",
                    "no change",
                    -1,
                    window_title="Sunset Drive - Google Chrome",
                    element_text="Retry",
                    now=base_ts + 5.0,
                )
                self.assertTrue(exp2["auto_lesson_created"])
                # Strictly scoped to exact (app, window_title, element_text)
                same_ctx = mem.format_context(
                    "sunset drive",
                    window="Sunset Drive - Google Chrome",
                    visible_elements=["Retry", "Play"],
                    now=base_ts + 10.0,
                )
                self.assertIn("[SCOPED_AVOID", same_ctx)
                self.assertIn("retry", same_ctx)
                other_win_ctx = mem.format_context(
                    "sunset drive",
                    window="Different Tab - Google Chrome",
                    visible_elements=["Retry"],
                    now=base_ts + 10.0,
                )
                self.assertNotIn("[SCOPED_AVOID", other_win_ctx)
                # Expired after 10 minutes (AVOID_TTL_SEC)
                expired_ctx = mem.format_context(
                    "sunset drive",
                    window="Sunset Drive - Google Chrome",
                    visible_elements=["Retry"],
                    now=base_ts + AVOID_TTL_SEC + 10.0,
                )
                self.assertNotIn("[SCOPED_AVOID", expired_ctx)

                rl_ctx = mem.format_context("Google Chrome", window="Sunset Drive - Google Chrome", now=base_ts + 10.0)
                self.assertIn("[STRATEGY_PLAYBOOK", rl_ctx)
                self.assertIn("Hold W and steer", rl_ctx)
                pb = mem.get_playbook("sunset drive")
                self.assertIsNotNone(pb)
                self.assertEqual(pb["losses"], 2)
                self.assertGreaterEqual(mem.stats()["experiences"], 2)
            finally:
                mem.close()

    def test_local_region_changed_and_unicode_sanitization(self):
        img_a = Image.new("RGB", (1920, 1080), (30, 30, 35))
        img_b = img_a.copy()
        self.assertFalse(local_region_changed(img_a, img_b, (1920, 1080), 960, 540))
        # Modify a small 28x28 button right at the click point -> detected locally
        ImageDraw.Draw(img_b).rectangle([946, 526, 974, 554], fill=(56, 189, 248))
        self.assertTrue(local_region_changed(img_a, img_b, (1920, 1080), 960, 540))
        self.assertEqual("don\u2019t \u201cstop\u201d\u2014go\u2026".translate(UNICODE_ASCII_MAP), 'don\'t "stop"-go...')

    def test_show_message_overlay_wrapping_and_replacement(self):
        cmds, ids = build_message_commands(
            "Which tab should I open for your quiz, Chrome or Firefox?",
            kind="question",
            size="huge",
            x=750,
            y=220,
            duration_sec=12,
            clear_ids=["skydive-msg-0"],
        )
        self.assertEqual(cmds[0], {"type": "remove", "id": "skydive-msg-0"})
        draw_cmds = [c for c in cmds if c["type"] == "draw_text"]
        self.assertTrue(draw_cmds)
        self.assertEqual(len(draw_cmds), len(ids))
        self.assertTrue(draw_cmds[0]["text"].startswith("? "))
        self.assertEqual(draw_cmds[0]["color"], "amber")
        self.assertEqual(draw_cmds[0]["fontSize"], 76)
        self.assertEqual(draw_cmds[0]["variant"], "caption")
        for c in draw_cmds:
            self.assertIn(c["type"], VALID_COMMANDS)
            self.assertGreaterEqual(c["x"], 0.20)
            self.assertLessEqual(c["x"], 0.80)
            self.assertLessEqual(c["y"], 0.90)

        # Verify default medium callouts stay <= 36 chars at 15px so text never spills outside the pill
        med_cmds, _ = build_message_commands(
            "It is generating now; let's see what topics it comes up with next on the screen.",
            kind="answer",
        )
        for c in med_cmds:
            self.assertEqual(c["variant"], "callout")
            self.assertEqual(c["fontSize"], 15)
            self.assertLessEqual(len(c["text"]), 36)

        # Verify spotlight & highlighter sketch pen options
        spot = build_annotation_commands(shape="spotlight", points=[[500, 400]], size="large", color="sky")
        self.assertEqual(spot[0]["type"], "spotlight")
        hi = build_annotation_commands(
            shape="stroke", points=[[100, 200], [400, 200]], style="highlighter", size="large", color="amber"
        )
        self.assertEqual(hi[0]["style"], "highlighter")
        self.assertGreater(hi[0]["width"], 15)

    def test_annotation_mapping_matches_protocol_ts(self):
        cases = [
            ("circle", [[960, 540]], "Target", "sky", "draw_circle"),
            ("circle", [[200, 100], [400, 200]], "", "blue", "draw_circle"),
            ("arrow", [[200, 200], [600, 400]], "Look here", "amber", "draw_arrow"),
            ("highlight", [[100, 300], [500, 300]], "", "amber", "draw_highlight"),
            ("underline", [[100, 300], [500, 300]], "", "red", "draw_underline"),
            ("box", [[100, 100], [300, 250]], "", "emerald", "draw_box"),
            ("stroke", [[100, 100], [200, 150], [300, 120]], "", "blue", "draw_stroke"),
            ("text", [[960, 270]], "Score: 99", "white", "draw_text"),
            ("clear", [], "", "sky", "clear"),
        ]
        for shape, pts, text, color, expected_type in cases:
            cmds = build_annotation_commands(
                shape=shape, points=pts, text=text, color=color, screen_size=(1920, 1080)
            )
            self.assertTrue(cmds, f"No commands generated for {shape}")
            self.assertEqual(cmds[0]["type"], expected_type)
            for cmd in cmds:
                self.assertIn(cmd["type"], VALID_COMMANDS)
                if cmd["type"] != "clear":
                    self.assertTrue(cmd["normalized"])

    def test_jpeg_encoder_caps_width_at_1024(self):
        img = Image.new("RGB", (2560, 1440), (20, 40, 80))
        data, size = encode_jpeg(img, max_width=1024, quality=75)
        self.assertEqual(size, (1024, 576))
        decoded = Image.open(io.BytesIO(data))
        self.assertEqual(decoded.size, (1024, 576))

    def test_atspi_ground_summary_and_label_snapping(self):
        mon = Monitor(0, 0, 1536, 864)
        raw = {
            "ok": True,
            "app": "Calculator",
            "window": "Calculator",
            "pid": 1234,
            "nodes": [
                {
                    "role": "push button",
                    "name": "7",
                    "rect": [400, 500, 60, 48],
                    "enabled": True,
                    "focused": False,
                    "editable": False,
                    "clickable": True,
                }
            ],
        }
        state = mon.ground(raw, (1920, 1080))
        summary = summarize_elements(state)
        self.assertIn("Coords: 0..1000 normalized", summary)
        # center (430, 524) on 1536x864 -> (280, 606) in 0..1000
        self.assertIn("@(280,606)", summary)
        snapped = find_element_by_label(state, "7", near=(445, 535))
        self.assertIsNotNone(snapped)
        self.assertEqual(snapped["center"], [430, 524])

        # Partial label match ("Search") must NOT jump 47px up into Chrome's "Address and search bar"
        chrome_state = mon.ground(
            {
                "ok": True,
                "app": "Google Chrome",
                "nodes": [
                    {
                        "role": "text",
                        "name": "Address and search bar",
                        "rect": [200, 74, 1030, 36],
                        "enabled": True,
                        "focused": False,
                        "editable": True,
                        "clickable": True,
                    }
                ],
            },
            (1920, 1080),
        )
        self.assertIsNone(find_element_by_label(chrome_state, "Search", near=(702, 139)))

        # Verify 0..1000 coordinate resolution maps 500,500 to exact center (768, 432)
        wi = WaylandInput()
        wi.monitor = mon
        lx, ly, _ = wi.resolve_logical_point(500, 500)
        self.assertAlmostEqual(lx, 768.0)
        self.assertAlmostEqual(ly, 432.0)

        # Top-center Skydive pill exclusion guard blocks clicks on the pill, allows clicks everywhere else
        pill_x, pill_y, _ = wi.resolve_logical_point(500, 35)
        self.assertTrue(wi.is_in_pill_guard(pill_x, pill_y))
        safe_x, safe_y, _ = wi.resolve_logical_point(200, 35)
        self.assertFalse(wi.is_in_pill_guard(safe_x, safe_y))
        below_x, below_y, _ = wi.resolve_logical_point(500, 140)
        self.assertFalse(wi.is_in_pill_guard(below_x, below_y))

        # Protected password field redaction
        prot = mon.ground({"ok": True, "protected": True, "app": "Browser", "nodes": []}, (1920, 1080))
        self.assertIn("Protected password field", summarize_elements(prot))

    def test_hotkey_parser_and_safety_block(self):
        self.assertEqual(parse_hotkey("Ctrl+Shift+T"), ([29, 42], "T"))
        self.assertEqual(parse_hotkey("Ctrl++"), ([29], "Plus"))
        self.assertEqual(parse_hotkey("Ctrl+Plus"), ([29], "Plus"))
        self.assertEqual(parse_hotkey("Ctrl+-"), ([29], "Minus"))
        self.assertEqual(parse_hotkey("Super+Up"), ([125], "Up"))
        self.assertEqual(parse_hotkey("Alt+Tab"), ([56], "Tab"))
        self.assertEqual(parse_hotkey("Super"), ([], "Super"))
        self.assertEqual(parse_hotkey("PrintScreen"), ([], "PrintScreen"))
        self.assertEqual(parse_hotkey("VolumeUp"), ([], "VolumeUp"))
        for bad in ("Ctrl+Alt+F1", "Ctrl+Alt+Delete", "SysRq"):
            with self.assertRaises(PermissionError):
                parse_hotkey(bad)
            with self.assertRaises(PermissionError):
                parse_key_chord(bad)

        # Simultaneous multi-key game chords (e.g., accelerate + steer in Sunset Drive)
        self.assertEqual(parse_key_chord("W+D"), ([], ["W", "D"]))
        self.assertEqual(parse_key_chord("D+W"), ([], ["D", "W"]))
        self.assertEqual(parse_key_chord("A+W"), ([], ["A", "W"]))
        self.assertEqual(parse_key_chord("Shift+W+D"), ([42], ["W", "D"]))
        self.assertEqual(parse_key_chord("Up+Right"), ([], ["Up", "Right"]))
        self.assertEqual(parse_key_chord("Super"), ([], ["Super"]))
        self.assertEqual(parse_key_chord("Ctrl++"), ([29], ["Plus"]))

    def test_desktop_app_launcher_matches_fedora_apps(self):
        launcher = DesktopAppLauncher()
        for q in ("calculator", "files", "settings"):
            entry = launcher.match(q)
            self.assertIsNotNone(entry, f"Expected Fedora desktop entry for {q}")
        self.assertEqual(minimum_jerk(0.0), 0.0)
        self.assertEqual(minimum_jerk(1.0), 1.0)

    def test_audio_player_barge_in_clear(self):
        player = AudioPlayer()
        player.enqueue(b"\x01\x02" * 2400)
        self.assertEqual(len(player._buf), 4800)
        player.clear()
        self.assertEqual(len(player._buf), 0)

    async def test_overlay_bridge_confirmation_and_events(self):
        sent: list[dict] = []

        async def fake_send(payload: str):
            sent.append(json.loads(payload))

        bridge = OverlayBridge(NS(send=fake_send))
        confirm_task = asyncio.create_task(bridge.confirm("Confirm action", "Delete report.pdf"))
        await asyncio.sleep(0)
        self.assertEqual(len(sent), 1)
        token = sent[0]["confirmation"]["id"]
        ev = decode_overlay_event(
            json.dumps({"type": "confirmation_response", "id": token, "approved": True})
        )
        self.assertEqual(ev, ("confirmation", token, True))
        bridge._pending_confirm[1].set_result(True)
        self.assertTrue(await confirm_task)

    async def test_tool_execution_and_emergency_stop(self):
        sent: list[dict] = []

        async def fake_send(payload: str):
            sent.append(json.loads(payload))

        bridge = OverlayBridge(NS(send=fake_send))
        with tempfile.TemporaryDirectory() as tmp:
            brain = GeminiLiveBrain(
                bridge,
                api_key="test-key",
                enable_voice=False,
                memory_path=Path(tmp) / "lessons.db",
            )
            try:
                res = await brain._execute_tool(
                    "draw_annotation",
                    {"shape": "circle", "points": [[500, 300]], "text": "Here", "color": "sky"},
                )
                self.assertTrue(res["ok"])
                self.assertEqual(res["commands_sent"], 2)

                learned = await brain._execute_tool(
                    "record_lesson",
                    {"app": "Monkeytype", "lesson": "Click words area once before typing.", "kind": "fix"},
                )
                self.assertTrue(learned["ok"])
                self.assertEqual(learned["total_lessons"], 1)

                forgot = await brain._execute_tool("forget_lessons", {})
                self.assertTrue(forgot["ok"])
                self.assertEqual(forgot["removed"], 1)

                started = await brain._execute_tool(
                    "start_continuous_task",
                    {"goal": "Drive Sunset Drive and stay centered on road", "mode": "game", "max_steps": 80},
                )
                self.assertTrue(started["ok"])
                self.assertEqual(brain._auto_mode, "game")
                self.assertEqual(brain._auto_max_steps, 80)

                saved_pb = await brain._execute_tool(
                    "save_strategy_playbook",
                    {
                        "domain": "Sunset Drive",
                        "rules": "W gas, A/D steer, S brake/reverse",
                        "strategy": "Hold W and feather A/D 300ms before curves",
                        "outcome": "win",
                    },
                )
                self.assertTrue(saved_pb["ok"])
                self.assertGreater(saved_pb["playbook"]["reward_score"], 0)

                stopped = await brain._execute_tool(
                    "stop_continuous_task",
                    {"reason": "Finished test run"},
                )
                self.assertTrue(stopped["ok"])
                self.assertIsNone(brain._auto_goal)

                # Verify /lessons renders on-screen overlay summary cleanly
                await brain.submit_text_prompt("/lessons")
                self.assertTrue(any(
                    (c.get("type") == "draw_text")
                    for item in sent
                    for c in (item if isinstance(item, list) else [item])
                ))

                await brain.emergency_stop()
            finally:
                await brain.shutdown()
        # Verify clear + cursor returnHome were sent
        flat = []
        for item in sent:
            flat.extend(item if isinstance(item, list) else [item])
        self.assertTrue(any(c.get("type") == "clear" for c in flat))
        self.assertTrue(any(c.get("type") == "cursor_move" and c.get("returnHome") for c in flat))

    def test_wayland_fractional_scaling_and_som_tagging(self):
        # 1.25x fractional GNOME Wayland monitor (1920x1080 physical -> 1536x864 logical, multi-monitor offset)
        mon = Monitor.primary(
            {"position": (1920, 0), "size": (1536, 864)},
            [0, 0, 1920, 1080, 2, 1],
            mutter_info={
                "x": 1920,
                "y": 0,
                "scale": 1.25,
                "logical_width": 1536,
                "logical_height": 864,
            },
            workarea=[1920, 32, 1536, 832],
        )
        self.assertEqual((mon.x, mon.y, mon.width, mon.height), (1920, 0, 1536, 864))
        self.assertAlmostEqual(mon.scale, 1.25)
        self.assertEqual(mon.workarea, (1920, 32, 1536, 832))
        lx, ly = mon.physical_to_logical(960, 540, (1920, 1080))
        self.assertAlmostEqual(lx, 768.0)
        self.assertAlmostEqual(ly, 432.0)

        # Build Set-of-Mark badges: filters tiny noise, giant container, Skydive top-pill overlap, & IoU dupes
        raw = {
            "ok": True,
            "app": "Google Chrome",
            "window": "Practice Quiz",
            "pid": 42,
            "nodes": [
                {"role": "frame", "name": "Root", "rect": [1920, 0, 1536, 864], "enabled": True, "clickable": False},
                {"role": "push button", "name": "tiny", "rect": [2000, 200, 6, 6], "enabled": True, "clickable": True},
                {"role": "push button", "name": "TopPillOverlap", "rect": [1920 + 720, 20, 90, 36], "enabled": True, "clickable": True},
                {"role": "push button", "name": "Next", "rect": [1920 + 1100, 600, 100, 42], "enabled": True, "clickable": True},
                {"role": "push button", "name": "NextDup", "rect": [1920 + 1102, 601, 98, 40], "enabled": True, "clickable": True},
                {"role": "text", "name": "Search Box", "rect": [1920 + 300, 180, 320, 38], "enabled": True, "editable": True, "focused": True},
            ],
        }
        state = mon.ground(raw, (1920, 1080))
        img = Image.new("RGB", (1920, 1080), (24, 28, 36))
        som = build_som_elements(state, img, mon, run_ocr=False)
        self.assertEqual(len(som), 2)
        self.assertEqual(som[0]["id"], 1)
        self.assertEqual(som[0]["name"], "Search Box")
        self.assertEqual(som[1]["id"], 2)
        self.assertEqual(som[1]["name"], "Next")
        self.assertEqual(som[1]["center"], [1150, 621])
        summary = format_som_summary(state, som)
        self.assertIn('[1] text "Search Box"', summary)
        self.assertIn('[2] push button "Next"', summary)

        # Render SoM numbered badges directly onto Gemini's JPEG without touching any overlay
        jpeg_bytes, size = encode_jpeg(img, max_width=1280, som_elements=som, logical_size=(mon.width, mon.height))
        self.assertEqual(size, (1280, 720))
        self.assertGreater(len(jpeg_bytes), 2000)

    async def test_calibration_dot_auto_escalation_and_static_hash_skip(self):
        sent: list[dict] = []

        async def fake_send(payload: str):
            sent.append(json.loads(payload))

        bridge = OverlayBridge(NS(send=fake_send))
        await bridge.calibration_dot(0.5, 0.5, ttl_ms=400)
        cal_cmds = sent[-1] if isinstance(sent[-1], list) else [sent[-1]]
        self.assertEqual(len(cal_cmds), 3)
        self.assertEqual(cal_cmds[0]["type"], "draw_circle")
        self.assertEqual(cal_cmds[0]["ttlMs"], 400)
        self.assertEqual(cal_cmds[0]["color"], "red")

        # Verify Capture.pull_live_frame skips AT-SPI2/OCR when perceptual frame hash is unchanged
        static_img = Image.new("RGB", (640, 360), (40, 50, 60))
        cap = Capture(control=False)
        cap._started = True
        cap.monitor = Monitor(0, 0, 640, 360, scale=1.0)
        cap.portal.bus = NS(connected=True)
        cap.portal.revoked = False
        cap.portal.frame = AsyncMock(return_value=static_img)
        tree_mock = AsyncMock(return_value={"ok": True, "app": "Chrome", "window": "Tab", "nodes": []})
        cap.access.tree = tree_mock

        f1 = await cap.pull_live_frame(max_width=640, include_tree=True, include_ocr=False)
        self.assertFalse(f1.scan_skipped)
        self.assertEqual(tree_mock.await_count, 1)
        f2 = await cap.pull_live_frame(max_width=640, include_tree=True, include_ocr=False)
        self.assertTrue(f2.scan_skipped)
        self.assertEqual(tree_mock.await_count, 1)

        # Verify 2 consecutive unverified actions automatically escalate to analyze_and_strategize (high)
        with tempfile.TemporaryDirectory() as tmp:
            brain = GeminiLiveBrain(
                bridge,
                api_key="test-key",
                enable_voice=False,
                calibrate_clicks=True,
                memory_path=Path(tmp) / "lessons.db",
            )
            try:
                brain.capture.latest_image = static_img
                brain.capture.latest_state = {"app": "Chrome", "window": "Quiz", "nodes": []}
                brain.capture.monitor = Monitor(0, 0, 640, 360)
                esc_calls: list[dict] = []

                async def fake_execute(tool_name: str, tool_args: dict):
                    if tool_name == "analyze_and_strategize":
                        esc_calls.append(tool_args)
                        return {"ok": True, "model": "gemini-helium", "plan": "NEXT_MOVES: click_at(element_id=2)"}
                    return {"ok": True, "x": 320, "y": 180}

                brain._execute_tool = fake_execute
                res1 = {"ok": True, "x": 320, "y": 180}
                before_focus = active_focus_signature(brain.capture.latest_state)
                await brain._verify_and_escalate(
                    "click_at",
                    {"element_id": 1, "target_description": "Next button", "expected_change": "next question loads"},
                    res1,
                    active_app="Chrome",
                    active_win="Quiz",
                    before_img=static_img,
                    before_fp=f1.fingerprint,
                    before_focus=before_focus,
                    screen_changed=False,
                    in_game=False,
                )
                self.assertFalse(res1["verified"])
                self.assertNotIn("auto_escalated", res1)
                self.assertEqual(len(esc_calls), 0)

                res2 = {"ok": True, "x": 320, "y": 180}
                await brain._verify_and_escalate(
                    "click_at",
                    {"element_id": 1, "target_description": "Next button", "expected_change": "next question loads"},
                    res2,
                    active_app="Chrome",
                    active_win="Quiz",
                    before_img=static_img,
                    before_fp=f1.fingerprint,
                    before_focus=before_focus,
                    screen_changed=False,
                    in_game=False,
                )
                self.assertTrue(res2.get("auto_escalated"))
                self.assertIn("element_id=2", res2.get("strategic_plan", ""))
                self.assertEqual(len(esc_calls), 1)
                self.assertEqual(esc_calls[0]["depth"], "high")
            finally:
                await brain.shutdown()

    async def test_groq_primary_fast_reflex_brain_with_som_and_gemini_fallback(self):
        # 1. Verify 100% tool parity with Gemini + required `thought` first on every Groq tool
        tools = build_openai_tools()
        tool_names = {t["function"]["name"] for t in tools}
        gemini_tool_names = {d.name for d in build_tool_declarations()}
        self.assertEqual(tool_names, gemini_tool_names)
        for tool in tools:
            params = tool["function"]["parameters"]
            self.assertIn("thought", params["required"])
            self.assertEqual(next(iter(params["properties"].keys())), "thought")

        # Verify thought trimming to <= 15 words and batch cap at MAX_BATCH_ACTIONS (3)
        long_thought = "Thought: " + " ".join(f"w{i}" for i in range(25))
        self.assertEqual(len(trim_thought(long_thought).split()), 15)
        calls, txt = parse_groq_tool_calls(
            {
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "click_at",
                            "arguments": json.dumps(
                                {
                                    "thought": "YouTube search box is [1]; clicking and typing query",
                                    "element_id": 1,
                                    "target_description": "Search box",
                                    "expected_change": "search box focused",
                                }
                            ),
                        }
                    },
                    {
                        "function": {
                            "name": "type_text",
                            "arguments": json.dumps(
                                {
                                    "thought": "Typing lo-fi beats and submitting search",
                                    "text": "lo-fi beats",
                                    "target_description": "Search box",
                                    "expected_change": "results load",
                                    "press_enter": True,
                                }
                            ),
                        }
                    },
                    {
                        "function": {
                            "name": "scroll_page",
                            "arguments": json.dumps({"thought": "Scrolling down", "direction": "down"}),
                        }
                    },
                    {
                        "function": {
                            "name": "take_screenshot",
                            "arguments": json.dumps({"thought": "Should be capped beyond 3"}),
                        }
                    },
                ],
            }
        )
        self.assertEqual(len(calls), MAX_BATCH_ACTIONS)
        self.assertEqual([c[0] for c in calls], ["click_at", "type_text", "scroll_page"])
        self.assertEqual(calls[0][1]["element_id"], 1)
        self.assertEqual(txt, "")

        # 2. Verify pre-action thought pill BEFORE click_at + batched 2-step execution in one round-trip
        sent: list[dict] = []

        async def fake_send(payload: str):
            sent.append(json.loads(payload))

        bridge = OverlayBridge(NS(send=fake_send))
        with tempfile.TemporaryDirectory() as tmp:
            brain = GeminiLiveBrain(
                bridge,
                api_key="test-gemini-key",
                groq_api_key="gsk_test_dummy_key",
                openrouter_api_key="",
                enable_voice=False,
                memory_path=Path(tmp) / "lessons.db",
            )
            try:
                self.assertTrue(brain.use_groq_primary)
                self.assertEqual(brain.groq.model, DEFAULT_GROQ_VISION_MODEL)

                img = Image.new("RGB", (640, 360), (20, 24, 32))
                brain.capture._started = True
                brain.capture.monitor = Monitor(0, 0, 640, 360, scale=1.0)
                brain.capture.portal.bus = NS(connected=True, disconnect=lambda: None, wait_for_disconnect=AsyncMock())
                brain.capture.portal.revoked = False
                brain.capture.portal.frame = AsyncMock(return_value=img)
                brain.capture.access.tree = AsyncMock(
                    return_value={
                        "ok": True,
                        "app": "Chrome",
                        "pid": 888,
                        "window": "YouTube",
                        "nodes": [
                            {
                                "role": "text",
                                "name": "Search",
                                "rect": [220, 80, 260, 36],
                                "enabled": True,
                                "editable": True,
                                "clickable": True,
                            }
                        ],
                    }
                )
                brain._ensure_capture = AsyncMock(return_value=True)

                seen_jpeg: list[bytes] = []
                seen_summary: list[str] = []
                exec_log: list[tuple[str, dict, list[str]]] = []

                async def fake_exec(tool_name: str, tool_args: dict):
                    # Capture pill statusText emitted BEFORE this tool executed
                    pills = [
                        c.get("statusText", "")
                        for item in sent
                        for c in (item if isinstance(item, list) else [item])
                        if c.get("type") == "set_pill_state"
                    ]
                    exec_log.append((tool_name, dict(tool_args), pills))
                    return {"ok": True}

                brain._execute_tool = fake_exec

                async def fake_decide(prompt, *, jpeg_bytes, ui_summary="", memory_context=""):
                    if jpeg_bytes:
                        seen_jpeg.append(jpeg_bytes)
                    seen_summary.append(ui_summary)
                    return {
                        "ok": True,
                        "model": DEFAULT_GROQ_VISION_MODEL,
                        "thought": "YouTube search box is [1]; clicking and typing query",
                        "elapsed_ms": 185.0,
                        "text": "",
                        "tool_calls": [
                            (
                                "click_at",
                                {
                                    "thought": "YouTube search box is [1]; clicking and typing query",
                                    "element_id": 1,
                                    "target_description": "YouTube search box",
                                    "expected_change": "search input focused",
                                },
                            ),
                            (
                                "type_text",
                                {
                                    "thought": "Typing lo-fi beats and pressing Enter",
                                    "text": "lo-fi beats",
                                    "target_description": "YouTube search box",
                                    "expected_change": "lo-fi beats results load",
                                    "press_enter": True,
                                },
                            ),
                        ],
                    }

                brain.groq.decide = fake_decide
                await brain.submit_text_prompt('Click the YouTube search box, type "lo-fi beats" and press Enter')
                # Groq live vision model (qwen/qwen3.8-27b) receives the Set-of-Mark JPEG + numbered summary!
                self.assertEqual(len(seen_jpeg), 1)
                self.assertGreater(len(seen_jpeg[0]), 500)
                self.assertIn('[1] text "Search"', seen_summary[0])
                # Both batched actions ran sequentially in 1 round-trip with `thought` popped & shown before click!
                self.assertEqual([e[0] for e in exec_log], ["click_at", "type_text"])
                self.assertNotIn("thought", exec_log[0][1])
                self.assertIn("YouTube search box is [1]; clicking and typing query", exec_log[0][2])
                # Verify zero provider/model names leaked onto the top pill!
                self.assertFalse(any("groq" in p.lower() or "gemini" in p.lower() for p in exec_log[0][2]))
                self.assertEqual(exec_log[1][1]["text"], "lo-fi beats")
                self.assertTrue(exec_log[1][1]["press_enter"])

                # 3. Verify Qwen3 disables thinking (`reasoning_effort='none'`) + graceful 429 dual-Gemini fallback
                captured_payloads: list[dict] = []

                async def fake_post_429(payload: dict):
                    captured_payloads.append(payload)
                    return 429, {"error": {"message": "Rate limit reached"}}

                brain.groq = GroqFastBrain(api_key="gsk_test_dummy_key")
                brain.groq._post_json = fake_post_429
                fake_session = NS(
                    send_realtime_input=AsyncMock(),
                    send_client_content=AsyncMock(),
                )
                brain._session = fake_session
                await brain.submit_text_prompt("Click the export button")
                self.assertEqual(captured_payloads[0].get("reasoning_effort"), "none")
                self.assertIs(captured_payloads[0].get("include_reasoning"), False)
                self.assertTrue(brain.groq.is_cooling_down)
                self.assertTrue(brain._gemini_fallback_active)
                self.assertTrue(brain._native_turn)
                self.assertTrue(fake_session.send_realtime_input.await_count >= 1)

                # 3b. Verify reliable real left-click, right-click, and double-click across ALL models
                brain._execute_tool = GeminiLiveBrain._execute_tool.__get__(brain, GeminiLiveBrain)
                brain.capture.latest_som = {
                    1: {
                        "id": 1,
                        "name": "Search",
                        "role": "text",
                        "rect": [220, 80, 260, 36],
                        "center": [350, 98],
                        "norm_center": [547, 272],
                        "source": "atspi",
                        "atspi_ref": "n1",
                        "editable": True,
                    }
                }
                click_calls: list[dict] = []

                async def fake_real_click(x, y, **kw):
                    click_calls.append({"x": x, "y": y, **kw})
                    return {"ok": True, "x": 350, "y": 98, "button": kw.get("button", "left"), "double_click": kw.get("double_click", False)}

                brain.input.click_at = fake_real_click
                r_left = await brain._execute_tool("click_at", {"element_id": 1, "target_description": "Search", "expected_change": "focused"})
                r_right = await brain._execute_tool("click_at", {"element_id": 1, "button": "right", "target_description": "Search", "expected_change": "menu opens"})
                r_dbl = await brain._execute_tool("click_at", {"element_id": 1, "double_click": True, "target_description": "Search", "expected_change": "word selected"})
                self.assertTrue(r_left["ok"] and r_right["ok"] and r_dbl["ok"])
                self.assertEqual([c["button"] for c in click_calls], ["left", "right", "left"])
                self.assertEqual([c["double_click"] for c in click_calls], [False, False, True])
                # Verify Groq/OpenRouter parser normalizes case & string booleans for right/double clicks
                rc_calls, _ = parse_groq_tool_calls(
                    {
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "click_at",
                                    "arguments": json.dumps(
                                        {
                                            "thought": "Right-clicking item",
                                            "element_id": 1,
                                            "button": "Right",
                                            "double_click": "true",
                                            "target_description": "Folder",
                                            "expected_change": "opens",
                                        }
                                    ),
                                }
                            }
                        ],
                    }
                )
                self.assertEqual(rc_calls[0][1]["button"], "right")
                self.assertIs(rc_calls[0][1]["double_click"], True)

                # 3c. Verify RL policy actively surfaces high-reward winning actions in context
                brain.memory.record_experience("Chrome", "press_hotkey(Ctrl+L,tap)", "verified change", 1)
                brain.memory.record_experience("Chrome", "press_hotkey(Ctrl+L,tap)", "verified change", 1)
                rl_ctx = brain.memory.format_context("Chrome", window="YouTube")
                self.assertIn("[RL_PROVEN_ACTIONS", rl_ctx)
                self.assertIn("press_hotkey(Ctrl+L,tap)", rl_ctx)
                # 3d. Verify comprehensive Shortcut Book & <15ms instant command router
                self.assertIn("youtube", SHORTCUT_BOOK)
                self.assertIn("browser", SHORTCUT_BOOK)
                self.assertIn("gnome", SHORTCUT_BOOK)
                yt_book = format_shortcut_book("Google Chrome", "Lo-Fi Beats - YouTube")
                self.assertIn("[SHORTCUT_BOOK", yt_book)
                self.assertIn("Ctrl+L", yt_book)
                self.assertIn("/=Focus YouTube search box", yt_book)
                self.assertEqual(match_instant_command("new tab")["keys"], "Ctrl+T")
                self.assertEqual(match_instant_command("close tab")["keys"], "Ctrl+W")
                self.assertEqual(match_instant_command("tab 3")["keys"], "Ctrl+3")
                self.assertEqual(
                    match_instant_command("pause video", app="Chrome", window="YouTube")["keys"],
                    "k",
                )
                self.assertEqual(
                    match_instant_command("copy", app="Terminal", window="bash")["keys"],
                    "Ctrl+Shift+C",
                )
                self.assertIsNone(match_instant_command("open new tab and search cats"))
                # Spoken shortcut key combinations + unlimited / multi-hour long-task durations
                self.assertEqual(parse_spoken_hotkey("press control shift t"), "Ctrl+Shift+T")
                self.assertEqual(parse_spoken_hotkey("ctrl l"), "Ctrl+L")
                self.assertEqual(parse_spoken_hotkey("alt f4"), "Alt+F4")
                self.assertEqual(parse_spoken_hotkey("press super key"), "Super")
                self.assertEqual(match_instant_command("open activities")["keys"], "Super")
                self.assertIn("blender", SHORTCUT_BOOK)
                self.assertIn("Shift+A=Add mesh / object", format_shortcut_book("Blender", "Blender"))
                self.assertEqual(parse_task_duration_sec("type on monkeytype for 30 seconds"), 30.0)
                self.assertEqual(parse_task_duration_sec("work continuously for 10 hours"), 36000.0)
                self.assertEqual(parse_task_duration_sec("run for 20 hours"), 72000.0)
                loop_res = await brain._execute_tool(
                    "start_continuous_task",
                    {"goal": "Type on Monkeytype for 30 seconds"},
                )
                self.assertTrue(loop_res["ok"])
                self.assertEqual(loop_res["max_steps"], 0)
                self.assertEqual(loop_res["duration_sec"], 30.0)
                brain._cancel_auto_loop()

                brain._execute_tool = fake_exec

                # 4. Verify Tri-Brain OpenRouter (`openrouter/free`) vision backup + keyboard shortcuts + show_image parity
                self.assertIn("show_image", tool_names)
                self.assertIn("Ctrl+L", GROQ_REFLEX_SYSTEM_PROMPT)
                self.assertIn("Alt+Tab", GROQ_REFLEX_SYSTEM_PROMPT)
                or_brain = OpenRouterFastBrain(api_key="sk-or-test-dummy", model="openai/gpt-4o")
                # Strictly enforces $0 free model slug even if a paid slug was passed
                self.assertEqual(or_brain.model, DEFAULT_OPENROUTER_FREE_MODEL)
                self.assertEqual(or_brain.provider_name, "OpenRouter")

                brain.openrouter = OpenRouterFastBrain(api_key="sk-or-test-dummy")
                brain._session = None
                brain.openrouter.decide = AsyncMock(
                    return_value={
                        "ok": True,
                        "model": DEFAULT_OPENROUTER_FREE_MODEL,
                        "thought": "Using OpenRouter free backup to press Ctrl+L",
                        "elapsed_ms": 210.0,
                        "text": "",
                        "tool_calls": [("press_hotkey", {"thought": "Focus address bar", "keys": "Ctrl+L"})],
                    }
                )
                exec_log.clear()
                await brain.submit_text_prompt("Focus browser address bar")
                self.assertEqual([e[0] for e in exec_log], ["press_hotkey"])
                self.assertEqual(exec_log[0][1]["keys"], "Ctrl+L")
                # Model name "OpenRouter" must be stripped cleanly from pill thought text!
                self.assertFalse(any("openrouter" in p.lower() for p in exec_log[0][2]))
            finally:
                await brain.shutdown()

    async def test_som_click_validation_dpi_snapping_and_breathing_cursor(self):
        # 1. Verify target_description cleanup extracts exact clickable UI labels
        self.assertEqual(extract_target_label('Click the "Stay signed out" button'), "Stay signed out")
        self.assertEqual(extract_target_label("Stay signed out button"), "Stay signed out")
        self.assertEqual(extract_target_label("[4] Add button"), "Add")
        self.assertEqual(extract_target_label("Next button", label="Next"), "Next")

        # 2. Verify Set-of-Mark validation, stale-ID auto-rebind, and raw (x, y) snapping on 1.25x fractional DPI
        som_map = {
            4: {
                "id": 4,
                "name": "Add",
                "role": "push button",
                "rect": [403, 750, 80, 36],
                "center": [443, 768],
                "norm_center": [288, 889],
            },
            6: {
                "id": 6,
                "name": "Stay signed out",
                "role": "push button",
                "rect": [454, 590, 160, 36],
                "center": [534, 608],
                "norm_center": [348, 704],
            },
            9: {
                "id": 9,
                "name": "Address and search bar",
                "role": "text",
                "rect": [200, 74, 1030, 36],
                "center": [715, 92],
                "norm_center": [465, 106],
            },
        }
        # Mismatched badge ID auto-rebinds to exact matching [6]
        rebound, r_reason = resolve_som_target(
            som_map, element_id=4, target_description="Click the Stay signed out button"
        )
        self.assertIsNotNone(rebound)
        self.assertEqual(rebound["id"], 6)
        self.assertEqual(r_reason, "som_validated_rebind")

        # Raw fallback (x, y) with NO element_id and NO label snaps via target_description to [6]
        snapped, s_reason = resolve_som_target(
            som_map, lx=515.0, ly=415.0, target_description="Stay signed out button"
        )
        self.assertIsNotNone(snapped)
        self.assertEqual(snapped["id"], 6)
        self.assertEqual(s_reason, "som_label_snap")

        # Webpage "Search" near (702, 139) must NOT jump up into Chrome's "Address and search bar"
        no_jump, nj_reason = resolve_som_target(
            som_map, lx=702.0, ly=139.0, target_description="Search box"
        )
        self.assertIsNone(no_jump)
        self.assertEqual(nj_reason, "")

        # Clicking the outer margin of [4] snaps cleanly to [4]'s exact center
        boxed, b_reason = resolve_som_target(som_map, lx=400.0, ly=768.0, target_description="")
        self.assertIsNotNone(boxed)
        self.assertEqual(boxed["id"], 4)
        self.assertEqual(b_reason, "som_box_snap")

        # Strict mismatch after a live screen change refuses blind misclick
        blocked, bl_reason = resolve_som_target(
            som_map, element_id=4, target_description="Checkout button", strict_mismatch=True
        )
        self.assertIsNone(blocked)
        self.assertEqual(bl_reason, "som_mismatch")

        # 3. Verify end-to-end click_at syncs 1.25x DPI monitor + promotes raw fallback click to exact [6] center
        sent: list[dict] = []

        async def fake_send(payload: str):
            sent.append(json.loads(payload))

        bridge = OverlayBridge(NS(send=fake_send))
        with tempfile.TemporaryDirectory() as tmp:
            brain = GeminiLiveBrain(
                bridge,
                api_key="test-key",
                enable_voice=False,
                memory_path=Path(tmp) / "lessons.db",
            )
            try:
                img = Image.new("RGB", (1920, 1080), (24, 28, 36))
                mon_125 = Monitor(0, 0, 1536, 864, scale=1.25)
                brain.capture._started = True
                brain.capture.monitor = mon_125
                brain.capture.portal.bus = NS(connected=True, disconnect=lambda: None, wait_for_disconnect=AsyncMock())
                brain.capture.portal.revoked = False
                brain.capture.portal.frame = AsyncMock(return_value=img)
                brain.capture.latest_image = img
                brain.capture.latest_fingerprint = frame_fingerprint(img)
                brain.capture.latest_state = {"app": "Google Chrome", "window": "Sign in", "nodes": []}
                brain.capture.latest_state_at = 1e12
                brain.capture.latest_som = dict(som_map)
                brain._ensure_capture = AsyncMock(return_value=True)

                recorded: list[dict] = []

                async def fake_click(x, y, **kw):
                    recorded.append({"x": x, "y": y, **kw})
                    return {"ok": True, "x": 534, "y": 608, "snapped_to": "som:[6] Stay signed out"}

                brain.input.click_at = fake_click
                res = await brain._execute_tool(
                    "click_at",
                    {
                        "x": 335,
                        "y": 480,
                        "target_description": "Stay signed out button",
                        "expected_change": "sign-in dialog dismisses",
                    },
                )
                self.assertTrue(res["ok"])
                self.assertAlmostEqual(brain.input.monitor.scale, 1.25)
                self.assertEqual(res.get("som_resolution"), "som_label_snap")
                self.assertEqual(recorded[0]["som_element"]["id"], 6)
                self.assertEqual(recorded[0]["x"], 348.0)
                self.assertEqual(recorded[0]["y"], 704.0)
                self.assertEqual(recorded[0]["label"], "Stay signed out")

                # 4. Verify stationary virtual cursor emits smooth breathing pulse without drifting around
                sent.clear()
                await bridge.cursor_pulse(0.5, 0.14, active=False, color="sky")
                await bridge.cursor_pulse(0.5, 0.14, active=True, color="purple")
                self.assertEqual(sent[0]["type"], "click_ripple")
                self.assertEqual(sent[0]["rings"], 1)
                self.assertEqual(sent[1]["rings"], 2)
                self.assertEqual(sent[1]["color"], "purple")

                sent.clear()
                brain._cursor_visible = True
                brain._cursor_anchor = (0.5, 0.14)
                brain._cursor_last_act_at = 0.0
                brain._auto_goal = "Automate task"
                breath_task = asyncio.create_task(brain._breathing_cursor_loop())
                try:
                    await asyncio.sleep(0.45)
                finally:
                    breath_task.cancel()
                    try:
                        await breath_task
                    except asyncio.CancelledError:
                        pass
                flat = []
                for item in sent:
                    flat.extend(item if isinstance(item, list) else [item])
                pulses = [c for c in flat if c.get("type") == "click_ripple"]
                moves = [c for c in flat if c.get("type") == "cursor_move"]
                self.assertGreaterEqual(len(pulses), 1)
                self.assertEqual(pulses[0]["x"], 0.5)
                self.assertEqual(pulses[0]["y"], 0.14)
                self.assertEqual(pulses[0]["rings"], 2)
                self.assertEqual(len(moves), 0)
            finally:
                await brain.shutdown()

    def test_terminal_and_editor_never_trigger_protected_pause_and_multistroke_sketches(self):
        # 1. Terminal & code/chat editors mentioning 'token'/'key' must NOT be treated as protected password fields
        fake_a = NS(
            STATE_ENABLED=1,
            STATE_SENSITIVE=2,
            STATE_EDITABLE=3,
            STATE_READ_ONLY=4,
        )

        class _State:
            def __init__(self, flags):
                self._flags = set(flags)

            def contains(self, flag):
                return flag in self._flags

        def _obj(name: str):
            return NS(name=name, path="/org/a11y/atspi/accessible/1", queryText=lambda: (_ for _ in ()).throw(RuntimeError()))

        editable_state = _State([1, 3])
        term_node = _focus_node(_obj("bash — Ptyxis"), editable_state, "terminal", fake_a)
        self.assertIsNotNone(term_node)
        self.assertEqual(term_node["role"], "terminal")

        editor_node = _focus_node(_obj("capture_portal.py - restore token editor"), editable_state, "document text", fake_a)
        self.assertIsNotNone(editor_node)

        # Real password fields remain protected so credentials are never typed
        self.assertIsNone(_focus_node(_obj("Password"), editable_state, "password text", fake_a))
        self.assertIsNone(_focus_node(_obj("Enter password"), editable_state, "entry", fake_a))

        # 2. Multi-stroke sketches (up to 8 shapes in one turn) + shape aliases & coordinate clamping
        sketch_calls, _ = parse_groq_tool_calls(
            {
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "draw_annotation",
                            "arguments": json.dumps(
                                {
                                    "thought": "Sketching roof",
                                    "shape": "sketch",
                                    "points": [[-5, 400], [500, 200], [1005, 400]],
                                    "color": "sky",
                                }
                            ),
                        }
                    },
                    {
                        "function": {
                            "name": "draw_annotation",
                            "arguments": json.dumps(
                                {
                                    "thought": "Drawing walls",
                                    "shape": "rect",
                                    "points": [[300, 400], [700, 700]],
                                    "color": "amber",
                                }
                            ),
                        }
                    },
                    {
                        "function": {
                            "name": "draw_annotation",
                            "arguments": json.dumps(
                                {
                                    "thought": "Drawing sun",
                                    "shape": "oval",
                                    "points": [[820, 180]],
                                    "color": "amber",
                                }
                            ),
                        }
                    },
                    {
                        "function": {
                            "name": "draw_annotation",
                            "arguments": json.dumps(
                                {
                                    "thought": "Adding door",
                                    "shape": "box",
                                    "points": [[460, 550], [540, 700]],
                                    "color": "white",
                                }
                            ),
                        }
                    },
                    {
                        "function": {
                            "name": "draw_annotation",
                            "arguments": json.dumps(
                                {
                                    "thought": "Labeling sketch",
                                    "shape": "text",
                                    "points": [[500, 760]],
                                    "text": "House",
                                }
                            ),
                        }
                    },
                ],
            }
        )
        self.assertEqual(len(sketch_calls), 5)
        self.assertEqual(sketch_calls[0][1]["shape"], "stroke")
        self.assertEqual(sketch_calls[0][1]["points"][0], [0.0, 400.0])
        self.assertEqual(sketch_calls[0][1]["points"][2], [1000.0, 400.0])
        self.assertEqual(sketch_calls[1][1]["shape"], "box")
        self.assertEqual(sketch_calls[2][1]["shape"], "circle")
        cmds = build_annotation_commands(shape="sketch", points=[[200, 300], [600, 500]], color="sky")
        self.assertEqual(cmds[0]["type"], "draw_stroke")

        # 3. Verify internal tool calls, code, strategy plans, and action narration NEVER leak onto overlay
        self.assertTrue(_should_suppress_overlay_text("click_at(element_id=4, target_description='Sonnet')", "Click Sonnet"))
        self.assertTrue(_should_suppress_overlay_text("NEXT_MOVES: click [2] then select Low", "Change to low"))
        self.assertTrue(_should_suppress_overlay_text("Click on Sonnet and select medium to low.", "click on Sonnet and select medium to low"))
        self.assertFalse(_should_suppress_overlay_text("The capital of France is Paris.", "What is the capital of France?"))

    async def test_chatgpt_signin_oauth_and_terra_multimodal_brain(self):
        # 1. Verify official PKCE S256 & OpenAI OAuth 2.0 authorize URL
        verifier, challenge = generate_pkce_pair()
        self.assertGreaterEqual(len(verifier), 40)
        self.assertGreaterEqual(len(challenge), 40)
        url = build_authorize_url(
            client_id="oaiapp_test123",
            redirect_uri="http://127.0.0.1:45123/auth/callback",
            state="st_abc",
            code_challenge=challenge,
        )
        self.assertTrue(url.startswith(OPENAI_AUTHORIZE_URL + "?"))
        self.assertIn("chatgpt.tokens.use.direct", url)
        self.assertIn("resource=https%3A%2F%2Fapi.openai.com%2Fv1", url)
        self.assertIn("code_challenge_method=S256", url)

        # 2. Verify secure local token storage (0600), Codex session auto-detection, & sign-out
        import base64 as _b64

        fake_payload = _b64.urlsafe_b64encode(
            json.dumps({"email": "sai@example.com", "name": "Sai", "sub": "user_1"}).encode()
        ).rstrip(b"=").decode()
        fake_jwt = f"eyJhbGciOiJub25lIn0.{fake_payload}.sig"
        self.assertEqual(decode_jwt_claims(fake_jwt)["email"], "sai@example.com")

        with tempfile.TemporaryDirectory() as tmp:
            auth_file = Path(tmp) / "chatgpt_auth.json"
            codex_file = Path(tmp) / "codex_auth.json"
            codex_file.write_text(
                json.dumps({"tokens": {"access_token": "tok_codex_123", "id_token": fake_jwt}}),
                encoding="utf-8",
            )
            auth = ChatGPTAuthManager(auth_path=auth_file, codex_path=codex_file)
            # Strictly NO automatic login even when ~/.codex/auth.json exists on disk!
            self.assertFalse(auth.has_active_session())
            self.assertIsNotNone(auth.read_codex_session())
            # Only becomes active when the user explicitly clicks manual sign-in / adopts Codex session
            adopted = auth.adopt_codex_session()
            self.assertTrue(adopted["ok"])
            self.assertTrue(auth.has_active_session())
            st = auth.status()
            self.assertEqual(st["auth_mode"], "codex")
            self.assertEqual(st["email"], "sai@example.com")
            self.assertEqual(st["model"], DEFAULT_TERRA_MODEL)
            self.assertEqual(await auth.ensure_valid_access_token(), "tok_codex_123")

            # Sign out clears active session and stops auto-adopting Codex until user signs back in
            auth.sign_out()
            self.assertFalse(auth.has_active_session())
            self.assertEqual(auth_file.stat().st_mode & 0o777, 0o600)

            # Save OAuth session and test automatic 401 refresh + full 18-tool GPT-6.1 Terra execution
            auth.save(
                {
                    "auth_mode": "chatgpt_oauth",
                    "access_token": "tok_old",
                    "refresh_token": "ref_1",
                    "client_id": "oaiapp_test123",
                    "email": "sai@example.com",
                    "model": "gpt-6.1-terra",
                    "expires_at": 9_999_999_999.0,
                }
            )
            terra = ChatGPTTerraBrain(auth=auth)
            self.assertTrue(terra.enabled)
            self.assertEqual(terra.model, "gpt-6.1-terra")
            self.assertEqual(
                {t["function"]["name"] for t in terra.tools},
                {d.name for d in build_tool_declarations()},
            )

            seen_payloads: list[tuple[dict, str]] = []

            async def fake_post(payload: dict, token: str):
                seen_payloads.append((payload, token))
                if token == "tok_old":
                    return 401, {"error": {"message": "expired"}}
                return 200, {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "tc_1",
                                        "type": "function",
                                        "function": {
                                            "name": "click_at",
                                            "arguments": json.dumps(
                                                {
                                                    "thought": "Clicking search button [2]",
                                                    "element_id": 2,
                                                    "target_description": "Search button",
                                                    "expected_change": "opens search",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ]
                }

            terra._post_with_token = fake_post
            auth.refresh_oauth_token = AsyncMock(return_value="tok_fresh")
            res = await terra.decide("Click Search", jpeg_bytes=b"\xff\xd8\xff\xd9", ui_summary='[2] button "Search"')
            self.assertTrue(res["ok"])
            self.assertEqual(res["model"], "gpt-6.1-terra")
            self.assertEqual(res["tool_calls"][0][0], "click_at")
            self.assertEqual(seen_payloads[0][1], "tok_old")
            self.assertEqual(seen_payloads[1][1], "tok_fresh")
            self.assertEqual(seen_payloads[0][0].get("reasoning_effort"), "minimal")
            self.assertEqual(seen_payloads[0][0]["messages"][-1]["content"][1]["image_url"]["detail"], "low")

            # 3. Verify WAV packaging for standalone live PipeWire mic speech transcription
            wav = pcm16_to_wav_bytes(b"\x00\x00" * 1600, sample_rate=16000)
            self.assertTrue(wav.startswith(b"RIFF"))
            self.assertIn(b"WAVE", wav[:16])

            # 4. Verify GeminiLiveBrain runs standalone with ChatGPT Terra (zero Gemini key) + sanitizes pill labels
            sent: list[dict] = []

            async def fake_send(payload: str):
                sent.append(json.loads(payload))

            bridge = OverlayBridge(NS(send=fake_send))
            brain = GeminiLiveBrain(
                bridge,
                api_key="",
                enable_voice=False,
                chatgpt_auth=auth,
                memory_path=Path(tmp) / "lessons.db",
            )
            try:
                self.assertEqual(brain.reflex_brain, "terra")
                self.assertTrue(brain.use_groq_primary)
                self.assertIsNone(brain.client)
                self.assertEqual(brain._active_model_tag(), "GPT-6.1 Terra")
                self.assertEqual(OverlayBridge.pill_payload("listening", "Listening · GPT-6.1 Terra")["statusText"], "Listening · GPT-6.1 Terra")
                await brain.submit_text_prompt("/model")
                self.assertTrue(any(
                    c.get("type") == "set_pill_state" and "GPT-6.1 Terra" in str(c.get("statusText", ""))
                    for item in sent
                    for c in (item if isinstance(item, list) else [item])
                ))
                await brain.submit_text_prompt("/signout")
                self.assertFalse(auth.has_active_session())
            finally:
                await brain.shutdown()


if __name__ == "__main__":
    unittest.main()
