#!/usr/bin/env python3
"""Skydive 2.0 real-time Gemini Live API backend entrypoint.

Connects to the Skydive 2.0 Tauri overlay at ws://127.0.0.1:8765 (matching
src/shared/protocol.ts 100%) and bridges live PipeWire audio/video + Fedora 45
Wayland execution to Gemini 4 Live over a persistent bidirectional WebSocket.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
import ctypes
import json
import logging
import os
import re
import secrets
import signal
from typing import Any

import sounddevice as sd
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from capture_portal import Gst, Portal, RD, SC
from chatgpt_auth import ChatGPTAuthManager, show_signin_popup
from gemini_live_brain import DEFAULT_MODEL, DEFAULT_THINKING, DEFAULT_VOICE, GeminiLiveBrain
from groq_brain import GroqFastBrain
from wayland_input import DesktopAppLauncher, typing_cps

LOG = logging.getLogger("skydive")
OVERLAY_URL = os.environ.get("SKYDIVE_WS_URL", "ws://127.0.0.1:8765")

VALID_COMMANDS = frozenset(
    (
        "set_pen",
        "draw_stroke",
        "update_stroke",
        "draw_arrow",
        "draw_circle",
        "draw_highlight",
        "draw_underline",
        "draw_box",
        "spotlight",
        "draw_text",
        "remove",
        "cursor_move",
        "click_ripple",
        "set_pill_state",
        "clear",
        "toggle_pill",
        "emergency_stop",
        "quit",
    )
)


def decode_overlay_event(raw: str) -> tuple | None:
    try:
        msg = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(msg, dict):
        return None
    kind = msg.get("type")
    if kind == "prompt_submit":
        text = msg.get("text")
        if isinstance(text, str) and text.strip():
            return ("prompt", text.strip())
    elif kind == "confirmation_response":
        cid = msg.get("id")
        approved = msg.get("approved")
        if isinstance(cid, str) and isinstance(approved, bool):
            return ("confirmation", cid, approved)
    elif kind == "emergency_stop":
        return ("stop",)
    return None


class OverlayBridge:
    """Async WebSocket client speaking the exact Skydive 2.0 protocol.ts schema."""

    def __init__(self, sock) -> None:
        self.sock = sock
        self._pending_confirm: tuple[str, asyncio.Future[bool]] | None = None
        self._send_lock = asyncio.Lock()

    async def check(self) -> None:
        await self.sock.send("[]")
        async with asyncio.timeout(3.0):
            while True:
                data = json.loads(await self.sock.recv())
                if data == {"type": "ack", "batch": True}:
                    return

    async def events(self):
        async for raw in self.sock:
            ev = decode_overlay_event(raw)
            if not ev:
                continue
            if ev[0] == "confirmation":
                if self._pending_confirm:
                    token, fut = self._pending_confirm
                    if ev[1] == token and not fut.done():
                        fut.set_result(ev[2])
                continue
            yield ev

    async def send(self, *commands: dict[str, Any]) -> None:
        if not commands:
            return
        for cmd in commands:
            if cmd.get("type") not in VALID_COMMANDS:
                raise ValueError(f"Unsupported Skydive overlay command: {cmd.get('type')!r}")
        payload: Any = commands[0] if len(commands) == 1 else list(commands)
        encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        async with self._send_lock:
            async with asyncio.timeout(1.5):
                await self.sock.send(encoded)

    @staticmethod
    def pill_payload(
        status: str,
        text: str,
        *,
        mode: str = "compact",
        confirmation: dict | None = None,
    ) -> dict[str, Any]:
        return {
            "type": "set_pill_state",
            "mode": mode,
            "status": status,
            "statusText": text[:52],
            "audioLevels": [0.0] * 5,
            "edgeGlow": {
                "acting": "acting",
                "thinking": "active",
                "confirm": "confirm",
                "stopped": "stop",
            }.get(status, "off")
            if mode != "hidden"
            else "off",
            "confirmation": confirmation,
        }

    async def pill(self, status: str, text: str, *, mode: str = "compact") -> None:
        await self.send(self.pill_payload(status, text, mode=mode))

    async def microphone(self, levels: list[float]) -> None:
        await self.send({"type": "set_pill_state", "audioLevels": levels})

    async def clear(self, target: str = "all", *, immediate: bool = True) -> None:
        await self.send({"type": "clear", "target": target, "immediate": immediate})

    async def reset(self, status: str = "idle", text: str = "Ready", *, hidden: bool = False) -> None:
        await self.send(
            {"type": "clear", "target": "all", "immediate": True},
            self.pill_payload(status, text, mode="hidden" if hidden else "compact"),
        )

    async def move(
        self, x: float, y: float, *, label: str = "Skydive", instant: bool = True
    ) -> None:
        await self.send(
            {
                "type": "cursor_move",
                "x": round(max(0.0, min(1.0, x)), 4),
                "y": round(max(0.0, min(1.0, y)), 4),
                "normalized": True,
                "instant": instant,
                "visible": True,
                "label": label[:24] or "Skydive",
                "color": "sky",
            }
        )

    async def park_cursor(self) -> None:
        await self.send(
            {
                "type": "cursor_move",
                "x": 0.5,
                "y": 0.03,
                "normalized": True,
                "returnHome": True,
                "visible": False,
            }
        )

    async def cursor_pulse(
        self,
        x: float,
        y: float,
        *,
        active: bool = False,
        color: str = "sky",
    ) -> None:
        """Emit a smooth GPU-rendered breathing pulse ring anchored to the stationary virtual cursor."""
        nx = round(max(0.0, min(1.0, x)), 4)
        ny = round(max(0.0, min(1.0, y)), 4)
        await self.send(
            {
                "type": "click_ripple",
                "x": nx,
                "y": ny,
                "normalized": True,
                "rings": 2 if active else 1,
                "color": color,
            }
        )

    async def ripple(self, x: float, y: float) -> None:
        nx = round(max(0.0, min(1.0, x)), 4)
        ny = round(max(0.0, min(1.0, y)), 4)
        await self.send(
            {
                "type": "click_ripple",
                "x": nx,
                "y": ny,
                "normalized": True,
                "rings": 3,
                "color": "sky",
            },
            {
                "type": "draw_circle",
                "cx": nx,
                "cy": ny,
                "rx": 0.011,
                "ry": 0.019,
                "color": "sky",
                "width": 3,
                "normalized": True,
                "ttlMs": 360,
            },
        )

    async def calibration_dot(self, x: float, y: float, *, ttl_ms: int = 400) -> None:
        """Draw a brief 400ms precision crosshair + center dot at the exact libei click coordinate."""
        nx = round(max(0.0, min(1.0, x)), 4)
        ny = round(max(0.0, min(1.0, y)), 4)
        dx = 0.009
        dy = 0.016
        await self.send(
            {
                "type": "draw_circle",
                "cx": nx,
                "cy": ny,
                "rx": 0.004,
                "ry": 0.007,
                "color": "red",
                "width": 3,
                "normalized": True,
                "ttlMs": ttl_ms,
            },
            {
                "type": "draw_stroke",
                "points": [[round(max(0.0, nx - dx), 4), ny], [round(min(1.0, nx + dx), 4), ny]],
                "color": "red",
                "width": 2,
                "style": "pen",
                "normalized": True,
                "ttlMs": ttl_ms,
            },
            {
                "type": "draw_stroke",
                "points": [[nx, round(max(0.0, ny - dy), 4)], [nx, round(min(1.0, ny + dy), 4)]],
                "color": "red",
                "width": 2,
                "style": "pen",
                "normalized": True,
                "ttlMs": ttl_ms,
            },
        )

    def cancel_confirmation(self) -> None:
        if self._pending_confirm and not self._pending_confirm[1].done():
            self._pending_confirm[1].set_result(False)
        self._pending_confirm = None

    async def confirm(self, title: str, detail: str, *, timeout: float = 30.0) -> bool:
        token = secrets.token_urlsafe(14)
        fut: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._pending_confirm = (token, fut)
        try:
            card = {
                "id": token,
                "title": title[:64],
                "detail": detail[:180],
                "approveLabel": "Confirm",
                "cancelLabel": "Cancel",
                "risk": "high",
            }
            await self.send(self.pill_payload("confirm", title, mode="confirm", confirmation=card))
            try:
                approved = bool(await asyncio.wait_for(fut, timeout))
            except TimeoutError:
                approved = False
            await self.pill("acting" if approved else "idle", "Approved" if approved else "Cancelled")
            return approved
        finally:
            self._pending_confirm = None


@asynccontextmanager
async def open_bridge(url: str = OVERLAY_URL):
    async with connect(
        url,
        proxy=None,
        open_timeout=3,
        close_timeout=1,
        max_size=65536,
        compression=None,
        ping_interval=15,
        ping_timeout=8,
    ) as sock:
        greeting = json.loads(await asyncio.wait_for(sock.recv(), 3.0))
        if (
            not isinstance(greeting, dict)
            or greeting.get("type") != "hello"
            or greeting.get("app") != "skydive-overlay"
            or not str(greeting.get("version", "")).startswith("2.")
        ):
            raise ConnectionError("Expected Skydive 2.0 overlay greeting")
        yield OverlayBridge(sock)


async def run_check(args: argparse.Namespace) -> None:
    import google.genai as genai_pkg
    import pyatspi

    Gst.init(None)
    for elem in ("pipewiresrc", "videoconvert", "appsink"):
        if not Gst.ElementFactory.find(elem):
            raise RuntimeError(f"Missing GStreamer element: {elem}")
    for lib in ("libei.so.1", "libxkbcommon.so.0", "libportaudio.so.2"):
        ctypes.CDLL(lib)

    portal = Portal()
    try:
        await portal.connect()
        for iface in (SC, RD):
            ver = (await portal.call(iface, "version", prop=True)).body[0].value
            print(f"{iface} v{ver}")
    finally:
        await portal.close()

    devices = sd.query_devices()
    print(f"PipeWire/PortAudio ready · {len(devices)} audio device(s) · default={sd.default.device}")
    print(
        f"google-genai {genai_pkg.__version__} · model={args.model} · voice={args.voice} · thinking={args.thinking}"
    )
    print(f"AT-SPI2 ready · DESKTOP_COORDS={pyatspi.DESKTOP_COORDS}")

    launcher = DesktopAppLauncher()
    calc = launcher.match("calculator")
    print(f"Desktop app launcher ready · match('calculator') -> {calc['name'] if calc else None}")

    key_set = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    print(f"Physical typing target · {typing_cps():g} characters/s")
    groq_set = bool(os.environ.get("GROQ_API_KEY", "").strip())
    or_set = bool(os.environ.get("OPENROUTER_API_KEY", "").strip())
    cg_status = ChatGPTAuthManager().status()
    if cg_status["signed_in"]:
        who = cg_status["email"] or cg_status["name"] or cg_status["auth_mode"]
        print(f"ChatGPT / Terra: SIGNED IN ({who}, model={cg_status['model']})")
    else:
        print("ChatGPT / Terra: NOT SIGNED IN (launch Skydive or run --signin / /signin in pill)")
    print(f"GEMINI_API_KEY: {'SET' if key_set else 'MISSING (optional if signed in with ChatGPT)'}")
    print(
        f"GROQ_API_KEY: {'SET (primary fast-reflex: ' + GroqFastBrain().model + ')' if groq_set else 'NOT SET (using Gemini Live for reflexes)'}"
    )
    print(
        f"OPENROUTER_API_KEY: {'SET (free backup/strategist: ' + os.environ.get('OPENROUTER_MODEL', 'openrouter/free') + ')' if or_set else 'NOT SET (optional free backup)'}"
    )

    try:
        async with open_bridge(args.url) as bridge:
            await bridge.check()
            print(f"Skydive 2.0 overlay connected · {args.url}")
    except (OSError, WebSocketException, TimeoutError) as exc:
        print(f"Overlay offline ({type(exc).__name__}) · {args.url}")


async def run_connected_session(bridge: OverlayBridge, args: argparse.Namespace) -> None:
    # Show Skydive's live stationary virtual cursor with an initial breathing pulse at launch
    with suppress(Exception):
        await bridge.move(0.5, 0.16, label="Skydive", instant=False)
        await bridge.cursor_pulse(0.5, 0.16, active=False, color="sky")

    chatgpt_auth = ChatGPTAuthManager()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    wants_popup = bool(
        getattr(args, "signin", False)
        or (
            not chatgpt_auth.has_active_session()
            and not chatgpt_auth.popup_dismissed()
            and not os.environ.get("SKYDIVE_NO_SIGNIN_POPUP")
        )
    )

    # If neither ChatGPT sign-in nor Gemini key is present yet, show the Sign in with ChatGPT popup right away!
    if not api_key and not chatgpt_auth.has_active_session() and wants_popup:
        await bridge.pill("idle", "Sign in to continue")
        await show_signin_popup()
        wants_popup = False

    if not api_key and not chatgpt_auth.has_active_session():
        LOG.warning(
            "Neither ChatGPT sign-in nor GEMINI_API_KEY is active. Type /signin in the pill to sign in with ChatGPT."
        )
        await bridge.pill("idle", "Type /signin to connect")
        launcher = DesktopAppLauncher()
        async for ev in bridge.events():
            if ev[0] == "stop":
                await bridge.reset("stopped", "Stopped")
            elif ev[0] == "prompt":
                text = ev[1]
                low = text.casefold()
                if low == "/clear":
                    await bridge.clear()
                    continue
                if low in ("/signin", "/login", "/chatgpt"):
                    await show_signin_popup()
                    if chatgpt_auth.has_active_session():
                        break
                    await bridge.pill("idle", "Type /signin to connect")
                    continue
                if args.observe or not low.startswith(("open ", "launch ")):
                    await bridge.pill("idle", "Type /signin to connect")
                    continue
                entry = await asyncio.to_thread(launcher.match, text.split(maxsplit=1)[1])
                if entry:
                    await asyncio.to_thread(launcher.launch_entry, entry)
                    await bridge.pill("done", f"Opening {entry['name']}")
                else:
                    await bridge.pill("idle", "Type /signin to connect")
        if not chatgpt_auth.has_active_session():
            return

    brain = GeminiLiveBrain(
        bridge,
        api_key=api_key,
        model=args.model,
        voice=args.voice,
        thinking_level=args.thinking,
        enable_voice=not args.no_voice,
        enable_speaker=args.speak,
        enable_control=not args.observe,
        video_fps=args.fps,
        calibrate_clicks=args.calibrate_clicks,
        chatgpt_auth=chatgpt_auth,
    )
    brain_task = asyncio.create_task(brain.run(), name="gemini-brain")

    signin_popup_task: asyncio.Task | None = None
    if wants_popup:
        async def _launch_startup_signin() -> None:
            res = await show_signin_popup()
            brain.refresh_chatgpt_auth()
            if res.get("action") == "signed_in":
                await bridge.pill("done", f"Signed in · {brain._active_model_tag()}")
            else:
                await bridge.pill("listening" if not brain._mic_muted else "idle", brain._ready_pill_label())

        signin_popup_task = asyncio.create_task(_launch_startup_signin(), name="skydive-signin-popup")

    async def overlay_events() -> None:
        try:
            async for ev in bridge.events():
                if ev[0] == "stop":
                    await brain.emergency_stop()
                elif ev[0] == "prompt":
                    if ev[1].casefold() in (
                        "/stop",
                        "/voice",
                        "/mute",
                        "/clear",
                        "/model",
                        "/status",
                        "/signin",
                        "/login",
                        "/chatgpt",
                        "/signout",
                        "/logout",
                    ):
                        await brain.submit_text_prompt(ev[1])
                    else:
                        brain.schedule_prompt(ev[1])
        except WebSocketException:
            return

    events_task = asyncio.create_task(overlay_events(), name="overlay-events")
    try:
        done, pending = await asyncio.wait(
            (brain_task, events_task), return_when=asyncio.FIRST_COMPLETED
        )
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        first_exc: BaseException | None = None
        for t in done:
            if t.cancelled():
                continue
            exc = t.exception()
            if exc and first_exc is None and not isinstance(exc, asyncio.CancelledError):
                first_exc = exc
        if first_exc is not None:
            raise first_exc
    finally:
        if signin_popup_task is not None and not signin_popup_task.done():
            signin_popup_task.cancel()
            with suppress(Exception):
                await signin_popup_task
        await brain.shutdown()


async def serve(args: argparse.Namespace) -> None:
    if args.check:
        await run_check(args)
        return

    LOG.info("Skydive 2.0 Gemini Live backend ready · connecting to %s", args.url)
    delay = 0.5
    while True:
        try:
            async with open_bridge(args.url) as bridge:
                delay = 0.5
                LOG.info("Connected to Skydive 2.0 overlay at %s", args.url)
                await run_connected_session(bridge, args)
        except asyncio.CancelledError:
            raise
        except (WebSocketException, OSError, TimeoutError, ConnectionError) as exc:
            if delay == 0.5:
                LOG.warning("Waiting for Skydive 2.0 overlay (%s)", type(exc).__name__)
        await asyncio.sleep(delay)
        delay = min(3.0, delay * 1.8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Skydive 2.0 Gemini Live API backend")
    parser.add_argument("--url", default=OVERLAY_URL, help="Overlay WebSocket URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Gemini Live model name")
    parser.add_argument("--voice", default=DEFAULT_VOICE, help="Prebuilt Gemini Live voice name")
    parser.add_argument(
        "--thinking",
        choices=["minimal", "low", "medium", "high"],
        default=DEFAULT_THINKING if DEFAULT_THINKING in ("minimal", "low", "medium", "high") else "minimal",
        help="Reasoning depth (default: minimal for instant reflexes; use low/medium/high for deep tasks)",
    )
    parser.add_argument("--fps", type=float, default=0.5, help="Active screen capture FPS (default 0.5)")
    parser.add_argument("--no-voice", action="store_true", help="Disable PipeWire mic streaming")
    parser.add_argument("--speak", action="store_true", help="Enable spoken voice audio output (muted by default)")
    parser.add_argument("--observe", action="store_true", help="ScreenCast visual guidance only (no EIS input)")
    parser.add_argument(
        "--calibrate-clicks",
        action="store_true",
        default=os.environ.get("SKYDIVE_CALIBRATE_CLICKS", "").strip().lower() in ("1", "true", "yes"),
        help="Draw a 400ms red precision crosshair dot at the exact libei click coordinate",
    )
    parser.add_argument(
        "--signin",
        action="store_true",
        help="Open the Sign in with ChatGPT (GPT-6.1 Terra) popup immediately on launch",
    )
    parser.add_argument("--check", action="store_true", help="Verify Fedora dependencies, portals, audio, and overlay")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    loop = asyncio.get_running_loop()
    current = asyncio.current_task()
    assert current is not None
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, current.cancel)
    await serve(args)


if __name__ == "__main__":
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    except Exception as exc:
        raise SystemExit(f"{type(exc).__name__}: {exc}") from None
