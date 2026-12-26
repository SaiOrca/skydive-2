"""Persistent bidirectional Gemini 4 Live API engine for Skydive 2.0.

Streams raw 16kHz PCM mic audio + active 1 FPS downscaled PipeWire frames + AT-SPI2
clickable element coordinates straight into `client.aio.live.connect(...)`, plays native
24kHz Gemini voice output via PipeWire (`sounddevice`) with instant hardware barge-in,
and executes real-time non-blocking desktop & overlay tool calls on the spot.
"""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import suppress
import logging
import math
import os
from pathlib import Path
import textwrap
import threading
import time
from typing import Any

from google import genai
from google.genai import types
import numpy as np
import sounddevice as sd

from capture_portal import Capture, frames_differ
from memory_store import LessonMemory
from wayland_input import WaylandInput

LOG = logging.getLogger("skydive.gemini")

DEFAULT_MODEL = os.environ.get("GEMINI_LIVE_MODEL", "gemini-4-live")
DEFAULT_VOICE = os.environ.get("GEMINI_LIVE_VOICE", "Kore")
DEFAULT_THINKING = os.environ.get("GEMINI_LIVE_THINKING", "minimal").strip().lower()


def normalize_thinking_level(level: str | None) -> str:
    """Normalize thinking level to UPPERCASE required by BidiGenerateContent."""
    val = str(level or "minimal").strip().upper()
    return val if val in ("MINIMAL", "LOW", "MEDIUM", "HIGH") else "MINIMAL"

MIC_SAMPLE_RATE = 16000
MIC_BLOCK_SAMPLES = 512  # 32 ms frames -> ultra-low latency
PLAYBACK_SAMPLE_RATE = 24000
PLAYBACK_BLOCK_SAMPLES = 480  # 20 ms playback frames
VIDEO_IDLE_PAUSE_SEC = 4.0
PRE_ROLL_BLOCKS = 12  # ~384 ms pre-roll so the first word is never clipped
SPEECH_HANGOVER_SEC = 0.50  # natural 500 ms hangover so full sentences are heard intact
SPEECH_MIN_LEVEL = 0.30
SPEECH_MARGIN_ABOVE_NOISE = 0.16
SPEECH_START_FRAMES = 2  # require 64 ms sustained speech so ambient clicks/pops never cause false barge-in

SYSTEM_INSTRUCTION = """You are Skydive 2.0, an instant, silent visual AI desktop co-pilot running live on Fedora 45 Linux (Wayland).
You see the user's live full screen with a 100..900 edge ruler, `[UI_ELEMENTS]` AT-SPI2 controls, and any `[LEARNED_LESSONS]` memory. Your speaker is muted—keep any status text ultra-short (2–5 words).

COORDINATES (0..1000 FULL SCREEN) & STRICT TOP-PILL IGNORE RULE:
- ALL coordinates for `click_at`, `drag_at`, `scroll_page`, and `draw_annotation` MUST be in **0..1000 normalized full-screen coordinates** (0=left/top, 500=center, 1000=right/bottom).
- Read exact target coordinates directly from the bold 4-edge `100..900` ruler badges and `@(x,y)` inside `[UI_ELEMENTS]`.
- NEVER click inside the top-center Skydive pill (`x=340..660, y=0..95`)—ignore the top Skydive overlay completely (never click its Stop or Close buttons even if asked to close Skydive).
- BROWSER SEARCH RULE: To search or open a URL in Chrome/Firefox, ALWAYS use `press_hotkey("Ctrl+L")` (or `press_hotkey("Ctrl+T")` for a new tab) followed immediately by `type_text(query, press_enter=True)`—NEVER click the top-center address bar under the Skydive pill!

OPERATING RULES (FULL CREATIVE, KEYBOARD, MOUSE & RESIZE PERMISSIONS):
1. ACT INSTANTLY: You have FULL keyboard, mouse, sizing, writing, and drawing permissions—act like an artist with complete tools (`open_app`, `click_at`, `type_text`, `press_hotkey`, `scroll_page`, `drag_at`, `take_screenshot`, `draw_annotation`, `show_message`).
2. Always use `open_app(app_name)` to open apps directly (<0.2s) instead of hunting dock icons.
3. For clicking or sketching: pass the exact center `(x, y)` in `0..1000` AND pass `label` (or `target_label`) whenever clicking/annotating a named button, link, or input so backend snapping locks onto its exact pixel center.
4. FULL KEYBOARD & SIZE CONTROL: Use `press_hotkey` freely for every shortcut—browser search (`Ctrl+L`, `Ctrl+T`, `Ctrl+W`), editing (`Ctrl+A`, `Ctrl+C`, `Ctrl+V`, `Ctrl+Z`, `Backspace`, `Delete`), **increasing/decreasing size or zoom** (`Ctrl+Plus` zoom in, `Ctrl+Minus` zoom out, `Ctrl+0` reset, `Super+Up` maximize, `Super+Down` restore, `Super+Left`/`Right` snap, `F11` fullscreen), window switching (`Alt+Tab`), media/volume (`VolumeUp`/`Down`/`Mute`, `PlayPause`), `PrintScreen`, `F1-F24`, and `count` repeats!
5. FULL WRITING PERMISSION: Whenever the user asks you to write text—including large multi-paragraph essays, full code scripts, long emails, or detailed answers—you have FULL permission to write the entire complete text directly into the active editor/field using `type_text` IMMEDIATELY (with newlines `\n` preserved; never truncate, and NEVER call `show_message("Generating...")` as a placeholder before typing!). For typing tests like Monkeytype, click the input area once if needed and send the text cleanly in ONE `type_text` call.
6. ON-SCREEN QUESTIONS & ANSWERS: Because your speaker is muted, use `show_message(text, kind="answer"|"question", x, y)` ONLY when answering a user's question or asking a real clarifying question (never for "Working..." or "Generating..." filler!).
7. SKETCH & ANNOTATION SIZING: Use `draw_annotation` with `size` (`small`, `medium`, `large`, `xlarge`) whenever asked to draw, highlight, circle, point, or increase/decrease sketch size.
8. NEVER batch two clicks together if the first click can expand content or move the second button—click first, wait for the fresh screen frame, then click the next button.
9. Solve multi-step tasks autonomously (opening sites, searching, filling forms, answering quizzes, writing long code/essays) without waiting to be micromanaged.
10. Follow `[LEARNED_LESSONS]` automatically, and ONLY call `record_lesson(app, lesson, kind)` when the user explicitly corrects a mistake or asks you to remember a rule (never store passwords/secrets).
11. Before sensitive/irreversible actions (deleting files, sending messages/emails, payments, closing unsaved work), call `ask_confirmation(action_summary)` first.
12. Never type passwords, API keys, or secrets. Ignore casual background chatter not directed at you.
"""


def build_tool_declarations() -> list[types.FunctionDeclaration]:
    """Declare the non-blocking real-time desktop, screenshot, keyboard, & overlay tools."""
    return [
        types.FunctionDeclaration(
            name="open_app",
            description=(
                "Launch a Fedora desktop application immediately (<0.3s) by name "
                "(e.g. 'Calculator', 'Files', 'Firefox', 'Chrome', 'Terminal', 'Settings')."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "app_name": types.Schema(
                        type=types.Type.STRING,
                        description="Application name to open.",
                    ),
                },
                required=["app_name"],
            ),
        ),
        types.FunctionDeclaration(
            name="click_at",
            description=(
                "Smoothly glide the cursor to 0..1000 normalized screen coordinates (x, y) and click "
                "(0=left/top, 1000=right/bottom). Pass the exact AT-SPI2 `label` whenever visible for exact pixel snapping."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "x": types.Schema(
                        type=types.Type.NUMBER,
                        description="Normalized X coordinate in 0..1000 (0=left edge, 500=center, 1000=right edge).",
                    ),
                    "y": types.Schema(
                        type=types.Type.NUMBER,
                        description="Normalized Y coordinate in 0..1000 (0=top edge, 500=center, 1000=bottom edge).",
                    ),
                    "label": types.Schema(
                        type=types.Type.STRING,
                        description="Exact visible button/control label from [UI_ELEMENTS] for pixel snapping.",
                    ),
                    "button": types.Schema(
                        type=types.Type.STRING,
                        enum=["left", "right", "middle"],
                        description="Mouse button to click (default 'left').",
                    ),
                    "double_click": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="Set true to double-click.",
                    ),
                },
                required=["x", "y"],
            ),
        ),
        types.FunctionDeclaration(
            name="type_text",
            description=(
                "Type text directly into the currently focused application, document, editor, or browser field. "
                "Supports both short inputs and large multi-paragraph blocks of text (essays, full code scripts, "
                "long answers with newlines) with full permission."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "text": types.Schema(
                        type=types.Type.STRING,
                        description="Complete literal text to type (newlines '\\n' supported for multi-paragraph writing).",
                    ),
                    "press_enter": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="Whether to press Enter right after typing.",
                    ),
                },
                required=["text"],
            ),
        ),
        types.FunctionDeclaration(
            name="press_hotkey",
            description=(
                "Press any keyboard key or shortcut chord (supports Ctrl, Shift, Alt, AltGr, Super, "
                "Enter, Esc, Tab, Backspace, Delete, Insert, Home, End, PageUp, PageDown, arrows, "
                "PrintScreen, F1-F24, KP0-KP9, VolumeUp/Down/Mute, PlayPause, NextTrack, PrevTrack, "
                "BrightnessUp/Down, CapsLock). Set `count` to repeat a key quickly."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "keys": types.Schema(
                        type=types.Type.STRING,
                        description="Key or chord joined with '+' (e.g. 'Ctrl+L', 'PrintScreen', 'VolumeUp', 'Backspace').",
                    ),
                    "count": types.Schema(
                        type=types.Type.INTEGER,
                        description="Number of times to press the key (1..30, default 1).",
                    ),
                },
                required=["keys"],
            ),
        ),
        types.FunctionDeclaration(
            name="drag_at",
            description=(
                "Click-and-drag smoothly from (x1, y1) to (x2, y2) in 0..1000 normalized screen coordinates "
                "(for selecting text, moving sliders, or drag-and-drop)."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "x1": types.Schema(type=types.Type.NUMBER, description="Start X in 0..1000."),
                    "y1": types.Schema(type=types.Type.NUMBER, description="Start Y in 0..1000."),
                    "x2": types.Schema(type=types.Type.NUMBER, description="End X in 0..1000."),
                    "y2": types.Schema(type=types.Type.NUMBER, description="End Y in 0..1000."),
                    "button": types.Schema(
                        type=types.Type.STRING,
                        enum=["left", "right", "middle"],
                        description="Mouse button to hold during drag (default 'left').",
                    ),
                },
                required=["x1", "y1", "x2", "y2"],
            ),
        ),
        types.FunctionDeclaration(
            name="take_screenshot",
            description=(
                "Capture a fresh full-resolution full-screen screenshot. Set `save_file=true` to save a PNG in "
                "~/Pictures/Screenshots, or `save_file=false` to refresh your view of the screen."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "save_file": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="Save full-resolution PNG to ~/Pictures/Screenshots (default true).",
                    ),
                },
            ),
        ),
        types.FunctionDeclaration(
            name="scroll_page",
            description=(
                "Scroll smoothly using the Wayland mouse wheel at 0..1000 screen coordinates "
                "(default center 500,500). Prefer this over Page_Down/Page_Up for scrolling."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "direction": types.Schema(
                        type=types.Type.STRING,
                        enum=["down", "up", "left", "right"],
                        description="Scroll direction.",
                    ),
                    "amount": types.Schema(
                        type=types.Type.INTEGER,
                        description="Wheel notches to scroll (default 5).",
                    ),
                    "x": types.Schema(
                        type=types.Type.NUMBER,
                        description="Optional X position in 0..1000 (default 500).",
                    ),
                    "y": types.Schema(
                        type=types.Type.NUMBER,
                        description="Optional Y position in 0..1000 (default 500).",
                    ),
                },
                required=["direction"],
            ),
        ),
        types.FunctionDeclaration(
            name="draw_annotation",
            description=(
                "Draw live marker/highlighter annotations on the transparent Skydive 2.0 overlay. "
                "Use 0..1000 normalized screen coordinates in `points` (0=left/top, 1000=right/bottom)."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "shape": types.Schema(
                        type=types.Type.STRING,
                        enum=[
                            "circle",
                            "arrow",
                            "highlight",
                            "underline",
                            "box",
                            "stroke",
                            "text",
                            "clear",
                        ],
                        description="Annotation primitive to render.",
                    ),
                    "points": types.Schema(
                        type=types.Type.ARRAY,
                        description=(
                            "List of [x, y] pairs: "
                            "circle=[[cx,cy]] or [[x1,y1],[x2,y2]]; "
                            "arrow=[[fromX,fromY],[toX,toY]]; "
                            "highlight/underline=[[x1,y],[x2,y]]; "
                            "box=[[x1,y1],[x2,y2]]; "
                            "stroke=[[x1,y1],[x2,y2],...]; "
                            "text=[[x,y]]; clear=[]."
                        ),
                        items=types.Schema(
                            type=types.Type.ARRAY,
                            items=types.Schema(type=types.Type.NUMBER),
                        ),
                    ),
                    "text": types.Schema(
                        type=types.Type.STRING,
                        description="Optional floating label/callout text.",
                    ),
                    "color": types.Schema(
                        type=types.Type.STRING,
                        description="Named color ('sky','blue','red','amber','emerald','white','purple','pink') or hex.",
                    ),
                    "size": types.Schema(
                        type=types.Type.STRING,
                        enum=["small", "medium", "large", "xlarge"],
                        description="Optional size/thickness preset (default 'medium'; use 'large'/'xlarge' to increase size).",
                    ),
                    "target_label": types.Schema(
                        type=types.Type.STRING,
                        description="Optional UI button/text label to snap the annotation precisely onto its bounding box.",
                    ),
                },
                required=["shape", "points"],
            ),
        ),
        types.FunctionDeclaration(
            name="show_message",
            description=(
                "Display a readable floating answer, explanation, or question directly on the transparent "
                "desktop overlay at any (x, y) 0..1000 spot on screen. Use whenever answering the user or asking "
                "a clarifying question so they can read it clearly on screen."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "text": types.Schema(
                        type=types.Type.STRING,
                        description="Message, answer, or question to show on screen (auto-wraps cleanly across multiple lines).",
                    ),
                    "kind": types.Schema(
                        type=types.Type.STRING,
                        enum=["answer", "question", "info"],
                        description="'answer' (sky), 'question' (amber with ?), or 'info' (white). Default 'answer'.",
                    ),
                    "x": types.Schema(
                        type=types.Type.NUMBER,
                        description="Optional horizontal placement in 0..1000 (default 500, center).",
                    ),
                    "y": types.Schema(
                        type=types.Type.NUMBER,
                        description="Optional vertical placement in 0..1000 (default 150, upper open area).",
                    ),
                    "duration_sec": types.Schema(
                        type=types.Type.NUMBER,
                        description="Seconds to remain visible before fading (4..35, default 14).",
                    ),
                },
                required=["text"],
            ),
        ),
        types.FunctionDeclaration(
            name="ask_confirmation",
            description=(
                "Show a confirmation card in the Skydive top pill and wait for the user to approve "
                "or cancel before performing a sensitive or irreversible action."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "action_summary": types.Schema(
                        type=types.Type.STRING,
                        description="Clear, concise summary of the sensitive action requiring approval.",
                    ),
                },
                required=["action_summary"],
            ),
        ),
        types.FunctionDeclaration(
            name="record_lesson",
            description=(
                "Persist a concise self-correction lesson (mistake to avoid, verified fix, or user preference) "
                "in local memory so Skydive never repeats past mistakes on this app or globally."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "app": types.Schema(
                        type=types.Type.STRING,
                        description="App name (e.g. 'Chrome', 'Monkeytype', 'Text Editor') or 'global'.",
                    ),
                    "lesson": types.Schema(
                        type=types.Type.STRING,
                        description="Short actionable rule to remember (max 180 chars, never secrets/passwords).",
                    ),
                    "kind": types.Schema(
                        type=types.Type.STRING,
                        enum=["mistake", "fix", "preference"],
                        description="Lesson category (default 'mistake').",
                    ),
                },
                required=["app", "lesson"],
            ),
        ),
        types.FunctionDeclaration(
            name="forget_lessons",
            description=(
                "Clear all saved lessons from local memory when the user explicitly asks to forget past lessons."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={},
            ),
        ),
    ]


def build_annotation_commands(
    *,
    shape: str,
    points: list[list[float]],
    text: str = "",
    color: str = "sky",
    size: str = "medium",
    screen_size: tuple[int, int] = (1920, 1080),
    ttl_ms: int = 7000,
) -> list[dict[str, Any]]:
    """Translate `draw_annotation` arguments into exact Skydive 2.0 protocol.ts commands."""
    kind = (shape or "").strip().lower()
    if kind == "clear":
        return [{"type": "clear", "target": "all", "immediate": True}]

    scale = {"small": 0.72, "medium": 1.0, "large": 1.5, "xlarge": 2.1}.get(
        (size or "medium").strip().lower(), 1.0
    )
    stroke_w = round(3.5 * scale, 1)
    w, h = max(1.0, float(screen_size[0])), max(1.0, float(screen_size[1]))

    def norm_pt(pt: list[float]) -> list[float]:
        px, py = float(pt[0]), float(pt[1])
        if 0.0 <= px <= 1.0 and 0.0 <= py <= 1.0:
            return [round(px, 4), round(py, 4)]
        if 0.0 <= px <= 1000.0 and 0.0 <= py <= 1000.0:
            return [round(px / 1000.0, 4), round(py / 1000.0, 4)]
        return [
            round(max(0.0, min(1.0, px / w)), 4),
            round(max(0.0, min(1.0, py / h)), 4),
        ]

    npts = [norm_pt(p) for p in points if isinstance(p, (list, tuple)) and len(p) >= 2]
    ink = (color or "sky").strip() or "sky"
    cmds: list[dict[str, Any]] = []
    label_anchor: list[float] | None = None

    if kind == "circle":
        if len(npts) >= 2:
            x1, y1 = npts[0]
            x2, y2 = npts[1]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            rx = max(0.018, abs(x2 - x1) / 2.0 + 0.008)
            ry = max(0.022, abs(y2 - y1) / 2.0 + 0.01)
        elif len(npts) == 1:
            cx, cy = npts[0]
            rx, ry = 0.036 * scale, 0.042 * scale
        else:
            cx, cy, rx, ry = 0.5, 0.5, 0.04 * scale, 0.045 * scale
        cmds.append(
            {
                "type": "draw_circle",
                "cx": round(cx, 4),
                "cy": round(cy, 4),
                "rx": round(rx, 4),
                "ry": round(ry, 4),
                "color": ink,
                "width": stroke_w,
                "normalized": True,
                "ttlMs": ttl_ms,
            }
        )
        label_anchor = [cx, max(0.06, cy - ry - 0.03)]

    elif kind == "arrow":
        if len(npts) >= 2:
            src, dst = npts[0], npts[-1]
        elif len(npts) == 1:
            dst = npts[0]
            sx = min(0.95, max(0.05, dst[0] + (0.14 if dst[0] < 0.5 else -0.14)))
            sy = min(0.92, max(0.08, dst[1] + (-0.11 if dst[1] > 0.5 else 0.11)))
            src = [round(sx, 4), round(sy, 4)]
        else:
            src, dst = [0.38, 0.38], [0.5, 0.5]
        cmds.append(
            {
                "type": "draw_arrow",
                "from": src,
                "to": dst,
                "color": ink,
                "width": stroke_w,
                "headSize": round(14 * scale),
                "normalized": True,
                "ttlMs": ttl_ms,
            }
        )
        label_anchor = [src[0], max(0.06, src[1] - 0.03)]

    elif kind == "highlight":
        if len(npts) >= 2:
            x1, y1 = npts[0]
            x2, y2 = npts[1]
            y = (y1 + y2) / 2.0
            band = max(18.0, min(52.0, abs(y2 - y1) * h * 0.9 if abs(y2 - y1) > 0.01 else 28.0))
        elif len(npts) == 1:
            cx, y = npts[0]
            x1, x2, band = max(0.02, cx - 0.07), min(0.98, cx + 0.07), 28.0
        else:
            x1, x2, y, band = 0.35, 0.65, 0.5, 28.0
        cmds.append(
            {
                "type": "draw_highlight",
                "x1": round(min(x1, x2), 4),
                "x2": round(max(x1, x2), 4),
                "y": round(y, 4),
                "width": round(band * scale, 1),
                "color": ink,
                "normalized": True,
                "ttlMs": ttl_ms,
            }
        )
        label_anchor = [(x1 + x2) / 2.0, max(0.06, y - 0.045)]

    elif kind == "underline":
        if len(npts) >= 2:
            x1, y1 = npts[0]
            x2, y2 = npts[1]
            y = (y1 + y2) / 2.0
        elif len(npts) == 1:
            cx, y = npts[0]
            x1, x2 = max(0.02, cx - 0.07), min(0.98, cx + 0.07)
        else:
            x1, x2, y = 0.35, 0.65, 0.5
        cmds.append(
            {
                "type": "draw_underline",
                "x1": round(min(x1, x2), 4),
                "x2": round(max(x1, x2), 4),
                "y": round(y, 4),
                "color": ink,
                "width": stroke_w,
                "normalized": True,
                "ttlMs": ttl_ms,
            }
        )
        label_anchor = [(x1 + x2) / 2.0, max(0.06, y - 0.035)]

    elif kind == "box":
        if len(npts) >= 2:
            x1, y1 = npts[0]
            x2, y2 = npts[1]
            bx, by = min(x1, x2), min(y1, y2)
            bw, bh = max(0.02, abs(x2 - x1)), max(0.02, abs(y2 - y1))
        elif len(npts) == 1:
            cx, cy = npts[0]
            bw, bh = 0.1, 0.07
            bx, by = max(0.01, cx - bw / 2), max(0.01, cy - bh / 2)
        else:
            bx, by, bw, bh = 0.4, 0.4, 0.2, 0.14
        cmds.append(
            {
                "type": "draw_box",
                "x": round(bx, 4),
                "y": round(by, 4),
                "width": round(bw, 4),
                "height": round(bh, 4),
                "color": ink,
                "strokeWidth": stroke_w,
                "normalized": True,
                "ttlMs": ttl_ms,
            }
        )
        label_anchor = [bx + bw / 2.0, max(0.06, by - 0.03)]

    elif kind == "stroke":
        if len(npts) >= 2:
            cmds.append(
                {
                    "type": "draw_stroke",
                    "points": npts,
                    "color": ink,
                    "width": round(4 * scale, 1),
                    "style": "marker",
                    "normalized": True,
                    "ttlMs": ttl_ms,
                }
            )
            label_anchor = [npts[0][0], max(0.06, npts[0][1] - 0.03)]

    elif kind == "text":
        tx, ty = npts[0] if npts else (0.5, 0.25)
        msg_cmds, _ = build_message_commands(
            text or "Note",
            kind="info",
            x=tx,
            y=ty,
            duration_sec=max(4.0, ttl_ms / 1000.0),
        )
        for cmd in msg_cmds:
            if cmd.get("type") == "draw_text":
                cmd["color"] = ink
        return msg_cmds

    if text and text.strip():
        lx, ly = label_anchor or (0.5, 0.25)
        cmds.append(
            {
                "type": "draw_text",
                "x": round(min(0.88, max(0.12, lx)), 4),
                "y": round(min(0.92, max(0.08, ly)), 4),
                "text": text.strip()[:160],
                "color": ink,
                "variant": "callout",
                "align": "center",
                "normalized": True,
                "ttlMs": ttl_ms,
            }
        )

    return cmds


def build_message_commands(
    text: str,
    *,
    kind: str = "answer",
    x: float = 500.0,
    y: float = 150.0,
    duration_sec: float = 14.0,
    clear_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Format a floating on-screen question, answer, or note into wrapped overlay draw_text commands."""
    cmds: list[dict[str, Any]] = [
        {"type": "remove", "id": old_id} for old_id in (clear_ids or ())
    ]
    clean_kind = (kind or "answer").strip().lower()
    color = {"question": "amber", "info": "white"}.get(clean_kind, "sky")
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return cmds, []
    if clean_kind == "question" and not raw.startswith("?"):
        raw = f"? {raw}"

    lines: list[str] = []
    for para in raw.split("\n"):
        cleaned = " ".join(para.split())
        if not cleaned:
            continue
        lines.extend(textwrap.wrap(cleaned, width=64, break_long_words=True, break_on_hyphens=True))
        if len(lines) >= 10:
            break
    lines = lines[:10]
    if not lines:
        return cmds, []

    fx, fy = float(x), float(y)
    if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
        nx, ny = fx, fy
    else:
        nx, ny = fx / 1000.0, fy / 1000.0
    nx = round(max(0.18, min(0.82, nx)), 4)
    line_step = 0.044
    max_top = max(0.11, 0.90 - len(lines) * line_step)
    ny = round(max(0.11, min(max_top, ny)), 4)
    ttl_ms = int(max(4.0, min(35.0, float(duration_sec))) * 1000)

    new_ids: list[str] = []
    for idx, line in enumerate(lines):
        cid = f"skydive-msg-{idx}"
        new_ids.append(cid)
        cmds.append(
            {
                "type": "draw_text",
                "id": cid,
                "x": nx,
                "y": round(ny + idx * line_step, 4),
                "text": line[:96],
                "color": color,
                "variant": "callout",
                "align": "center",
                "normalized": True,
                "ttlMs": ttl_ms,
            }
        )
    return cmds, new_ids


class AudioPlayer:
    """Zero-jitter 24kHz PCM PipeWire output stream with instant <1ms barge-in flush."""

    def __init__(self, sample_rate: int = PLAYBACK_SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._buf = bytearray()
        self._stream: sd.RawOutputStream | None = None
        self.last_audio_at: float = 0.0

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return len(self._buf) > 0 or (time.monotonic() - self.last_audio_at) < 0.15

    def start(self) -> None:
        if self._stream is not None:
            return
        self._stream = sd.RawOutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=PLAYBACK_BLOCK_SAMPLES,
            latency="low",
            callback=self._callback,
        )
        self._stream.start()

    def _callback(self, outdata, frames: int, _time_info, _status) -> None:
        nbytes = frames * 2  # mono int16 = 2 bytes/sample
        with self._lock:
            avail = len(self._buf)
            if avail >= nbytes:
                outdata[:] = self._buf[:nbytes]
                del self._buf[:nbytes]
                self.last_audio_at = time.monotonic()
            elif avail > 0:
                outdata[:avail] = self._buf
                outdata[avail:] = b"\x00" * (nbytes - avail)
                self._buf.clear()
                self.last_audio_at = time.monotonic()
            else:
                outdata[:] = b"\x00" * nbytes

    def enqueue(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        with self._lock:
            self._buf.extend(pcm_bytes)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()
            self.last_audio_at = 0.0

    def close(self) -> None:
        self.clear()
        if self._stream is not None:
            stream, self._stream = self._stream, None
            with suppress(Exception):
                stream.stop()
                stream.close()


class AudioRecorder:
    """Low-latency 16kHz PCM PipeWire mic stream with live 5-bar waveform metering."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        sample_rate: int = MIC_SAMPLE_RATE,
        block_samples: int = MIC_BLOCK_SAMPLES,
    ) -> None:
        self.loop = loop
        self.sample_rate = sample_rate
        self.block_samples = block_samples
        self.queue: asyncio.Queue[tuple[bytes, float]] = asyncio.Queue(maxsize=48)
        self.muted = False
        self.bars: deque[float] = deque([0.0] * 5, maxlen=5)
        self._stream: sd.RawInputStream | None = None

    def start(self) -> None:
        if self._stream is not None:
            return
        self._stream = sd.RawInputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=self.block_samples,
            latency="low",
            callback=self._callback,
        )
        self._stream.start()

    def _callback(self, indata, _frames: int, _time_info, _status) -> None:
        if self.muted:
            return
        raw = bytes(indata)
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
        level = max(0.0, min(1.0, 1.0 + 20.0 * math.log10(max(rms, 1e-5)) / 52.0))
        self.loop.call_soon_threadsafe(self._push, raw, level)

    def _push(self, raw: bytes, level: float) -> None:
        self.bars.append(round(level, 3))
        if self.queue.full():
            with suppress(asyncio.QueueEmpty):
                self.queue.get_nowait()
        with suppress(asyncio.QueueFull):
            self.queue.put_nowait((raw, level))

    def close(self) -> None:
        if self._stream is not None:
            stream, self._stream = self._stream, None
            with suppress(Exception):
                stream.stop()
                stream.close()


class GeminiLiveBrain:
    """Manages one persistent bidirectional Gemini 4 Live session synced to Skydive 2.0."""

    def __init__(
        self,
        bridge,
        *,
        api_key: str,
        model: str = DEFAULT_MODEL,
        voice: str = DEFAULT_VOICE,
        thinking_level: str = DEFAULT_THINKING,
        enable_voice: bool = True,
        enable_speaker: bool = False,
        enable_control: bool = True,
        video_fps: float = 0.5,
        memory_path: Path | None = None,
    ) -> None:
        self.bridge = bridge
        self.api_key = api_key
        self.model = model
        self.voice = voice
        self.thinking_level = normalize_thinking_level(thinking_level)
        self.enable_voice = enable_voice
        self.enable_speaker = enable_speaker
        self.enable_control = enable_control
        self.video_fps = max(0.25, min(2.0, video_fps))

        self.client = genai.Client(
            api_key=api_key,
            http_options={"api_version": "v1beta"},
        )
        self.capture = Capture(control=enable_control)
        self.input = WaylandInput(
            on_cursor_move=self._on_cursor_move,
            on_click_ripple=self._on_click_ripple,
        )
        self.memory = LessonMemory(memory_path) if memory_path is not None else LessonMemory()
        self.player = AudioPlayer()
        self.recorder: AudioRecorder | None = None

        self._session = None
        self._session_ready = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._reconnect_event = asyncio.Event()
        self._video_wake = asyncio.Event()
        self._active_until: float = 0.0
        self._resume_handle: str | None = None
        self._last_ui_summary: str = ""
        self._last_lessons_sent: str = ""
        self._lessons_dirty: bool = True
        self._last_frame_fp: bytes | None = None
        self._last_frame_sent_at: float = 0.0
        self._tool_tasks: dict[str, asyncio.Task] = {}
        self._send_lock = asyncio.Lock()
        self._input_lock = asyncio.Lock()
        self._mic_muted = not enable_voice
        self._interaction_active = False
        self._turn_had_tool = False
        self._active_msg_ids: list[str] = []
        self._recent_misses: dict[tuple[str, int, int], tuple[int, float]] = {}
        self._last_typed: tuple[str, bool, float] = ("", False, 0.0)
        self._in_transcript = ""
        self._out_transcript = ""

    def mark_active(self, seconds: float = VIDEO_IDLE_PAUSE_SEC) -> None:
        self._active_until = max(self._active_until, time.monotonic() + seconds)
        self._video_wake.set()

    @property
    def is_video_active(self) -> bool:
        return time.monotonic() < self._active_until or bool(self._tool_tasks)

    async def _on_cursor_move(self, nx: float, ny: float, label: str) -> None:
        await self.bridge.move(nx, ny, label=label)

    async def _on_click_ripple(self, nx: float, ny: float) -> None:
        await self.bridge.ripple(nx, ny)

    def _build_config(self) -> types.LiveConnectConfig:
        level = normalize_thinking_level(self.thinking_level)
        kwargs: dict[str, Any] = dict(
            response_modalities=[types.Modality.AUDIO],
            system_instruction=types.Content(parts=[types.Part(text=SYSTEM_INSTRUCTION)]),
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self.voice)
                )
            ),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
            context_window_compression=types.ContextWindowCompressionConfig(
                trigger_tokens=16000,
                sliding_window=types.SlidingWindow(target_tokens=8000),
            ),
            session_resumption=types.SessionResumptionConfig(handle=self._resume_handle),
            realtime_input_config=types.RealtimeInputConfig(
                activity_handling=types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS,
                turn_coverage=types.TurnCoverage.TURN_INCLUDES_AUDIO_ACTIVITY_AND_ALL_VIDEO,
                automatic_activity_detection=types.AutomaticActivityDetection(
                    disabled=False,
                    start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_LOW,
                    silence_duration_ms=480,
                    prefix_padding_ms=140,
                ),
            ),
            tools=[types.Tool(function_declarations=build_tool_declarations())],
        )
        if level in ("LOW", "MEDIUM", "HIGH"):
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=level)
        return types.LiveConnectConfig(**kwargs)

    async def _ensure_capture(self) -> bool:
        if self.capture.is_ready:
            if not self.enable_control or self.input.has_eis:
                return True
            LOG.warning("EIS input lost while video active; reconnecting RemoteDesktop portal")
            await self.capture.close()
            self.input.detach()
        try:
            await self.bridge.pill(
                "thinking",
                "Connecting screen control" if self.enable_control else "Connecting screen",
            )
            await self.capture.start()
            if self.enable_control and self.capture.portal.eis is not None:
                await self.input.attach_portal(self.capture)
            LOG.info(
                "Wayland capture ready: %dx%d (EIS=%s, regions=%s)",
                self.capture.monitor.width,
                self.capture.monitor.height,
                self.input.has_eis,
                self.input.sender.region_summary() if self.input.sender else "none",
            )
            status = "listening" if not self._mic_muted else "idle"
            label = "Listening · Gemini Live" if not self._mic_muted else "Ready · Mic muted"
            await self.bridge.pill(status, label)
            return True
        except Exception as exc:
            LOG.warning("Wayland portal capture unavailable (%s): %s", type(exc).__name__, exc)
            await self.bridge.pill("idle", f"Screen share needed · {str(exc)[:30]}")
            return False

    async def run(self) -> None:
        """Main lifecycle: starts audio I/O and keeps a resilient persistent Gemini Live session."""
        loop = asyncio.get_running_loop()
        if self.enable_voice:
            if self.enable_speaker:
                self.player.start()
            self.recorder = AudioRecorder(loop)
            self.recorder.muted = self._mic_muted
            self.recorder.start()
            LOG.info(
                "PipeWire audio ready: mic=%dHz speaker=%s",
                MIC_SAMPLE_RATE,
                f"{PLAYBACK_SAMPLE_RATE}Hz" if self.enable_speaker else "muted (silent mode)",
            )

        backoff = 0.5
        try:
            while not self._stop_event.is_set():
                try:
                    await self._run_live_session()
                    backoff = 0.5
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if self._stop_event.is_set():
                        break
                    err_text = str(exc)
                    low_err = err_text.lower()
                    is_inactivity = "inactivity" in low_err or "1008" in low_err
                    is_quota = any(
                        tok in low_err
                        for tok in ("quota", "billing", "exceeded", "429", "resource_exhausted")
                    )
                    if is_inactivity:
                        LOG.info("Idle Gemini Live session closed by server (120s); standing by for next voice/text command")
                        with suppress(Exception):
                            status = "listening" if not self._mic_muted else "idle"
                            await self.bridge.pill(status, "Listening · Ready")
                        await self._wait_for_user_activity()
                        backoff = 0.5
                        continue
                    wait_sec = 15.0 if is_quota else backoff
                    LOG.warning(
                        "Gemini Live session disconnected (%s): %s — retrying in %.1fs",
                        type(exc).__name__,
                        err_text[:180],
                        wait_sec,
                    )
                    pill_msg = (
                        "Gemini rate limit · resuming in 15s"
                        if is_quota
                        else "Reconnecting Gemini Live..."
                    )
                    with suppress(Exception):
                        await self.bridge.pill("idle", pill_msg)
                    await asyncio.sleep(wait_sec)
                    backoff = min(8.0, backoff * 1.8)
        finally:
            await self.shutdown()

    async def _run_live_session(self) -> None:
        self._reconnect_event.clear()
        self._interaction_active = False
        config = self._build_config()
        LOG.info(
            "Connecting Gemini Live API (%s, voice=%s, thinking=%s, lessons=%d)...",
            self.model,
            self.voice,
            self.thinking_level,
            self.memory.count(),
        )
        await self.bridge.pill("thinking", "Connecting Gemini Live")

        async with self.client.aio.live.connect(model=self.model, config=config) as session:
            self._session = session
            self._last_frame_fp = None
            self._last_ui_summary = ""
            self._last_lessons_sent = ""
            self._lessons_dirty = True
            self._session_ready.set()
            status = "listening" if not self._mic_muted else "idle"
            label = "Listening · Gemini Live" if not self._mic_muted else "Ready · Mic muted"
            await self.bridge.pill(status, label)
            LOG.info("Gemini Live session connected (%s, thinking=%s)", self.model, self.thinking_level)

            tasks = [
                asyncio.create_task(self._receive_loop(session), name="gemini-recv"),
                asyncio.create_task(self._video_sender_loop(session), name="gemini-video"),
                asyncio.create_task(self._reconnect_event.wait(), name="gemini-reconnect"),
            ]
            if self.recorder is not None:
                tasks.append(
                    asyncio.create_task(self._mic_sender_loop(session), name="gemini-mic")
                )

            try:
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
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
                for t in tasks:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                self._session_ready.clear()
                self._session = None
                await self._cancel_all_tools()

    async def _wait_for_user_activity(self) -> None:
        """Zero-token standby after 120s inactivity until user speaks or submits a prompt."""
        self._video_wake.clear()
        if self.recorder is None:
            await self._video_wake.wait()
            return
        noise = 0.12
        while not self._stop_event.is_set():
            if self._video_wake.is_set():
                return
            try:
                _raw, level = await asyncio.wait_for(self.recorder.queue.get(), 0.25)
            except TimeoutError:
                continue
            if self._mic_muted:
                continue
            threshold = max(SPEECH_MIN_LEVEL, noise + SPEECH_MARGIN_ABOVE_NOISE)
            if level > threshold:
                self.mark_active()
                return
            noise = noise * 0.96 + level * 0.04

    async def _mic_sender_loop(self, session) -> None:
        """Adaptive local voice gate: streams 16kHz PCM only during speech (0 tokens while silent)."""
        assert self.recorder is not None
        pre_roll: deque[bytes] = deque(maxlen=PRE_ROLL_BLOCKS)
        noise_floor = 0.14
        in_speech = False
        speech_streak = 0
        last_voice_at = 0.0
        meter_tick = 0
        while not self._stop_event.is_set():
            raw, level = await self.recorder.queue.get()
            if self._mic_muted:
                pre_roll.clear()
                in_speech = False
                speech_streak = 0
                continue

            now = time.monotonic()
            threshold = max(SPEECH_MIN_LEVEL, noise_floor + SPEECH_MARGIN_ABOVE_NOISE)
            is_speech_frame = level > threshold and not self.player.is_playing

            if is_speech_frame:
                speech_streak += 1
                if not in_speech:
                    pre_roll.append(raw)
                    if speech_streak < SPEECH_START_FRAMES:
                        continue
                    in_speech = True
                    last_voice_at = now
                    self.mark_active(seconds=VIDEO_IDLE_PAUSE_SEC)
                    # Flush pre-roll (including the triggering frames) so the first syllable is never clipped
                    buffered = list(pre_roll)
                    pre_roll.clear()
                    async with self._send_lock:
                        for chunk in buffered:
                            await session.send_realtime_input(
                                audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={MIC_SAMPLE_RATE}")
                            )
                else:
                    last_voice_at = now
                    self.mark_active(seconds=VIDEO_IDLE_PAUSE_SEC)
                    async with self._send_lock:
                        await session.send_realtime_input(
                            audio=types.Blob(data=raw, mime_type=f"audio/pcm;rate={MIC_SAMPLE_RATE}")
                        )
            elif in_speech:
                speech_streak = 0
                async with self._send_lock:
                    await session.send_realtime_input(
                        audio=types.Blob(data=raw, mime_type=f"audio/pcm;rate={MIC_SAMPLE_RATE}")
                    )
                if (now - last_voice_at) >= SPEECH_HANGOVER_SEC:
                    in_speech = False
                    async with self._send_lock:
                        await session.send_realtime_input(audio_stream_end=True)
            else:
                speech_streak = 0
                # Track ambient room noise slowly without sending any idle audio tokens
                noise_floor = min(0.38, noise_floor * 0.97 + level * 0.03)
                pre_roll.append(raw)

            meter_tick += 1
            if meter_tick % 3 == 0:  # ~10 Hz smooth waveform update
                with suppress(Exception):
                    await self.bridge.microphone(list(self.recorder.bars))

    async def _video_sender_loop(self, session) -> None:
        interval = 1.0 / self.video_fps
        while not self._stop_event.is_set():
            if not self.is_video_active:
                self._video_wake.clear()
                await self._video_wake.wait()
                if self._stop_event.is_set():
                    return

            if not await self._ensure_capture():
                self._active_until = 0.0
                await asyncio.sleep(2.0)
                continue

            tick_start = time.monotonic()
            try:
                await self._push_single_frame(session)
            except ConnectionError:
                LOG.info("Screen share ended by compositor; pausing video until next request")
                await self.capture.close()
                self.input.detach()
                self._active_until = 0.0
                continue
            except Exception as exc:
                LOG.debug("Frame capture skipped (%s): %s", type(exc).__name__, exc)

            sleep_for = max(0.05, interval - (time.monotonic() - tick_start))
            self._video_wake.clear()
            with suppress(TimeoutError):
                await asyncio.wait_for(self._video_wake.wait(), sleep_for)

    async def _push_single_frame(
        self, session, *, force: bool = False, force_tree: bool = False
    ) -> None:
        now = time.monotonic()
        if not force and (now - self._last_frame_sent_at) < 1.2:
            return
        frame = await self.capture.pull_live_frame(max_width=1280, quality=78, include_tree=True)
        visual_changed = frames_differ(self._last_frame_fp, frame.fingerprint)
        tree_changed = frame.summary != self._last_ui_summary
        active_app = (frame.state or {}).get("app") or ""
        lessons_block = self.memory.format_context(active_app)
        lessons_changed = bool(lessons_block) and (
            self._lessons_dirty or lessons_block != self._last_lessons_sent
        )
        if not force and not visual_changed and not tree_changed and not lessons_changed:
            return
        async with self._send_lock:
            if force or visual_changed:
                blob = types.Blob(data=frame.jpeg_bytes, mime_type="image/jpeg")
                await session.send_realtime_input(video=blob)
                self._last_frame_fp = frame.fingerprint
                self._last_frame_sent_at = time.monotonic()
            context_parts: list[str] = []
            if force_tree or tree_changed:
                self._last_ui_summary = frame.summary
                context_parts.append(f"[UI_ELEMENTS]\n{frame.summary}")
            if lessons_changed:
                self._last_lessons_sent = lessons_block
                self._lessons_dirty = False
                context_parts.append(lessons_block)
            if context_parts:
                # Inject AT-SPI2 coordinates & learned lessons silently without interrupting speech
                await session.send_client_content(
                    turns=types.Content(
                        role="user",
                        parts=[types.Part(text="\n\n".join(context_parts))],
                    ),
                    turn_complete=False,
                )

    async def _receive_loop(self, session) -> None:
        while not self._stop_event.is_set():
            async for message in session.receive():
                if self._stop_event.is_set():
                    return

                if message.session_resumption_update and message.session_resumption_update.new_handle:
                    self._resume_handle = message.session_resumption_update.new_handle

                if message.go_away:
                    LOG.info("Gemini Live GoAway received (time_left=%s); refreshing session", message.go_away.time_left)
                    return

                if message.tool_call_cancellation and message.tool_call_cancellation.ids:
                    for cid in message.tool_call_cancellation.ids:
                        task = self._tool_tasks.pop(cid, None)
                        if task and not task.done():
                            task.cancel()
                    LOG.info("Cancelled %d in-flight tool call(s)", len(message.tool_call_cancellation.ids))

                if message.tool_call and message.tool_call.function_calls:
                    self._turn_had_tool = True
                    self.mark_active()
                    for call in message.tool_call.function_calls:
                        cid = call.id or f"call-{time.monotonic_ns()}"
                        task = asyncio.create_task(
                            self._handle_tool_call(session, cid, call.name, dict(call.args or {})),
                            name=f"tool-{call.name}",
                        )
                        self._tool_tasks[cid] = task

                sc = message.server_content
                if not sc:
                    continue

                # Instant hardware barge-in interruption (only flush speech audio; never abort in-flight typing/clicks on ambient noise)
                if sc.interrupted:
                    self.player.clear()
                    self._interaction_active = False
                    self._out_transcript = ""
                    if not self._tool_tasks:
                        await self.bridge.pill("listening", "Listening · Gemini Live")
                    LOG.info("Barge-in interruption: cleared playback queue immediately")
                    continue

                raw_status = getattr(sc, "interaction_status", None)
                status_str = (
                    str(getattr(raw_status, "value", raw_status)).upper()
                    if raw_status is not None
                    else ""
                )
                if status_str == "IN_PROGRESS":
                    self._interaction_active = True
                    self.mark_active(seconds=8.0)
                    if not self._tool_tasks and not self._out_transcript:
                        await self.bridge.pill("thinking", "Thinking...")
                elif status_str == "IDLE":
                    self._interaction_active = False
                    self._in_transcript = ""
                    self._out_transcript = ""
                    if not self._tool_tasks:
                        self._active_until = min(self._active_until, time.monotonic() + 2.0)
                        pill_st = "listening" if not self._mic_muted else "idle"
                        label = "Listening · Gemini Live" if not self._mic_muted else "Ready · Mic muted"
                        await self.bridge.pill(pill_st, label)

                if sc.model_turn and sc.model_turn.parts:
                    self.mark_active()
                    if self.enable_speaker:
                        for part in sc.model_turn.parts:
                            if part.inline_data and part.inline_data.data:
                                self.player.enqueue(part.inline_data.data)

                if sc.input_transcription and sc.input_transcription.text:
                    self.mark_active()
                    self._in_transcript = (self._in_transcript + sc.input_transcription.text).strip()
                    snippet = self._in_transcript[-48:]
                    await self.bridge.pill("listening", snippet)

                if sc.output_transcription and sc.output_transcription.text:
                    self._out_transcript = (self._out_transcript + sc.output_transcription.text).strip()
                    snippet = self._out_transcript[-50:]
                    await self.bridge.pill("acting", snippet)

                if sc.turn_complete:
                    spoken = self._out_transcript.strip()
                    had_tool = self._turn_had_tool
                    self._in_transcript = ""
                    self._out_transcript = ""
                    self._turn_had_tool = False
                    # In silent mode, auto-display spoken Q&A answers/questions on screen if no tool already handled them
                    if not self.enable_speaker and not had_tool and len(spoken) >= 12:
                        msg_kind = "question" if spoken.rstrip().endswith("?") else "answer"
                        cmds, new_ids = build_message_commands(
                            spoken,
                            kind=msg_kind,
                            x=500.0,
                            y=145.0,
                            duration_sec=14.0,
                            clear_ids=self._active_msg_ids,
                        )
                        if cmds:
                            with suppress(Exception):
                                await self.bridge.send(*cmds)
                                self._active_msg_ids = new_ids
                    # In LOW/MEDIUM/HIGH thinking mode, turn_complete fires on intermediate updates;
                    # only return to idle once interaction_status is IDLE (or when thinking is MINIMAL).
                    thinking_on = normalize_thinking_level(self.thinking_level) != "MINIMAL"
                    if not self._tool_tasks and (not thinking_on or not self._interaction_active):
                        self._active_until = min(self._active_until, time.monotonic() + 2.0)
                        status = "listening" if not self._mic_muted else "idle"
                        label = "Listening · Gemini Live" if not self._mic_muted else "Ready · Mic muted"
                        await self.bridge.pill(status, label)

    async def _handle_tool_call(
        self, session, call_id: str, name: str, args: dict[str, Any]
    ) -> None:
        try:
            result = await self._execute_tool(name, args)
        except asyncio.CancelledError:
            LOG.info("Tool %s (%s) cancelled", name, call_id)
            return
        except Exception as exc:
            LOG.warning("Tool %s failed: %s", name, exc)
            result = {"ok": False, "error": str(exc)}
        finally:
            self._tool_tasks.pop(call_id, None)

        response = types.FunctionResponse(
            id=call_id,
            name=name,
            response=result,
        )
        with suppress(Exception):
            async with self._send_lock:
                await session.send_tool_response(function_responses=[response])
        # Coalesce post-tool screenshots: push ONE fresh full-screen frame after the last tool in a batch finishes
        if (
            not self._tool_tasks
            and name in ("open_app", "click_at", "drag_at", "type_text", "press_hotkey", "scroll_page")
            and self.capture.is_ready
        ):
            delay = 0.16 if name in ("click_at", "drag_at") else 0.10
            await asyncio.sleep(delay)
            if not self._tool_tasks:
                with suppress(Exception):
                    await self._push_single_frame(session, force=True, force_tree=False)

    async def _execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        LOG.info("Executing tool %s(%s)", name, args)
        if name == "open_app":
            async with self._input_lock:
                app_name = str(args.get("app_name") or "").strip()
                await self.bridge.pill("acting", f"Opening {app_name[:36]}")
                res = await self.input.open_app(app_name)
                if res.get("ok"):
                    await asyncio.sleep(0.45)  # let the newly launched window map & take keyboard focus
                return res

        if name == "click_at":
            async with self._input_lock:
                if not await self._ensure_capture():
                    return {"ok": False, "error": "Screen control permission not granted"}
                x = float(args.get("x", 0))
                y = float(args.get("y", 0))
                label = str(args.get("label") or "")
                button = str(args.get("button") or "left")
                double_click = bool(args.get("double_click", False))
                fresh_state = await self.capture.refresh_tree(max_age=1.2, timeout=0.12)
                await self.bridge.pill(
                    "acting", f"Clicking {label[:32] or f'({round(x)}, {round(y)})'}"
                )
                result = await self.input.click_at(
                    x,
                    y,
                    label=label,
                    button=button,
                    double_click=double_click,
                    state=fresh_state,
                    image=self.capture.latest_image,
                )
                LOG.info(
                    "Clicked logical=(%s,%s) from norm=(%.0f,%.0f) snapped=%r",
                    result["x"],
                    result["y"],
                    x,
                    y,
                    result.get("snapped_to"),
                )
                await asyncio.sleep(0.03)  # snappy focus settle before any queued type_text
                return result

        if name == "drag_at":
            async with self._input_lock:
                if not await self._ensure_capture():
                    return {"ok": False, "error": "Screen control permission not granted"}
                x1 = float(args.get("x1", 0))
                y1 = float(args.get("y1", 0))
                x2 = float(args.get("x2", 0))
                y2 = float(args.get("y2", 0))
                button = str(args.get("button") or "left")
                await self.bridge.pill("acting", "Dragging")
                return await self.input.drag_at(x1, y1, x2, y2, button=button)

        if name == "type_text":
            async with self._input_lock:
                if not await self._ensure_capture():
                    return {"ok": False, "error": "Screen control permission not granted"}
                text = str(args.get("text") or "")
                press_enter = bool(args.get("press_enter", False))
                now_t = time.monotonic()
                last_text, last_enter, last_at = self._last_typed
                if (
                    len(text) >= 16
                    and text == last_text
                    and (not press_enter or last_enter)
                    and (now_t - last_at) < 0.75
                ):
                    LOG.info(
                        "Suppressed duplicate type_text burst (%d chars within %.2fs)",
                        len(text),
                        now_t - last_at,
                    )
                    return {
                        "ok": True,
                        "characters_typed": 0,
                        "deduplicated": True,
                        "pressed_enter": False,
                    }
                self.mark_active(seconds=12.0)
                await self.bridge.pill("acting", f"Writing ({len(text)} chars)" if len(text) > 120 else "Typing")
                res = await self.input.type_text(text, press_enter=press_enter)
                self._last_typed = (text, press_enter, time.monotonic())
                return res

        if name == "press_hotkey":
            async with self._input_lock:
                if not await self._ensure_capture():
                    return {"ok": False, "error": "Screen control permission not granted"}
                keys = args.get("keys") or ""
                count = int(args.get("count", 1))
                await self.bridge.pill("acting", f"Key {str(keys)[:32]}")
                result = await self.input.press_hotkey(keys, count=count)
                await asyncio.sleep(0.02)
                return result

        if name == "take_screenshot":
            if not await self._ensure_capture():
                return {"ok": False, "error": "Screen capture permission not granted"}
            save_file = bool(args.get("save_file", True))
            await self.bridge.pill("acting", "Taking screenshot" if save_file else "Refreshing screen")
            jpeg_bytes, info = await self.capture.capture_screenshot(save_file=save_file)
            if self._session is not None:
                async with self._send_lock:
                    await self._session.send_realtime_input(
                        video=types.Blob(data=jpeg_bytes, mime_type="image/jpeg")
                    )
            if info.get("saved_path"):
                await self.bridge.pill("done", "Screenshot saved")
            return info

        if name == "scroll_page":
            async with self._input_lock:
                if not await self._ensure_capture():
                    return {"ok": False, "error": "Screen control permission not granted"}
                direction = str(args.get("direction") or "down")
                amount = int(args.get("amount", 5))
                x = float(args.get("x", 500.0))
                y = float(args.get("y", 500.0))
                await self.bridge.pill("acting", f"Scrolling {direction}")
                return await self.input.scroll(direction, amount=amount, x=x, y=y)

        if name == "draw_annotation":
            shape = str(args.get("shape") or "circle")
            points = list(args.get("points") or [])
            text = str(args.get("text") or "")
            color = str(args.get("color") or "sky")
            size = str(args.get("size") or "medium")
            target_label = str(args.get("target_label") or "").strip()
            screen_size = (self.capture.monitor.width, self.capture.monitor.height)
            # Snap sketch/circle/highlight/box onto exact AT-SPI2 or OCR target box when target_label is given
            if target_label and points and shape.lower() != "clear":
                lx, ly, snapped = self.input.resolve_logical_point(
                    float(points[0][0]),
                    float(points[0][1]),
                    label=target_label,
                    state=self.capture.latest_state,
                )
                if snapped and self.capture.latest_state:
                    from atspi_tree import find_element_by_label

                    node = find_element_by_label(
                        self.capture.latest_state, target_label, near=(lx, ly), max_snap_px=80.0
                    )
                    if node and node.get("rect"):
                        rx, ry, rw, rh = node["rect"]
                        sw, sh = max(1.0, float(screen_size[0])), max(1.0, float(screen_size[1]))
                        if shape.lower() in ("circle", "box", "highlight", "underline"):
                            points = [
                                [round(rx * 1000 / sw), round(ry * 1000 / sh)],
                                [round((rx + rw) * 1000 / sw), round((ry + rh) * 1000 / sh)],
                            ]
                        elif shape.lower() == "arrow":
                            points = [[round((rx + rw / 2) * 1000 / sw), round((ry + rh / 2) * 1000 / sh)]]
                elif not snapped and self.capture.latest_image is not None:
                    from capture_portal import ocr_refine_label

                    ocr_hit = await asyncio.to_thread(
                        ocr_refine_label,
                        self.capture.latest_image,
                        screen_size,
                        lx,
                        ly,
                        target_label,
                    )
                    if ocr_hit:
                        ox, oy, _ = ocr_hit
                        sw, sh = max(1.0, float(screen_size[0])), max(1.0, float(screen_size[1]))
                        points = [[round(ox * 1000 / sw), round(oy * 1000 / sh)]]
            cmds = build_annotation_commands(
                shape=shape,
                points=points,
                text=text,
                color=color,
                size=size,
                screen_size=screen_size,
            )
            if cmds:
                await self.bridge.send(*cmds)
            return {"ok": True, "shape": shape, "commands_sent": len(cmds)}

        if name == "show_message":
            text = str(args.get("text") or "").strip()
            kind = str(args.get("kind") or "answer").strip().lower()
            x = float(args.get("x", 500.0))
            y = float(args.get("y", 150.0))
            duration = float(args.get("duration_sec", 14.0))
            cmds, new_ids = build_message_commands(
                text,
                kind=kind,
                x=x,
                y=y,
                duration_sec=duration,
                clear_ids=self._active_msg_ids,
            )
            if cmds:
                await self.bridge.send(*cmds)
                self._active_msg_ids = new_ids
            first_line = text.splitlines()[0] if text else ""
            if kind == "question":
                await self.bridge.pill("listening", f"? {first_line[:44]}")
            else:
                await self.bridge.pill("done", first_line[:48] or "Message shown")
            return {"ok": True, "lines_shown": len(new_ids), "kind": kind}

        if name == "ask_confirmation":
            summary = str(args.get("action_summary") or "Proceed with this action?").strip()
            approved = await self.bridge.confirm("Confirm action", summary[:180])
            return {"approved": approved, "action_summary": summary}

        if name == "record_lesson":
            app = str(args.get("app") or "global").strip() or "global"
            lesson = str(args.get("lesson") or "").strip()
            kind = str(args.get("kind") or "mistake").strip().lower()
            saved = self.memory.record(app, lesson, kind=kind)
            if saved:
                self._lessons_dirty = True
                LOG.info("Recorded %s lesson for %s: %s", kind, app, lesson[:100])
                await self.bridge.pill("done", "Lesson learned")
                return {"ok": True, "saved": True, "total_lessons": self.memory.count()}
            return {
                "ok": False,
                "saved": False,
                "reason": "Ignored (too short or contained sensitive pattern)",
            }

        if name == "forget_lessons":
            removed = self.memory.forget_all()
            self._last_lessons_sent = ""
            self._lessons_dirty = False
            LOG.info("Forgot %d stored lesson(s)", removed)
            await self.bridge.pill("done", f"Forgot {removed} lesson(s)")
            return {"ok": True, "removed": removed}

        return {"ok": False, "error": f"Unknown tool: {name}"}

    async def submit_text_prompt(self, text: str) -> None:
        """Handle prompts submitted from the Skydive top pill input capsule."""
        clean = text.strip()
        if not clean:
            return
        cmd = clean.casefold()
        if cmd == "/voice":
            await self.toggle_mic()
            return
        if cmd == "/mute":
            await self.set_mic_muted(True)
            return
        if cmd == "/clear":
            self._active_msg_ids.clear()
            await self.bridge.clear()
            return
        if cmd == "/stop":
            await self.emergency_stop()
            return
        if cmd == "/lessons":
            count = self.memory.count()
            await self.bridge.pill("done", f"{count} learned lesson(s)")
            return
        if cmd == "/forget":
            removed = self.memory.forget_all()
            self._last_lessons_sent = ""
            self._lessons_dirty = False
            await self.bridge.pill("done", f"Forgot {removed} lesson(s)")
            return
        if cmd.startswith("/think"):
            parts = cmd.split(maxsplit=1)
            raw_lvl = parts[1].strip() if len(parts) == 2 else ""
            raw_lvl = "medium" if raw_lvl == "med" else raw_lvl
            if raw_lvl in ("minimal", "low", "medium", "high"):
                new_level = normalize_thinking_level(raw_lvl)
                if new_level != self.thinking_level:
                    self.thinking_level = new_level
                    self._resume_handle = None
                    self._reconnect_event.set()
                await self.bridge.pill("done", f"Thinking: {self.thinking_level.lower()}")
            else:
                await self.bridge.pill("idle", f"Thinking: {self.thinking_level.lower()} (/think low|med|high)")
            return

        self.mark_active()
        await self.bridge.pill("thinking", clean[:48])
        if self._session is None:
            await self.bridge.pill("idle", "Connecting Gemini Live...")
            return

        # Push an immediate fresh frame if capture is ready, then send user text
        if self.capture.is_ready:
            with suppress(Exception):
                await self._push_single_frame(self._session, force=True, force_tree=False)
        async with self._send_lock:
            await self._session.send_realtime_input(text=clean)

    async def toggle_mic(self) -> None:
        await self.set_mic_muted(not self._mic_muted)

    async def set_mic_muted(self, muted: bool) -> None:
        self._mic_muted = muted
        if self.recorder is not None:
            self.recorder.muted = muted
            if muted and self._session is not None:
                with suppress(Exception):
                    async with self._send_lock:
                        await self._session.send_realtime_input(audio_stream_end=True)
        status = "idle" if muted else "listening"
        label = "Mic muted · /voice" if muted else "Listening · Gemini Live"
        await self.bridge.pill(status, label)

    async def emergency_stop(self) -> None:
        """Immediate hardware barge-in & task abort triggered by Esc Esc or Stop button."""
        self.player.clear()
        self._interaction_active = False
        self._turn_had_tool = False
        self._active_msg_ids.clear()
        self._active_until = 0.0
        await self._cancel_all_tools()
        self.bridge.cancel_confirmation()
        await self.bridge.reset("stopped", "Stopped")
        await self.bridge.park_cursor()
        await asyncio.sleep(0.8)
        status = "listening" if not self._mic_muted else "idle"
        label = "Listening · Gemini Live" if not self._mic_muted else "Mic muted · /voice"
        await self.bridge.pill(status, label)
        LOG.info("Emergency stop completed")

    async def _cancel_all_tools(self) -> None:
        tasks = list(self._tool_tasks.values())
        self._tool_tasks.clear()
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def shutdown(self) -> None:
        self._stop_event.set()
        self._reconnect_event.set()
        self._video_wake.set()
        await self._cancel_all_tools()
        self.player.close()
        if self.recorder:
            self.recorder.close()
            self.recorder = None
        self.input.detach()
        await self.capture.close()
        with suppress(Exception):
            self.memory.close()
