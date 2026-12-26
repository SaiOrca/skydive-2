"""Instant Fedora 45 Wayland execution: .desktop app launching (<0.3s) + libei EIS input.

Matches .desktop launchers via gtk-launch / gio launch with Super_L overview fallback,
and drives smooth minimum-jerk cursor glides synced to Skydive 2.0's overlay protocol.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
import ctypes as c
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Awaitable, Callable

from atspi_tree import Monitor, find_element_by_label

LOG = logging.getLogger("skydive.input")

P, I, U, B, D, S, T = (
    c.c_void_p,
    c.c_int,
    c.c_uint32,
    c.c_bool,
    c.c_double,
    c.c_char_p,
    c.c_uint64,
)
ABS, KEY, BUTTON, SCROLL = 2, 4, 32, 16
DISCONNECT, SEAT_ADDED, REMOVED, PAUSED, RESUMED = 2, 3, 6, 7, 8
EI_EVENT_KEYBOARD_MODIFIERS = 9

BTN_LEFT = 272
BTN_RIGHT = 273
BTN_MIDDLE = 274

KEYS: dict[str, int] = {
    "Super": 125,
    "Super_L": 125,
    "Super_R": 126,
    "Win": 125,
    "Cmd": 125,
    "Meta": 125,
    "Tab": 15,
    "Enter": 28,
    "Return": 28,
    "Escape": 1,
    "Esc": 1,
    "Up": 103,
    "Down": 108,
    "Left": 105,
    "Right": 106,
    "Backspace": 14,
    "BackSpace": 14,
    "Space": 57,
    "Spacebar": 57,
    "Delete": 111,
    "Del": 111,
    "Home": 102,
    "End": 107,
    "PageUp": 104,
    "PageDown": 109,
    "Insert": 110,
    "Print": 99,
    "PrintScreen": 99,
    "PrtSc": 99,
    "Snapshot": 99,
    "CapsLock": 58,
    "NumLock": 69,
    "ScrollLock": 70,
    "Pause": 119,
    "Menu": 127,
    "VolumeMute": 113,
    "Mute": 113,
    "VolumeDown": 114,
    "VolumeUp": 115,
    "NextTrack": 163,
    "PlayPause": 164,
    "PrevTrack": 165,
    "StopMedia": 166,
    "BrightnessDown": 224,
    "BrightnessUp": 225,
    "KPEnter": 96,
    "KPPlus": 78,
    "KPMinus": 74,
    "KPMultiply": 55,
    "KPDivide": 98,
    "KPDecimal": 83,
}
KEYS.update({f"F{i}": code for i, code in enumerate([*range(59, 69), 87, 88], 1)})
KEYS.update({f"F{i}": 170 + i for i in range(13, 25)})
KEYS.update({f"KP{i}": n for i, n in enumerate((82, 79, 80, 81, 75, 76, 77, 71, 72, 73))})

MODIFIERS: dict[str, int] = {
    "Ctrl": 29,
    "Control": 29,
    "Ctrl_L": 29,
    "Ctrl_R": 97,
    "Shift": 42,
    "Shift_L": 42,
    "Shift_R": 54,
    "Alt": 56,
    "Alt_L": 56,
    "AltGr": 100,
    "Alt_R": 100,
    "Super": 125,
    "Super_L": 125,
    "Super_R": 126,
    "Win": 125,
    "Cmd": 125,
    "Meta": 125,
}

SYMBOLS: dict[str, str] = {
    "Plus": "+",
    "Minus": "-",
    "Equal": "=",
    "Slash": "/",
    "Backslash": "\\",
    "Comma": ",",
    "Period": ".",
    "Semicolon": ";",
    "Quote": "'",
    "Grave": "`",
    "BracketLeft": "[",
    "BracketRight": "]",
    "Asterisk": "*",
    "Percent": "%",
    "Question": "?",
    "Colon": ":",
    "Underscore": "_",
    "At": "@",
}

SCROLL_DELTAS = {"up": (0, -120), "down": (0, 120), "left": (-120, 0), "right": (120, 0)}

APP_ALIASES: dict[str, tuple[str, ...]] = {
    "calc": ("calculator", "org.gnome.calculator"),
    "calculator": ("calculator", "org.gnome.calculator"),
    "files": ("files", "org.gnome.nautilus", "nautilus"),
    "file manager": ("files", "org.gnome.nautilus", "nautilus"),
    "terminal": ("terminal", "ptyxis", "org.gnome.ptyxis", "org.gnome.terminal", "gnome-terminal"),
    "console": ("terminal", "ptyxis", "org.gnome.console", "org.gnome.ptyxis"),
    "chrome": ("google chrome", "google-chrome", "chromium"),
    "google chrome": ("google chrome", "google-chrome"),
    "firefox": ("firefox", "org.mozilla.firefox"),
    "settings": ("settings", "org.gnome.settings"),
    "text editor": ("text editor", "org.gnome.texteditor", "gedit"),
    "notepad": ("text editor", "org.gnome.texteditor"),
    "vscode": ("visual studio code", "code"),
    "vs code": ("visual studio code", "code"),
    "code": ("visual studio code", "code"),
    "calendar": ("calendar", "org.gnome.calendar"),
    "clock": ("clocks", "org.gnome.clocks"),
    "clocks": ("clocks", "org.gnome.clocks"),
    "music": ("music", "rhythmbox", "spotify"),
    "system monitor": ("system monitor", "org.gnome.systemmonitor"),
}


def _desktop_dirs() -> list[Path]:
    home = Path.home()
    candidates = [
        home / ".local/share/applications",
        home / ".local/share/flatpak/exports/share/applications",
        Path("/usr/local/share/applications"),
        Path("/usr/share/applications"),
        Path("/var/lib/flatpak/exports/share/applications"),
    ]
    return [d for d in candidates if d.is_dir()]


def _parse_desktop_file(path: Path) -> dict | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    in_entry = False
    fields: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("["):
            in_entry = s == "[Desktop Entry]"
            continue
        if not in_entry or "=" not in s:
            continue
        key, val = s.split("=", 1)
        if key not in fields:
            fields[key.strip()] = val.strip()
    if fields.get("Type") != "Application":
        return None
    if fields.get("NoDisplay", "").lower() == "true" or fields.get("Hidden", "").lower() == "true":
        return None
    name = fields.get("Name", "").strip()
    if not name:
        return None
    exec_cmd = fields.get("Exec", "").strip()
    exec_bin = Path(exec_cmd.split()[0]).name if exec_cmd else ""
    keywords = [k.strip().casefold() for k in fields.get("Keywords", "").split(";") if k.strip()]
    return {
        "id": path.name,
        "stem": path.stem.casefold(),
        "path": path,
        "name": name,
        "name_cf": name.casefold(),
        "generic_cf": fields.get("GenericName", "").strip().casefold(),
        "exec_cf": exec_bin.casefold(),
        "keywords": keywords,
    }


class DesktopAppLauncher:
    """Sub-millisecond cached .desktop launcher index for Fedora 45."""

    def __init__(self) -> None:
        self._entries: list[dict] = []
        self._loaded_at: float = 0.0

    def _refresh(self, force: bool = False) -> list[dict]:
        now = time.monotonic()
        if not force and self._entries and (now - self._loaded_at) < 30.0:
            return self._entries
        seen_ids: set[str] = set()
        entries: list[dict] = []
        for directory in _desktop_dirs():
            try:
                paths = sorted(directory.glob("*.desktop"))
            except OSError:
                continue
            for p in paths:
                if p.name in seen_ids:
                    continue
                parsed = _parse_desktop_file(p)
                if parsed:
                    seen_ids.add(p.name)
                    entries.append(parsed)
        self._entries = entries
        self._loaded_at = now
        return entries

    def match(self, app_name: str) -> dict | None:
        query = " ".join(app_name.strip().strip(".!?").casefold().split())
        query = re.sub(r"^(?:open|launch|start)\s+(?:the\s+)?", "", query)
        query = re.sub(r"\s+app$", "", query).strip()
        if not query:
            return None

        # Handle "browser" -> user's default web browser via Gio
        if query in {"browser", "web browser", "default browser"}:
            with suppress(Exception):
                from gi.repository import Gio

                default_app = Gio.AppInfo.get_default_for_uri_scheme("https")
                if default_app and default_app.get_id():
                    target_id = default_app.get_id().casefold()
                    for entry in self._refresh():
                        if entry["id"].casefold() == target_id:
                            return entry

        entries = self._refresh()
        search_terms = [query, *APP_ALIASES.get(query, ())]
        best_score = 0
        best_entry: dict | None = None

        for entry in entries:
            score = 0
            last_seg = entry["stem"].split(".")[-1]
            for idx, term in enumerate(search_terms):
                bonus = 10 if idx == 0 else 0
                if term == entry["name_cf"] or term == entry["stem"] or term == last_seg:
                    score = max(score, 100 + bonus)
                elif term == entry["exec_cf"]:
                    score = max(score, 92 + bonus)
                elif term == entry["generic_cf"] and entry["generic_cf"]:
                    score = max(score, 84 + bonus)
                elif entry["name_cf"].startswith(term + " ") or entry["name_cf"].endswith(" " + term):
                    score = max(score, 78 + bonus)
                elif len(term) >= 3 and term in entry["name_cf"]:
                    score = max(score, 68 + bonus)
                elif len(term) >= 4 and term in entry["keywords"]:
                    score = max(score, 58 + bonus)
            if score > best_score:
                best_score = score
                best_entry = entry

        return best_entry if best_score >= 58 else None

    def launch_entry(self, entry: dict) -> str:
        gtk_launch = shutil.which("gtk-launch")
        gio = shutil.which("gio")
        if gtk_launch:
            subprocess.Popen(
                [gtk_launch, entry["id"]],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return "gtk-launch"
        if gio:
            subprocess.Popen(
                [gio, "launch", str(entry["path"])],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return "gio-launch"
        from gi.repository import Gio

        app = Gio.DesktopAppInfo.new_from_filename(str(entry["path"]))
        if not app or not app.launch([], Gio.AppLaunchContext()):
            raise RuntimeError(f"Could not launch {entry['name']}")
        return "gio-api"


def parse_hotkey(keys: str | list[str]) -> tuple[list[int], str]:
    """Parse hotkey string ('Ctrl+Shift+T', 'Alt+Tab') or list into (mod_codes, final_key)."""
    if isinstance(keys, list):
        raw_parts = [str(k).strip() for k in keys if str(k).strip()]
    else:
        cleaned = str(keys).strip()
        if cleaned == "+":
            raw_parts = ["Plus"]
        else:
            cleaned = re.sub(r"\s+\+\s+", "+", cleaned)
            if cleaned.endswith("++"):
                cleaned = cleaned[:-1] + "Plus"
            raw_parts = [p.strip() for p in cleaned.split("+") if p.strip()]
    if not raw_parts:
        raise ValueError("Empty hotkey")

    mod_lookup = {k.lower(): k for k in MODIFIERS}
    key_lookup = {k.lower(): k for k in KEYS}
    sym_lookup = {k.lower(): k for k in SYMBOLS}
    sym_by_char = {v: k for k, v in SYMBOLS.items()}

    normalized: list[str] = []
    for i, part in enumerate(raw_parts):
        low = part.lower().replace("_", "").replace("-", "")
        if low == "sysrq":
            raise PermissionError(f"System shortcut blocked: {keys!r}")
        if part.lower() in mod_lookup and i < len(raw_parts) - 1:
            canon = mod_lookup[part.lower()]
            if canon in ("Control", "Ctrl_L"):
                canon = "Ctrl"
            elif canon in ("Super_L", "Meta", "Win", "Cmd"):
                canon = "Super"
            elif canon == "Shift_L":
                canon = "Shift"
            elif canon == "Alt_L":
                canon = "Alt"
            normalized.append(canon)
        elif part.lower() in key_lookup:
            normalized.append(key_lookup[part.lower()])
        elif low in key_lookup:
            normalized.append(key_lookup[low])
        elif part.lower() in sym_lookup:
            normalized.append(sym_lookup[part.lower()])
        elif part in sym_by_char:
            normalized.append(sym_by_char[part])
        elif len(part) == 1 and part.isascii() and (part.isalnum() or part in SYMBOLS.values()):
            normalized.append(part.upper() if part.isalpha() else part)
        else:
            raise ValueError(f"Unsupported key token: {part!r}")

    mods_names = normalized[:-1]
    final = normalized[-1]
    if len(mods_names) > 3 or len(set(mods_names)) != len(mods_names):
        raise ValueError(f"Invalid modifiers in {keys!r}")
    if any(m not in MODIFIERS for m in mods_names):
        raise ValueError(f"Unknown modifier in {keys!r}")
    if (
        "Ctrl" in mods_names
        and "Alt" in mods_names
        and (final.startswith("F") or final in ("Delete", "Del", "Backspace"))
    ) or final.lower() == "sysrq":
        raise PermissionError(f"System shortcut blocked: {keys!r}")
    return [MODIFIERS[m] for m in mods_names], final


class Sender:
    """Asyncio-integrated libei EIS client for Fedora 45 Mutter/Wayland."""

    def __init__(self, fd: int, monitor: Monitor, mapping: str | None) -> None:
        self.monitor = monitor
        self.mapping = mapping
        self.seq = 0
        self.devices: set[int] = set()
        self.mods = (0, 0, 0, 0)
        self.loop = asyncio.get_running_loop()
        self.ready_event = asyncio.Event()
        self.lib = l = c.CDLL("libei.so.1")
        for name, ret, args in (
            ("new_sender", P, [P]),
            ("configure_name", None, [P, S]),
            ("setup_backend_fd", I, [P, I]),
            ("get_fd", I, [P]),
            ("dispatch", None, [P]),
            ("get_event", P, [P]),
            ("event_get_type", I, [P]),
            ("event_get_device", P, [P]),
            ("event_get_seat", P, [P]),
            ("seat_bind_capabilities", None, [P]),
            ("device_ref", P, [P]),
            ("device_unref", P, [P]),
            ("device_has_capability", B, [P, I]),
            ("device_start_emulating", None, [P, U]),
            ("device_stop_emulating", None, [P]),
            ("device_get_region", P, [P, c.c_size_t]),
            ("region_get_mapping_id", S, [P]),
            ("region_get_x", U, [P]),
            ("region_get_y", U, [P]),
            ("region_get_width", U, [P]),
            ("region_get_height", U, [P]),
            ("device_pointer_motion_absolute", None, [P, D, D]),
            ("device_button_button", None, [P, U, B]),
            ("device_scroll_discrete", None, [P, I, I]),
            ("device_keyboard_key", None, [P, U, B]),
            ("device_frame", None, [P, T]),
            ("now", T, [P]),
            ("device_keyboard_get_keymap", P, [P]),
            ("keymap_get_type", I, [P]),
            ("keymap_get_fd", I, [P]),
            ("keymap_get_size", c.c_size_t, [P]),
            ("event_keyboard_get_xkb_mods_depressed", U, [P]),
            ("event_keyboard_get_xkb_mods_latched", U, [P]),
            ("event_keyboard_get_xkb_mods_locked", U, [P]),
            ("event_keyboard_get_xkb_group", U, [P]),
            ("event_unref", P, [P]),
            ("unref", P, [P]),
        ):
            fn = getattr(l, "ei_" + name)
            fn.restype, fn.argtypes = ret, args
        self.ctx = l.ei_new_sender(None)
        if not self.ctx:
            raise MemoryError("ei_new_sender failed")
        l.ei_configure_name(self.ctx, b"Skydive 2.0")
        if l.ei_setup_backend_fd(self.ctx, os.dup(fd)) != 0:
            l.ei_unref(self.ctx)
            self.ctx = None
            raise ConnectionError("EIS setup failed")
        self.fd = l.ei_get_fd(self.ctx)
        self.loop.add_reader(self.fd, self.dispatch)
        self.dispatch()

    def dispatch(self) -> None:
        if not self.ctx:
            return
        l = self.lib
        l.ei_dispatch(self.ctx)
        while e := l.ei_get_event(self.ctx):
            try:
                kind = l.ei_event_get_type(e)
                if kind == DISCONNECT:
                    self.close()
                    return
                if kind == EI_EVENT_KEYBOARD_MODIFIERS:
                    self.mods = (
                        l.ei_event_keyboard_get_xkb_mods_depressed(e),
                        l.ei_event_keyboard_get_xkb_mods_latched(e),
                        l.ei_event_keyboard_get_xkb_mods_locked(e),
                        l.ei_event_keyboard_get_xkb_group(e),
                    )
                elif kind == SEAT_ADDED:
                    l.ei_seat_bind_capabilities(
                        l.ei_event_get_seat(e), I(ABS), I(BUTTON), I(KEY), I(SCROLL), P()
                    )
                elif kind in (RESUMED, REMOVED, PAUSED):
                    d = l.ei_event_get_device(e)
                    if kind == RESUMED and d not in self.devices:
                        self.devices.add(l.ei_device_ref(d))
                        self.seq += 1
                        l.ei_device_start_emulating(d, self.seq)
                    elif kind != RESUMED and d in self.devices:
                        self.devices.remove(d)
                        l.ei_device_unref(d)
                        if not self._has_pointer_and_keyboard():
                            self.ready_event.clear()
                    if self._has_pointer_and_keyboard():
                        self.ready_event.set()
            finally:
                l.ei_event_unref(e)

    def _has_pointer_and_keyboard(self) -> bool:
        has_abs = any(self.lib.ei_device_has_capability(d, ABS) for d in self.devices)
        has_key = any(self.lib.ei_device_has_capability(d, KEY) for d in self.devices)
        return has_abs and has_key

    async def wait_ready(self, timeout: float = 2.0) -> None:
        self.dispatch()
        if self._has_pointer_and_keyboard():
            return
        with suppress(TimeoutError):
            await asyncio.wait_for(self.ready_event.wait(), timeout)
        self.dispatch()

    def device(self, cap: int) -> int:
        self.dispatch()
        matches = [d for d in self.devices if self.lib.ei_device_has_capability(d, cap)]
        if cap in (BUTTON, SCROLL) and len(matches) > 1:
            matches = [d for d in matches if self.lib.ei_device_has_capability(d, ABS)]
        if not matches:
            raise ConnectionError("EIS input device not yet ready")
        return matches[0]

    def _point(self, d: int, x: float, y: float) -> tuple[float, float]:
        l = self.lib
        m = self.monitor
        regions = []
        while r := l.ei_device_get_region(d, len(regions)):
            regions.append(r)
        for r in regions:
            ident = l.ei_region_get_mapping_id(r)
            a, b = l.ei_region_get_x(r), l.ei_region_get_y(r)
            w, h = l.ei_region_get_width(r), l.ei_region_get_height(r)
            if self.mapping:
                if ident != self.mapping.encode():
                    continue
            elif len(regions) != 1 and (a, b, w, h) != (m.x, m.y, m.width, m.height):
                continue
            if w and h:
                return a + x * w / m.width, b + y * h / m.height
        if regions:
            r = regions[0]
            a, b = l.ei_region_get_x(r), l.ei_region_get_y(r)
            w, h = l.ei_region_get_width(r), l.ei_region_get_height(r)
            if w and h:
                return a + x * w / m.width, b + y * h / m.height
        raise PermissionError("No matching EIS monitor region")

    def region_summary(self) -> str:
        try:
            d = self.device(ABS)
        except Exception:
            return "none"
        l = self.lib
        out = []
        idx = 0
        while r := l.ei_device_get_region(d, idx):
            idx += 1
            ident = l.ei_region_get_mapping_id(r)
            out.append(
                f"{ident.decode() if ident else '-'}:{l.ei_region_get_x(r)},{l.ei_region_get_y(r)}+"
                f"{l.ei_region_get_width(r)}x{l.ei_region_get_height(r)}"
            )
        return ", ".join(out) or "empty"

    def has_device(self, cap: int) -> bool:
        self.dispatch()
        return any(self.lib.ei_device_has_capability(d, cap) for d in self.devices)

    async def ensure_device(self, cap: int, timeout: float = 1.5) -> int:
        """Wait briefly if GNOME Mutter momentarily paused an EIS pointer/keyboard device."""
        deadline = time.monotonic() + timeout
        while True:
            self.dispatch()
            if not self.ctx:
                raise ConnectionError("EIS input connection closed")
            matches = [d for d in self.devices if self.lib.ei_device_has_capability(d, cap)]
            if cap in (BUTTON, SCROLL) and len(matches) > 1:
                matches = [d for d in matches if self.lib.ei_device_has_capability(d, ABS)]
            if matches:
                return matches[0]
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ConnectionError("EIS input device not yet ready")
            await asyncio.sleep(min(0.025, remaining))

    def _frame(self, d: int) -> None:
        self.lib.ei_device_frame(d, self.lib.ei_now(self.ctx))
        if self.ctx:
            self.lib.ei_dispatch(self.ctx)

    def key_state(self, code: int, down: bool) -> None:
        dev = self.device(KEY)
        self.lib.ei_device_keyboard_key(dev, code, down)
        self._frame(dev)

    def move(self, x: float, y: float) -> None:
        d = self.device(ABS)
        px, py = self._point(d, x, y)
        self.lib.ei_device_pointer_motion_absolute(d, px, py)
        self._frame(d)

    def scroll(self, direction: str) -> None:
        d = self.device(SCROLL)
        self.lib.ei_device_scroll_discrete(d, *SCROLL_DELTAS[direction])
        self._frame(d)

    def click(self, button: int = BTN_LEFT) -> None:
        d = self.device(BUTTON)
        for down in (True, False):
            self.lib.ei_device_button_button(d, button, down)
            self._frame(d)

    def button_state(self, button: int, down: bool) -> None:
        d = self.device(BUTTON)
        self.lib.ei_device_button_button(d, button, down)
        self._frame(d)

    def keymap(self) -> bytes:
        d = self.device(KEY)
        km = self.lib.ei_device_keyboard_get_keymap(d)
        if not km or self.lib.ei_keymap_get_type(km) != 1:
            raise PermissionError("No keyboard layout provided by compositor")
        size = self.lib.ei_keymap_get_size(km)
        if not 0 < size <= 8 * 1024 * 1024:
            raise PermissionError("Invalid keyboard layout")
        return os.pread(self.lib.ei_keymap_get_fd(km), size, 0)

    def chord(self, modifiers: list[int], code: int) -> None:
        dev = self.device(KEY)
        pressed: list[int] = []
        try:
            for key in [*modifiers, code]:
                self.lib.ei_device_keyboard_key(dev, key, True)
                pressed.append(key)
                self._frame(dev)
        finally:
            for key in reversed(pressed):
                self.lib.ei_device_keyboard_key(dev, key, False)
                self._frame(dev)

    def close(self) -> None:
        if not self.ctx:
            return
        with suppress(Exception):
            self.loop.remove_reader(self.fd)
        for d in list(self.devices):
            with suppress(Exception):
                self.lib.ei_device_stop_emulating(d)
                self.lib.ei_device_unref(d)
        self.devices.clear()
        self.lib.ei_unref(self.ctx)
        self.ctx = None


def layout_keys(data: bytes, group: int, locked: int) -> dict[str, tuple[int, bool]]:
    """Map printable characters to (evdev_keycode, needs_shift) via libxkbcommon."""
    lib = c.CDLL("libxkbcommon.so.0")
    for name, ret, args in (
        ("context_new", P, [I]),
        ("context_unref", None, [P]),
        ("keymap_new_from_string", P, [P, S, I, I]),
        ("keymap_unref", None, [P]),
        ("keymap_mod_get_index", U, [P, S]),
        ("keymap_key_by_name", U, [P, S]),
        ("state_new", P, [P]),
        ("state_unref", None, [P]),
        ("state_key_get_utf32", U, [P, U]),
        ("state_update_mask", U, [P, U, U, U, U, U, U]),
    ):
        f = getattr(lib, "xkb_" + name)
        f.restype, f.argtypes = ret, args
    context = lib.xkb_context_new(0)
    if not context:
        raise MemoryError("xkb_context_new failed")
    keymap = state = None
    try:
        keymap = lib.xkb_keymap_new_from_string(context, data, 1, 0)
        if not keymap:
            raise PermissionError("Unable to parse keyboard layout")
        state = lib.xkb_state_new(keymap)
        if not state:
            raise MemoryError("xkb_state_new failed")
        shift = lib.xkb_keymap_mod_get_index(keymap, b"Shift")
        if shift >= 32:
            raise PermissionError("Unsupported Shift mapping")
        keys: dict[str, tuple[int, bool]] = {}
        for shifted in (False, True):
            lib.xkb_state_update_mask(
                state, (1 << shift) if shifted else 0, 0, locked, 0, 0, group
            )
            for code in (*range(2, 14), *range(16, 28), *range(30, 42), *range(43, 54), 57, 86):
                cp = lib.xkb_state_key_get_utf32(state, code + 8)
                if cp and cp <= 0x10FFFF and chr(cp).isprintable():
                    keys.setdefault(chr(cp), (code, shifted))
        return keys
    finally:
        if state:
            lib.xkb_state_unref(state)
        if keymap:
            lib.xkb_keymap_unref(keymap)
        lib.xkb_context_unref(context)


UNICODE_ASCII_MAP = str.maketrans(
    {
        "\r": "",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\u2026": "...",
        "\u2022": "-",
        "\u00b7": "-",
        "\u00d7": "x",
        "\u00f7": "/",
        "\u2192": "->",
        "\u2190": "<-",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u2260": "!=",
    }
)


# Top-center Skydive 2.0 floating pill exclusion zone in 0..1000 normalized screen coordinates.
# Prevents Skydive from ever accidentally clicking its own Stop/Close buttons or stealing focus.
PILL_GUARD_NORM: tuple[float, float, float, float] = (340.0, 0.0, 660.0, 95.0)


def minimum_jerk(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


class WaylandInput:
    """High-speed Fedora 45 executor combining .desktop launch + EIS input + overlay sync."""

    def __init__(
        self,
        *,
        on_cursor_move: Callable[[float, float, str], Awaitable[None]] | None = None,
        on_click_ripple: Callable[[float, float], Awaitable[None]] | None = None,
    ) -> None:
        self.launcher = DesktopAppLauncher()
        self.on_cursor_move = on_cursor_move
        self.on_click_ripple = on_click_ripple
        self.sender: Sender | None = None
        self.monitor = Monitor(0, 0, 1920, 1080)
        self.position: tuple[float, float] | None = None
        self._keymap_cache: tuple[int, int, dict[str, tuple[int, bool]]] | None = None

    @property
    def has_eis(self) -> bool:
        return self.sender is not None and self.sender.ctx is not None

    async def attach_portal(self, capture) -> None:
        self.detach()
        self.monitor = capture.monitor
        if capture.portal.eis is None:
            return
        self.sender = Sender(
            capture.portal.eis,
            capture.monitor,
            capture.portal.props.get("mapping_id"),
        )
        await self.sender.wait_ready(timeout=2.0)

    def detach(self) -> None:
        if self.sender:
            self.sender.close()
            self.sender = None
        self._keymap_cache = None

    def resolve_logical_point(
        self,
        x: float,
        y: float,
        *,
        label: str = "",
        state: dict | None = None,
    ) -> tuple[float, float, str]:
        """Convert 0..1000 normalized (or 0..1 fractional) coords to exact logical pixels + AT-SPI2 snap."""
        w, h = float(self.monitor.width), float(self.monitor.height)
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            lx, ly = x * w, y * h
        elif 0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0:
            lx, ly = (x / 1000.0) * w, (y / 1000.0) * h
        else:
            # Fallback if caller explicitly passed >1000 raw screen pixels
            lx, ly = float(x), float(y)
        lx = max(0.0, min(w - 1.0, lx))
        ly = max(0.0, min(h - 1.0, ly))
        snapped = ""
        if label and state:
            node = find_element_by_label(state, label, near=(lx, ly))
            if node and node.get("center"):
                lx, ly = float(node["center"][0]), float(node["center"][1])
                snapped = node.get("name") or label
        return lx, ly, snapped

    def is_in_pill_guard(self, lx: float, ly: float) -> bool:
        """Return True if logical point (lx, ly) overlaps the top-center Skydive command pill."""
        w = max(1.0, float(self.monitor.width))
        h = max(1.0, float(self.monitor.height))
        nx = (lx / w) * 1000.0
        ny = (ly / h) * 1000.0
        x1, y1, x2, y2 = PILL_GUARD_NORM
        return x1 <= nx <= x2 and y1 <= ny <= y2

    async def glide(self, cx: float, cy: float, *, label: str = "Skydive") -> None:
        if not self.has_eis:
            raise PermissionError("RemoteDesktop EIS control is not active")
        assert self.sender is not None
        m = self.monitor
        ax, ay = self.position or (m.width / 2.0, min(65.0, m.height - 1.0))
        distance = math.hypot(cx - ax, cy - ay)
        duration = min(0.038, 0.012 + distance / 45000.0)
        start = time.monotonic()
        while True:
            u = (time.monotonic() - start) / duration
            t = minimum_jerk(u)
            x = ax + (cx - ax) * t
            y = ay + (cy - ay) * t
            self.sender.move(x, y)
            self.position = (x, y)
            if self.on_cursor_move:
                await self.on_cursor_move(x / m.width, y / m.height, label)
            if u >= 1.0:
                break
            await asyncio.sleep(0.008)

    async def click_at(
        self,
        x: float,
        y: float,
        *,
        label: str = "",
        button: str = "left",
        double_click: bool = False,
        state: dict | None = None,
        image=None,
    ) -> dict:
        if not self.has_eis:
            raise PermissionError("RemoteDesktop EIS control is not active")
        assert self.sender is not None
        await self.sender.ensure_device(ABS)
        await self.sender.ensure_device(BUTTON)
        lx, ly, snapped = self.resolve_logical_point(x, y, label=label, state=state)
        if not snapped and label and image is not None:
            from capture_portal import ocr_refine_label

            ocr_hit = await asyncio.to_thread(
                ocr_refine_label,
                image,
                (self.monitor.width, self.monitor.height),
                lx,
                ly,
                label,
            )
            if ocr_hit:
                lx, ly, snapped = ocr_hit
        if self.is_in_pill_guard(lx, ly):
            LOG.info(
                "Blocked click inside top Skydive pill guard: logical=(%.0f,%.0f) norm=(%.0f,%.0f)",
                lx,
                ly,
                x,
                y,
            )
            return {
                "ok": False,
                "blocked_by_pill_guard": True,
                "x": round(lx),
                "y": round(ly),
                "error": (
                    "Blocked: target overlaps the top-center Skydive pill (x=340..660, y=0..95). "
                    "Ignore the Skydive top pill. Use press_hotkey('Ctrl+L') for the browser address bar "
                    "or click outside the top-center pill."
                ),
            }
        await self.glide(lx, ly, label=label or "Skydive")
        btn_code = {
            "left": BTN_LEFT,
            "right": BTN_RIGHT,
            "middle": BTN_MIDDLE,
        }.get(button.lower(), BTN_LEFT)
        clicks = 2 if double_click else 1
        for i in range(clicks):
            self.sender.move(lx, ly)
            await asyncio.sleep(0.004)
            self.sender.button_state(btn_code, True)
            try:
                await asyncio.sleep(0.008)
            finally:
                if self.has_eis:
                    with suppress(Exception):
                        self.sender.button_state(btn_code, False)
            if self.on_click_ripple:
                await self.on_click_ripple(lx / self.monitor.width, ly / self.monitor.height)
            if i + 1 < clicks:
                await asyncio.sleep(0.035)
        return {
            "ok": True,
            "x": round(lx),
            "y": round(ly),
            "snapped_to": snapped or None,
            "button": button,
            "double_click": double_click,
        }

    async def drag_at(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        button: str = "left",
    ) -> dict:
        if not self.has_eis:
            raise PermissionError("RemoteDesktop EIS control is not active")
        assert self.sender is not None
        await self.sender.ensure_device(ABS)
        await self.sender.ensure_device(BUTTON)
        lx1, ly1, _ = self.resolve_logical_point(x1, y1)
        lx2, ly2, _ = self.resolve_logical_point(x2, y2)
        if self.is_in_pill_guard(lx1, ly1):
            return {
                "ok": False,
                "blocked_by_pill_guard": True,
                "error": "Blocked: drag start overlaps the top-center Skydive pill.",
            }
        btn_code = {"left": BTN_LEFT, "right": BTN_RIGHT, "middle": BTN_MIDDLE}.get(
            button.lower(), BTN_LEFT
        )
        await self.glide(lx1, ly1, label="Drag")
        self.sender.button_state(btn_code, True)
        try:
            await asyncio.sleep(0.03)
            await self.glide(lx2, ly2, label="Drag")
            await asyncio.sleep(0.02)
        finally:
            if self.has_eis:
                with suppress(Exception):
                    self.sender.button_state(btn_code, False)
        return {
            "ok": True,
            "from": [round(lx1), round(ly1)],
            "to": [round(lx2), round(ly2)],
            "button": button,
        }

    async def scroll(
        self,
        direction: str,
        *,
        amount: int = 5,
        x: float = 500.0,
        y: float = 500.0,
    ) -> dict:
        if not self.has_eis:
            raise PermissionError("RemoteDesktop EIS control is not active")
        assert self.sender is not None
        await self.sender.ensure_device(ABS)
        await self.sender.ensure_device(SCROLL)
        dir_key = direction.strip().lower()
        if dir_key not in SCROLL_DELTAS:
            raise ValueError(f"Invalid scroll direction: {direction!r}")
        steps = max(1, min(20, int(amount)))
        lx, ly, _ = self.resolve_logical_point(x, y)
        self.sender.move(lx, ly)
        self.position = (lx, ly)
        for i in range(steps):
            self.sender.scroll(dir_key)
            if i + 1 < steps:
                await asyncio.sleep(0.005)
        return {"ok": True, "direction": dir_key, "steps": steps, "x": round(lx), "y": round(ly)}

    def _get_layout(self) -> dict[str, tuple[int, bool]]:
        assert self.sender is not None
        self.sender.dispatch()
        _, _, locked, group = self.sender.mods
        if self._keymap_cache and self._keymap_cache[:2] == (group, locked):
            return self._keymap_cache[2]
        mapping = layout_keys(self.sender.keymap(), group, locked)
        self._keymap_cache = (group, locked, mapping)
        return mapping

    async def _send_chord(
        self,
        modifiers: list[int],
        code: int,
        *,
        hold_s: float = 0.005,
        mod_settle_s: float = 0.006,
    ) -> None:
        """Send a key chord with explicit press/hold/release timing so Wayland/Chromium never drop keys."""
        assert self.sender is not None
        await self.sender.ensure_device(KEY)
        pressed_mods: list[int] = []
        key_pressed = False
        try:
            for mod in modifiers:
                self.sender.key_state(mod, True)
                pressed_mods.append(mod)
            if pressed_mods and mod_settle_s > 0:
                await asyncio.sleep(mod_settle_s)
            self.sender.key_state(code, True)
            key_pressed = True
            if hold_s > 0:
                await asyncio.sleep(hold_s)
            self.sender.key_state(code, False)
            key_pressed = False
            if pressed_mods:
                await asyncio.sleep(0.002)
                for mod in reversed(pressed_mods):
                    self.sender.key_state(mod, False)
                pressed_mods.clear()
        finally:
            if key_pressed and self.has_eis:
                with suppress(Exception):
                    self.sender.key_state(code, False)
            if pressed_mods and self.has_eis:
                for mod in reversed(pressed_mods):
                    with suppress(Exception):
                        self.sender.key_state(mod, False)

    async def type_text(self, text: str, *, press_enter: bool = False) -> dict:
        if not self.has_eis:
            raise PermissionError("RemoteDesktop EIS control is not active")
        assert self.sender is not None
        await self.sender.ensure_device(KEY)
        mapping = self._get_layout()
        clean = text.translate(UNICODE_ASCII_MAP)
        typed = 0
        skipped = 0
        prev_code: int | None = None
        for ch in clean:
            if ch == "\n":
                code, mods = KEYS["Enter"], []
            elif ch == "\t":
                code, mods = KEYS["Tab"], []
            elif ch in mapping:
                code, shifted = mapping[ch]
                mods = [42] if shifted else []
            else:
                LOG.debug("Skipping unmapped character %r", ch)
                skipped += 1
                continue
            # Extra separation on repeated identical keycodes ("ll", "ee", "oo") so Chromium/GTK never coalesces them
            if prev_code is not None and prev_code == code:
                await asyncio.sleep(0.003)
            if mods:
                await self._send_chord(mods, code, hold_s=0.0025, mod_settle_s=0.004)
            else:
                await self._send_chord([], code, hold_s=0.002, mod_settle_s=0.0)
            typed += 1
            prev_code = code
            if typed % 16 == 0:
                self.sender.dispatch()
            await asyncio.sleep(0.0025)
        if press_enter:
            await asyncio.sleep(0.008)
            await self._send_chord([], KEYS["Enter"], hold_s=0.006, mod_settle_s=0.0)
        self.sender.dispatch()
        return {
            "ok": True,
            "characters_typed": typed,
            "skipped": skipped,
            "pressed_enter": press_enter,
        }

    async def press_hotkey(self, keys: str | list[str], *, count: int = 1) -> dict:
        if not self.has_eis:
            raise PermissionError("RemoteDesktop EIS control is not active")
        assert self.sender is not None
        await self.sender.ensure_device(KEY)
        mods, final = parse_hotkey(keys)
        if final in KEYS:
            code = KEYS[final]
        else:
            symbol = SYMBOLS.get(final, final.lower())
            mapping = self._get_layout()
            entry = mapping.get(symbol)
            if not entry:
                raise PermissionError(f"Key {final!r} unavailable on active layout")
            code, needs_shift = entry
            if needs_shift and 42 not in mods:
                mods.append(42)
        repeats = max(1, min(30, int(count)))
        for i in range(repeats):
            await self._send_chord(mods, code, hold_s=0.010, mod_settle_s=0.012)
            if i + 1 < repeats:
                await asyncio.sleep(0.016)
        self.sender.dispatch()
        return {"ok": True, "keys": keys, "count": repeats}

    async def open_app(self, app_name: str) -> dict:
        """Launch a Fedora app in <0.3s via .desktop match or Super_L overview fallback."""
        started = time.perf_counter()
        entry = await asyncio.to_thread(self.launcher.match, app_name)
        if entry:
            method = await asyncio.to_thread(self.launcher.launch_entry, entry)
            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            LOG.info("Launched %s (%s) via %s in %.1f ms", entry["name"], entry["id"], method, elapsed_ms)
            return {
                "ok": True,
                "app": entry["name"],
                "desktop_id": entry["id"],
                "method": method,
                "elapsed_ms": elapsed_ms,
            }
        if self.has_eis:
            LOG.info("No .desktop match for %r — falling back to Super_L overview", app_name)
            await self.press_hotkey("Super")
            await asyncio.sleep(0.24)
            await self.type_text(app_name.strip(), press_enter=True)
            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            return {
                "ok": True,
                "app": app_name,
                "method": "super_overview",
                "elapsed_ms": elapsed_ms,
            }
        return {
            "ok": False,
            "error": f"No matching .desktop application found for {app_name!r}",
        }
