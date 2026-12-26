"""Isolated AT-SPI2 accessibility worker for Fedora 45 Wayland/Mutter.

Runs GLib + pyatspi in a child process so synchronous D-Bus queries never stall
the real-time asyncio audio/video/WebSocket loop.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

WORKER = str(Path(__file__).resolve())

CLICKABLE = frozenset(
    (
        "button",
        "push button",
        "toggle button",
        "radio button",
        "check box",
        "menu item",
        "check menu item",
        "radio menu item",
        "page tab",
        "link",
        "list item",
        "tree item",
        "table cell",
        "entry",
        "text",
        "combo box",
        "password text",
        "spin button",
        "switch",
        "icon",
        "push button menu",
    )
)
TEXT_ROLES = frozenset(
    ("entry", "text", "combo box", "paragraph", "terminal", "spin button", "document text")
)
CONTROL_STATES = ("checked", "selected", "expanded", "indeterminate", "pressed")
OVERLAY_TITLES = {"Skydive Canvas", "Skydive Command Pill", "Skydive 2.0", "Skydive Overlay"}


@dataclass(frozen=True)
class Monitor:
    x: int
    y: int
    width: int
    height: int

    @classmethod
    def primary(cls, props: dict, display: list[int]) -> "Monitor":
        x, y, w, h, count = display
        pos = tuple(props.get("position", (x, y)))
        size = tuple(props.get("size", (w, h)))
        if count > 1 and "position" in props and "size" in props:
            x, y = int(pos[0]), int(pos[1])
            w, h = int(size[0]), int(size[1])
        elif size[0] > 0 and size[1] > 0:
            w, h = int(size[0]), int(size[1])
        if min(w, h) <= 0:
            raise ValueError("Invalid monitor size")
        return cls(int(x), int(y), int(w), int(h))

    def to_normalized(self, x: float, y: float) -> tuple[float, float]:
        nx = max(0.0, min(1.0, x / self.width))
        ny = max(0.0, min(1.0, y / self.height))
        return nx, ny

    def ground(self, raw: dict, image_size: tuple[int, int]) -> dict:
        img_w, img_h = image_size
        state: dict = {
            "app": raw.get("app") or "",
            "window": raw.get("window") or "",
            "pid": raw.get("pid"),
            "protected": bool(raw.get("protected", False)),
            "size": [self.width, self.height],
            "pixels": [img_w, img_h],
            "nodes": [],
        }
        if not raw.get("ok") or raw.get("protected"):
            return state
        for item in raw.get("nodes", ()):
            if item.get("keyboard_only"):
                if item.get("focused") and state["pid"]:
                    state["nodes"].append(
                        dict(
                            item,
                            id=len(state["nodes"]),
                            clickable=False,
                            rect=[],
                            center=[],
                            pixel_rect=[],
                        )
                    )
                continue
            x, y, w, h = item["rect"]
            x -= self.x
            y -= self.y
            if min(x, y) < 0 or min(w, h) < 1 or x + w > self.width or y + h > self.height:
                continue
            cx = round(x + w / 2)
            cy = round(y + h / 2)
            px = round(x * img_w / self.width)
            py = round(y * img_h / self.height)
            pw = max(1, round((x + w) * img_w / self.width) - px)
            ph = max(1, round((y + h) * img_h / self.height) - py)
            state["nodes"].append(
                dict(
                    item,
                    id=len(state["nodes"]),
                    rect=[x, y, w, h],
                    center=[cx, cy],
                    pixel_rect=[px, py, pw, ph],
                )
            )
        return state


def summarize_elements(state: dict, max_items: int = 40) -> str:
    """Compact element table in 0..1000 normalized coordinates matching Gemini vision."""
    w, h = state.get("size", [0, 0])
    app = state.get("app") or "Desktop"
    win = state.get("window") or ""
    header = f"Coords: 0..1000 normalized (0=left/top, 1000=right/bottom) | App: {app}"
    if win:
        header += f" | Window: {win[:72]}"
    if state.get("protected"):
        return header + "\n[Protected password field visible — never type credentials]"
    nodes = list(state.get("nodes") or [])
    # Prioritize focused & editable inputs first so search bars / fields never get truncated
    nodes.sort(
        key=lambda n: (
            not n.get("focused", False),
            not n.get("editable", False),
            not n.get("clickable", False),
        )
    )
    lines = [header]
    shown = 0
    for node in nodes:
        if shown >= max_items:
            break
        rect = node.get("rect") or []
        if not rect and not node.get("focused"):
            continue
        name = (node.get("name") or "").strip()
        role = node.get("role") or "control"
        if not name and not node.get("focused") and not node.get("editable"):
            continue
        flags = []
        if node.get("focused"):
            flags.append("focused")
        if node.get("editable"):
            flags.append("editable")
        for flag in CONTROL_STATES:
            if node.get(flag):
                flags.append(flag)
        tag = f" ({','.join(flags)})" if flags else ""
        if rect and w > 0 and h > 0:
            cx, cy = node["center"]
            rx, ry, rw, rh = rect
            nx = round(cx * 1000 / w)
            ny = round(cy * 1000 / h)
            x1 = round(rx * 1000 / w)
            y1 = round(ry * 1000 / h)
            x2 = round((rx + rw) * 1000 / w)
            y2 = round((ry + rh) * 1000 / h)
            lines.append(f'- {role} "{name[:48]}"{tag} @({nx},{ny}) box=[{x1},{y1},{x2},{y2}]')
        else:
            lines.append(f'- {role} "{name[:48]}"{tag} (keyboard_only)')
        shown += 1
    if shown == 0:
        lines.append("- (No AT-SPI2 elements exposed; estimate 0..1000 coordinates from the screenshot.)")
    return "\n".join(lines)


def find_element_by_label(
    state: dict | None,
    label: str,
    near: tuple[float, float] | None = None,
    max_snap_px: float = 95.0,
) -> dict | None:
    """Snap to a matching AT-SPI2 element center ONLY within max_snap_px of (x, y).

    Never teleports a click far away when an app exposes stale or mis-offset coordinates.
    """
    if not state or not label:
        return None
    target = " ".join(label.strip().casefold().split())
    if not target:
        return None
    exact: list[dict] = []
    partial: list[dict] = []
    for node in state.get("nodes", ()):
        if not node.get("rect") or not node.get("enabled", True):
            continue
        name = " ".join((node.get("name") or "").strip().casefold().split())
        if not name:
            continue
        if name == target:
            exact.append(node)
        elif target in name or name in target:
            partial.append(node)
    pool = exact or partial
    if not pool:
        return None
    if near is None:
        return pool[0] if len(pool) == 1 else None
    nx, ny = near
    ranked = sorted(pool, key=lambda n: math.hypot(n["center"][0] - nx, n["center"][1] - ny))
    best = ranked[0]
    if math.hypot(best["center"][0] - nx, best["center"][1] - ny) <= max_snap_px:
        return best
    return None


def monitor_info(display) -> tuple[list[int], list[int]]:
    m = display.get_primary_monitor() or display.get_monitor(0)
    g = m.get_geometry()
    area = m.get_workarea()
    return [g.x, g.y, g.width, g.height, display.get_n_monitors()], [
        area.x,
        area.y,
        area.width,
        area.height,
    ]


def workarea(display) -> list[int]:
    geometry, area = monitor_info(display)
    if area == geometry[:4] and os.environ.get("WAYLAND_DISPLAY") and os.environ.get("DISPLAY"):
        try:
            other, candidate = json.loads(
                subprocess.check_output(
                    [sys.executable, "-B", WORKER, "--workarea"],
                    env={**os.environ, "GDK_BACKEND": "x11"},
                    stderr=subprocess.DEVNULL,
                    timeout=1.5,
                )
            )
            if other == geometry:
                area = candidate
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return area


def window_origin(bounds: list[int], geometry: list[int], area: list[int]) -> tuple[int, int]:
    x, y, w, h = area
    mx, my, mw, mh, count = geometry
    if (
        count == 1
        and bounds == [0, 0, w, h]
        and w > 0
        and h > 0
        and mx <= x
        and my <= y
        and x + w <= mx + mw
        and y + h <= my + mh
    ):
        return x, y
    return 0, 0


def window_offset(
    bounds: list[int] | None, geometry: list[int], area: list[int]
) -> tuple[int, int] | None:
    if bounds is None:
        return None
    x, y, w, h = bounds
    if (x, y) != (0, 0):
        return x, y
    if geometry[4] != 1:
        return None
    if (w, h) == tuple(area[2:]):
        return area[0], area[1]
    if (w, h) == tuple(geometry[2:4]):
        return geometry[0], geometry[1]
    return None


def _children(obj, limit: int, *, desktop: bool = False):
    try:
        count = min(obj.childCount, limit)
    except Exception:
        if desktop:
            raise
        return
    for i in range(count):
        try:
            child = obj.getChildAtIndex(i)
        except Exception:
            continue
        if child is not None:
            yield child


def _visible_role(obj, a) -> str:
    try:
        code = obj.getRole()
        if code == a.ROLE_PASSWORD_TEXT:
            return "password text"
        role = code.get_name()
    except Exception:
        return obj.getRoleName()
    if not role or role in {"extended", "unknown", "invalid", "text", "entry"}:
        return obj.getRoleName() or role
    return role


def scan(a, geometry: list[int], area: list[int]) -> dict:
    desktop = a.Registry.getDesktop(0)
    windows = []
    for app in _children(desktop, 100, desktop=True):
        app_name = None
        for win in _children(app, 40):
            try:
                flags = win.getState()
                active = flags.contains(a.STATE_ACTIVE)
                if not active and not flags.contains(a.STATE_SHOWING):
                    continue
                if app_name is None:
                    app_name = app.name or ""
                    if "skydive" in app_name.lower():
                        break
                title = win.name or ""
                if title not in OVERLAY_TITLES and "skydive" not in title.lower():
                    windows.append((active, app, win, title, app_name, flags))
            except Exception:
                continue
    chosen = [w for w in windows if w[0]] or windows
    if len(chosen) != 1:
        return dict(ok=True, app="", window="", pid=None, nodes=[])
    active, app, window, title, app_name, window_flags = chosen[0]
    result = dict(
        ok=True,
        app=app_name[:72],
        window=title[:120],
        pid=app.get_process_id() if active else None,
        nodes=[],
    )
    dx = dy = 0
    bounds = None
    gtk4 = False
    offset = None
    try:
        bounds = window.queryComponent().getExtents(a.DESKTOP_COORDS)
        outer = [bounds.x, bounds.y, bounds.width, bounds.height]
        dx, dy = window_origin(outer, geometry, area)
        offset = window_offset(outer, geometry, area)
        gtk4 = app.get_toolkit_name() == "GTK" and app.get_toolkit_version().startswith("4.")
    except Exception:
        pass

    queue = deque([window])
    candidates = []
    deadline = time.monotonic() + 0.75
    for index in range(900):
        if not queue or time.monotonic() > deadline:
            break
        obj = queue.popleft()
        try:
            state = window_flags if obj is window else obj.getState()
            focused = state.contains(a.STATE_FOCUSED)
            if focused or state.contains(a.STATE_SHOWING):
                role = _visible_role(obj, a)
                if role == "password text":
                    return {"ok": True, "protected": True, "app": app_name[:72], "window": title[:120], "nodes": []}
                candidates.append((obj, role, state, focused, role in CLICKABLE))
        except Exception:
            pass
        remaining = 899 - index - len(queue)
        if remaining > 0:
            queue.extend(_children(obj, min(remaining, 120)))

    candidates.sort(key=lambda item: (not item[3], not item[4]))
    unique = {}
    deadline = max(deadline, time.monotonic() + 0.12)
    for obj, role, state, focused, clickable in candidates:
        if len(unique) == 120 or time.monotonic() > deadline:
            break
        try:
            name = " ".join((title if obj is window else obj.name or "").split())[:96]
            if not (name or focused or clickable):
                continue
            x0, y0 = dx, dy
            keyboard_only = gtk4 and offset is None and obj is not window
            if keyboard_only:
                if not (active and focused):
                    continue
                rect: list[int] = []
                clickable = False
            elif obj is window:
                box = bounds
            elif gtk4:
                box = obj.queryComponent().getExtents(a.WINDOW_COORDS)
                x0, y0 = offset
            else:
                box = obj.queryComponent().getExtents(a.DESKTOP_COORDS)
            if not keyboard_only:
                if box is None or min(box.width, box.height) <= 0:
                    continue
                rect = [box.x + x0, box.y + y0, box.width, box.height]
            unique[role, name, tuple(rect), focused] = dict(
                name=name,
                role=role,
                rect=rect,
                focused=focused,
                enabled=state.contains(a.STATE_ENABLED) or state.contains(a.STATE_SENSITIVE),
                editable=state.contains(a.STATE_EDITABLE),
                clickable=clickable,
                keyboard_only=keyboard_only,
                **{
                    key: state.contains(getattr(a, "STATE_" + key.upper()))
                    for key in CONTROL_STATES
                },
            )
        except Exception:
            continue
    result["nodes"] = list(unique.values())
    return result


def worker() -> None:
    import gi

    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk

    display = Gdk.Display.get_default() or Gdk.Display.open(None)
    if not display:
        raise RuntimeError("No graphical display")

    if sys.argv[1:] == ["--workarea"]:
        print(json.dumps(monitor_info(display)))
        return

    import pyatspi as a
    from gi.repository import Atspi, GLib

    initial_geometry = monitor_info(display)[0]
    area = workarea(display)
    if os.read(0, 1) != b"!":
        return
    Atspi.set_timeout(200, 600)
    if monitor_info(display)[0] != initial_geometry:
        area = workarea(display)

    def emit(payload: dict) -> None:
        print(json.dumps(payload, separators=(",", ":")), flush=True)

    def change(_event) -> None:
        emit({"change": True})

    def request(_fd, _cond) -> bool:
        if not os.read(0, 1):
            a.Registry.stop()
            return False
        try:
            geometry, _ = monitor_info(display)
            result = scan(a, geometry, area)
            result["display"] = geometry
            emit(result)
        except Exception:
            emit({"ok": False, "nodes": []})
        return True

    a.Registry.getDesktop(0)
    a.Registry.registerEventListener(
        change,
        "object:state-changed:focused",
        "object:state-changed:active",
        "window:activate",
        "window:deactivate",
        "window:create",
        "window:destroy",
    )
    GLib.io_add_watch(0, GLib.IO_IN | GLib.IO_HUP, request)
    emit({"ready": monitor_info(display)[0]})
    a.Registry.start(gil=False)


class Accessibility:
    def __init__(self, on_change=None):
        self.on_change = on_change
        self.proc = None
        self.reader = None
        self.reply: asyncio.Future | None = None
        self.display: list[int] = [0, 0, 1920, 1080, 1]
        self.generation = 0
        self._lock = asyncio.Lock()

    async def prepare(self) -> None:
        if self.proc is not None and self.proc.returncode is None:
            return
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY")
        }
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-B",
            WORKER,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=512 * 1024,
            env=env,
        )

    async def start(self) -> list[int]:
        await self.prepare()
        assert self.proc and self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(b"!")
        await self.proc.stdin.drain()
        line = await asyncio.wait_for(self.proc.stdout.readline(), 5.0)
        if not line:
            raise RuntimeError("AT-SPI worker could not start")
        self.display = json.loads(line)["ready"]
        self.reader = asyncio.create_task(self._receive())
        return self.display

    async def _receive(self) -> None:
        assert self.proc and self.proc.stdout
        try:
            while line := await self.proc.stdout.readline():
                data = json.loads(line)
                if data.get("change"):
                    self.generation += 1
                    if self.on_change:
                        self.on_change()
                elif self.reply and not self.reply.done():
                    self.reply.set_result(data)
        finally:
            if self.reply and not self.reply.done():
                self.reply.set_exception(ConnectionError("AT-SPI worker exited"))

    async def tree(self, timeout: float = 1.5) -> dict:
        if not self.proc or not self.reader or self.reader.done():
            return {"ok": False, "nodes": []}
        async with self._lock:
            self.reply = asyncio.get_running_loop().create_future()
            assert self.proc.stdin
            self.proc.stdin.write(b"?")
            await self.proc.stdin.drain()
            try:
                return await asyncio.wait_for(self.reply, timeout)
            except TimeoutError:
                return {"ok": False, "nodes": []}

    async def close(self) -> None:
        if self.proc and self.proc.returncode is None:
            try:
                self.proc.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(self.proc.wait(), 1.5)
            except TimeoutError:
                self.proc.kill()
                await self.proc.wait()
        if self.reader:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
        self.proc = None
        self.reader = None


if __name__ == "__main__":
    worker()
