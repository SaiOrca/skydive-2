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
import re
import subprocess
import sys
import time

from memory_store import SECRET_PATTERN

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
    scale: float = 1.0
    workarea: tuple[int, int, int, int] | None = None

    @classmethod
    def primary(
        cls,
        props: dict,
        display: list[int],
        *,
        mutter_info: dict | None = None,
        workarea: list[int] | tuple[int, int, int, int] | None = None,
    ) -> "Monitor":
        x, y, w, h, count = display[:5]
        gdk_scale = float(display[5]) if len(display) >= 6 and display[5] else 1.0
        pos = tuple(props.get("position", (x, y)))
        size = tuple(props.get("size", (w, h)))
        if count > 1 and "position" in props and "size" in props:
            x, y = int(pos[0]), int(pos[1])
            w, h = int(size[0]), int(size[1])
        elif size[0] > 0 and size[1] > 0:
            w, h = int(size[0]), int(size[1])
        scale = gdk_scale
        if mutter_info:
            m_scale = float(mutter_info.get("scale") or 0.0)
            if m_scale > 0.25:
                scale = m_scale
            if mutter_info.get("x") is not None and mutter_info.get("y") is not None:
                if count > 1 or (int(mutter_info["x"]), int(mutter_info["y"])) == (int(pos[0]), int(pos[1])):
                    x, y = int(mutter_info["x"]), int(mutter_info["y"])
            mw = int(mutter_info.get("logical_width") or 0)
            mh = int(mutter_info.get("logical_height") or 0)
            if mw > 0 and mh > 0:
                w, h = mw, mh
        if min(w, h) <= 0:
            raise ValueError("Invalid monitor size")
        wa_tuple = (
            (int(workarea[0]), int(workarea[1]), int(workarea[2]), int(workarea[3]))
            if workarea and len(workarea) >= 4
            else None
        )
        return cls(int(x), int(y), int(w), int(h), scale=round(float(scale), 4), workarea=wa_tuple)

    def effective_scale(self, image_size: tuple[int, int] | None = None) -> tuple[float, float]:
        """Return (scale_x, scale_y) mapping logical monitor coords -> PipeWire physical pixels."""
        if image_size and image_size[0] > 0 and image_size[1] > 0:
            return image_size[0] / float(self.width), image_size[1] / float(self.height)
        s = self.scale if self.scale > 0.25 else 1.0
        return s, s

    def physical_to_logical(
        self, px: float, py: float, image_size: tuple[int, int]
    ) -> tuple[float, float]:
        """Map a PipeWire physical pixel (px, py) 1:1 to monitor-local logical coordinates."""
        sx, sy = self.effective_scale(image_size)
        lx = max(0.0, min(self.width - 1.0, float(px) / sx))
        ly = max(0.0, min(self.height - 1.0, float(py) / sy))
        return lx, ly

    def logical_to_physical(
        self, lx: float, ly: float, image_size: tuple[int, int]
    ) -> tuple[float, float]:
        """Map a monitor-local logical coordinate (lx, ly) 1:1 to PipeWire physical pixels."""
        sx, sy = self.effective_scale(image_size)
        img_w, img_h = max(1, int(image_size[0])), max(1, int(image_size[1]))
        px = max(0.0, min(img_w - 1.0, float(lx) * sx))
        py = max(0.0, min(img_h - 1.0, float(ly) * sy))
        return px, py

    def to_normalized(self, x: float, y: float) -> tuple[float, float]:
        nx = max(0.0, min(1.0, x / self.width))
        ny = max(0.0, min(1.0, y / self.height))
        return nx, ny

    def ground(self, raw: dict, image_size: tuple[int, int]) -> dict:
        img_w, img_h = image_size
        sx, sy = self.effective_scale(image_size)
        state: dict = {
            "app": raw.get("app") or "",
            "window": raw.get("window") or "",
            "pid": raw.get("pid"),
            "protected": bool(raw.get("protected", False)),
            "size": [self.width, self.height],
            "pixels": [img_w, img_h],
            "scale": round(sx, 4),
            "origin": [self.x, self.y],
            "workarea": list(self.workarea) if self.workarea else None,
            "nodes": [],
        }
        if not raw.get("ok") or raw.get("protected"):
            return state
        raw_nodes = list(raw.get("nodes") or ())
        # Detect if an app (e.g., XWayland / Chromium under fractional DPI) emits physical extents
        # exceeding logical monitor bounds while fitting within the physical PipeWire frame.
        phys_coords = False
        if sx > 1.05 and sy > 1.05:
            max_rx = 0.0
            max_ry = 0.0
            for item in raw_nodes:
                r = item.get("rect") or []
                if len(r) == 4:
                    max_rx = max(max_rx, float(r[0] + r[2]) - self.x * sx)
                    max_ry = max(max_ry, float(r[1] + r[3]) - self.y * sy)
            if (max_rx > self.width * 1.04 or max_ry > self.height * 1.04) and max_rx <= img_w * 1.05 and max_ry <= img_h * 1.05:
                phys_coords = True

        def add_keyboard_target(item):
            if item.get("focused") and state["pid"]:
                state["nodes"].append(
                    dict(
                        item,
                        id=len(state["nodes"]),
                        keyboard_only=True,
                        clickable=False,
                        rect=[],
                        center=[],
                        pixel_rect=[],
                    )
                )

        for item in raw_nodes:
            if item.get("keyboard_only") or len(item.get("rect") or ()) != 4:
                add_keyboard_target(item)
                continue
            x, y, w, h = item["rect"]
            if phys_coords:
                x = round((x - self.x * sx) / sx)
                y = round((y - self.y * sy) / sy)
                w = max(1, round(w / sx))
                h = max(1, round(h / sy))
            else:
                x -= self.x
                y -= self.y
            if min(x, y) < 0 or min(w, h) < 1 or x + w > self.width or y + h > self.height:
                add_keyboard_target(item)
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
    is_partial = not exact
    if not pool:
        return None
    if near is None:
        return pool[0] if len(pool) == 1 else None
    nx, ny = near
    ranked = sorted(pool, key=lambda n: math.hypot(n["center"][0] - nx, n["center"][1] - ny))
    best = ranked[0]
    dist = math.hypot(best["center"][0] - nx, best["center"][1] - ny)
    # Require tighter proximity on substring/partial matches so e.g. YouTube "Search"
    # never gets pulled 45px upward into Chrome's "Address and search bar".
    if is_partial:
        if dist <= min(max_snap_px, 38.0) and abs(best["center"][1] - ny) <= 28.0:
            return best
        return None
    if dist <= max_snap_px:
        return best
    return None


def monitor_info(display) -> tuple[list[int], list[int]]:
    m = display.get_primary_monitor() or display.get_monitor(0)
    g = m.get_geometry()
    area = m.get_workarea()
    try:
        scale_factor = int(m.get_scale_factor() or 1)
    except Exception:
        scale_factor = 1
    return [g.x, g.y, g.width, g.height, display.get_n_monitors(), scale_factor], [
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


def _current_window(a):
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
                if title not in OVERLAY_TITLES:
                    windows.append((active, app, win, title, app_name, flags))
            except Exception:
                continue
    chosen = [w for w in windows if w[0]] or windows
    return chosen[0] if len(chosen) == 1 else None


def _focus_id(obj) -> str:
    path = getattr(obj, "path", None)
    if isinstance(path, str) and path.startswith("/"):
        return path
    # Some accessible proxies do not expose a D-Bus path. Use a bounded
    # structural path instead of the field name, value or screen position.
    indices = []
    try:
        for _ in range(80):
            index = obj.getIndexInParent()
            if index < 0:
                break
            indices.append(str(index))
            obj = obj.parent
            if obj is None:
                break
    except Exception:
        return ""
    return "index:" + "/".join(reversed(indices)) if indices else ""


def _text_metrics(obj) -> dict:
    """Collect counts only. Never request a substring or selection text."""
    metrics = {}
    try:
        text = obj.queryText()
    except Exception:
        return metrics
    for key, prop in (("character_count", "characterCount"), ("caret_offset", "caretOffset")):
        try:
            value = getattr(text, prop)
            if isinstance(value, int) and value >= 0:
                metrics[key] = int(value)
        except Exception:
            pass
    try:
        n = text.getNSelections()
        if 0 <= n <= 8:
            length = 0
            for i in range(n):
                start, end = text.getSelection(i)
                if min(start, end) < 0:
                    return metrics
                length += abs(end - start)
            metrics["selected_length"] = length
    except Exception:
        pass
    return metrics


_PASSWORD_FIELD_NAME_RE = re.compile(
    r"\b(?:password|passwd|passcode|one[- ]?time\s+(?:code|password)|2fa\s+code)\b",
    re.I,
)


def _focus_node(obj, state, role, a):
    """Extract only the facts needed to authorize and verify key presses.

    Only genuine password input fields are treated as protected — never Terminals,
    code editors, browser tabs, or chat windows mentioning words like 'token' or 'key'.
    """
    role_low = (role or "").lower()
    if "password" in role_low:
        return None
    enabled = state.contains(a.STATE_ENABLED) or state.contains(a.STATE_SENSITIVE)
    editable = state.contains(a.STATE_EDITABLE) and not state.contains(a.STATE_READ_ONLY)
    name = str(obj.name or "")
    if (
        editable
        and role_low in ("entry", "text")
        and len(name) <= 48
        and _PASSWORD_FIELD_NAME_RE.search(name)
    ):
        return None
    node = dict(
        focus_id=_focus_id(obj),
        role=role,
        name="",
        focused=True,
        enabled=enabled,
        editable=editable,
        keyboard_only=True,
        rect=[],
        clickable=False,
    )
    if enabled and editable:
        node.update(_text_metrics(obj))
    return node


def _focused_descendant(a, window, deadline):
    # Ask the app for just the currently focused accessible, without pulling
    # all descendants of a complex web page over D-Bus.
    try:
        collection = window.queryCollection()
        match = collection.MATCH_ALL
        rule = collection.createMatchRule(
            a.StateSet.new([a.STATE_FOCUSED]), match, [], match, [], match, [], match, False
        )
        matches = collection.getMatches(rule, collection.SORT_ORDER_CANONICAL, 2, True)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            return None
    except Exception:
        pass

    # GTK and some browser versions lack Collection. Traverse lazily and
    # stop immediately at focus, independently of the visual 120-node limit.
    queue = deque([window])
    while queue and time.monotonic() < deadline:
        for child in _children(queue.popleft(), 2048):
            if time.monotonic() >= deadline:
                return None
            try:
                if child.getState().contains(a.STATE_FOCUSED):
                    return child
                if child.childCount and child.getRole() != a.ROLE_PASSWORD_TEXT:
                    queue.append(child)
            except Exception:
                continue
    return None


class FocusLookup:
    """Cache an event source, never the answer to a focus query."""

    def __init__(self):
        self.target = None

    def change(self, event):
        if event.type == "object:state-changed:focused" and event.detail1:
            self.target = event.source
        else:
            self.target = None

    def _active_ancestor(self, a):
        obj = self.target
        if obj is None:
            return None
        try:
            obj.clearCache()
            if not obj.getState().contains(a.STATE_FOCUSED):
                return None
            app = obj.getApplication()
            for _ in range(80):
                parent = obj.parent
                if parent is None:
                    break
                if parent == app:
                    flags = obj.getState()
                    if not flags.contains(a.STATE_ACTIVE):
                        return None
                    title, name = obj.name or "", app.name or ""
                    if title in OVERLAY_TITLES or "skydive" in name.lower():
                        return None
                    return True, app, obj, title, name, flags
                obj = parent
        except Exception:
            pass
        return None

    def read(self, a):
        unavailable = {"ok": False, "nodes": []}
        deadline = time.monotonic() + 0.35
        chosen = self._active_ancestor(a)
        if chosen is None:
            self.target = None
            chosen = _current_window(a)
            if chosen is None or not chosen[0]:
                return unavailable
            self.target = _focused_descendant(a, chosen[2], deadline)
        _, app, window, title, app_name, _ = chosen
        obj = self.target
        if obj is None:
            return unavailable
        flags = obj.getState()
        pid = app.get_process_id()
        if (
            not pid
            or not flags.contains(a.STATE_FOCUSED)
            or not window.getState().contains(a.STATE_ACTIVE)
        ):
            self.target = None
            return unavailable
        node = _focus_node(obj, flags, _visible_role(obj, a), a)
        if node is None:
            return {"ok": True, "protected": True, "nodes": []}
        return dict(ok=True, app=app_name[:72], window=title[:120], pid=pid, nodes=[node])


def _invoke_accessible(obj, a, *, editable: bool = False) -> dict:
    """Activate or focus an AT-SPI2 widget directly over D-Bus without moving the user's hardware mouse!"""
    try:
        role = _visible_role(obj, a).lower()
        if "password" in role:
            return {"ok": False, "error": "Protected password field"}
        state = obj.getState()
        if not (state.contains(a.STATE_ENABLED) or state.contains(a.STATE_SENSITIVE)):
            return {"ok": False, "error": "Element disabled"}
    except Exception as exc:
        return {"ok": False, "error": f"Element stale: {exc}"}

    focused_ok = False
    if editable:
        try:
            comp = obj.queryComponent()
            if comp and comp.grabFocus():
                focused_ok = True
        except Exception:
            pass

    preferred = ("click", "press", "activate", "jump", "toggle", "select", "open")
    try:
        act = obj.queryAction()
        n = int(act.nActions) if act else 0
        if n > 0:
            best_idx = 0
            best_rank = len(preferred) + 1
            best_name = ""
            for i in range(min(n, 8)):
                try:
                    aname = (act.getName(i) or "").strip().lower()
                except Exception:
                    aname = ""
                for rank, kw in enumerate(preferred):
                    if aname == kw or kw in aname:
                        if rank < best_rank:
                            best_rank = rank
                            best_idx = i
                            best_name = aname
                        break
            if act.doAction(best_idx):
                return {"ok": True, "method": "atspi_action", "action": best_name or f"action:{best_idx}"}
    except Exception:
        pass

    if focused_ok:
        return {"ok": True, "method": "atspi_focus", "action": "grabFocus"}
    if not editable:
        try:
            comp = obj.queryComponent()
            if comp and comp.grabFocus():
                return {"ok": True, "method": "atspi_focus", "action": "grabFocus"}
        except Exception:
            pass
    return {"ok": False, "error": "No direct AT-SPI2 action available"}


def scan(a, geometry: list[int], area: list[int], ref_store: dict | None = None) -> dict:
    if ref_store is not None:
        ref_store.clear()
    deadline = time.monotonic() + 0.22
    chosen = _current_window(a)
    if chosen is None:
        return dict(ok=True, app="", window="", pid=None, nodes=[])
    active, app, window, title, app_name, window_flags = chosen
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
    for index in range(900):
        if not queue or time.monotonic() > deadline:
            break
        obj = queue.popleft()
        try:
            state = window_flags if obj is window else obj.getState()
            focused = state.contains(a.STATE_FOCUSED)
            if focused or state.contains(a.STATE_SHOWING):
                role = _visible_role(obj, a)
                if "password" in role.lower():
                    if active and focused:
                        return {"ok": True, "protected": True, "nodes": []}
                    continue
                candidates.append((obj, role, state, focused, role in CLICKABLE))
        except Exception:
            pass
        remaining = 899 - index - len(queue)
        if remaining > 0:
            for child in _children(obj, remaining):
                if time.monotonic() >= deadline:
                    break
                queue.append(child)

    candidates.sort(key=lambda item: (not item[3], not item[4]))
    unique = {}
    deadline += 0.08
    for obj, role, state, focused, clickable in candidates:
        if not focused and (len(unique) >= 120 or time.monotonic() > deadline):
            break
        try:
            target = None
            if active and focused:
                target = _focus_node(obj, state, role, a)
                if target is None:
                    return {"ok": True, "protected": True, "nodes": []}
            name = (
                ""
                if target and target["editable"]
                else " ".join((title if obj is window else obj.name or "").split())[:96]
            )
            if not (name or focused or clickable):
                continue
            rect = []
            try:
                x0, y0 = dx, dy
                if obj is window:
                    box = bounds
                elif gtk4 and offset is None:
                    box = None
                elif gtk4:
                    box = obj.queryComponent().getExtents(a.WINDOW_COORDS)
                    x0, y0 = offset
                else:
                    box = obj.queryComponent().getExtents(a.DESKTOP_COORDS)
                if box is not None and min(box.width, box.height) > 0:
                    rect = [box.x + x0, box.y + y0, box.width, box.height]
            except Exception:
                pass
            if not rect and not target:
                continue
            node = target or dict(
                role=role,
                focused=focused,
                enabled=state.contains(a.STATE_ENABLED) or state.contains(a.STATE_SENSITIVE),
                editable=state.contains(a.STATE_EDITABLE),
            )
            node.update(
                name=name, rect=rect, clickable=bool(rect and clickable), keyboard_only=not rect
            )
            if ref_store is not None and rect:
                ref_id = f"n{len(ref_store) + 1}"
                ref_store[ref_id] = obj
                node["atspi_ref"] = ref_id
            for key in CONTROL_STATES:
                node[key] = state.contains(getattr(a, "STATE_" + key.upper()))
            unique[role, name, tuple(rect), focused, node.get("focus_id")] = node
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

    lookup = FocusLookup()
    ref_store: dict[str, object] = {}

    def change(event) -> None:
        lookup.change(event)
        emit({"change": True})

    def _read_line_fd0() -> bytes:
        buf = bytearray()
        while len(buf) < 128:
            ch = os.read(0, 1)
            if not ch or ch == b"\n":
                break
            buf.extend(ch)
        return bytes(buf)

    def request(_fd, _cond) -> bool:
        command = os.read(0, 1)
        if not command:
            a.Registry.stop()
            return False
        try:
            if command == b"f":
                emit(lookup.read(a))
            elif command == b"a":
                raw_arg = _read_line_fd0().decode("ascii", errors="ignore").strip()
                ref_id, _, ed_flag = raw_arg.partition(":")
                obj = ref_store.get(ref_id)
                if obj is None:
                    emit({"ok": False, "error": "Unknown or stale AT-SPI2 reference"})
                else:
                    emit(_invoke_accessible(obj, a, editable=(ed_flag == "1")))
            else:
                geometry, _ = monitor_info(display)
                result = scan(a, geometry, area, ref_store=ref_store)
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
    emit({"ready": monitor_info(display)[0], "workarea": area})
    a.Registry.start(gil=False)


class Accessibility:
    def __init__(self, on_change=None):
        self.on_change = on_change
        self.proc = None
        self.reader = None
        self.reply: asyncio.Future | None = None
        self.display: list[int] = [0, 0, 1920, 1080, 1, 1]
        self.workarea: list[int] | None = None
        self.generation = 0
        self._lock = asyncio.Lock()

    async def prepare(self) -> None:
        if self.proc is not None and self.proc.returncode is None:
            return
        env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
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
        ready_msg = json.loads(line)
        self.display = ready_msg["ready"]
        self.workarea = ready_msg.get("workarea")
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
            # Losing the event stream also loses our guarantee of stable focus.
            self.generation += 1
            if self.reply and not self.reply.done():
                self.reply.set_result({"ok": False, "nodes": []})

    async def tree(self, timeout: float = 1.5) -> dict:
        return await self._request(b"?", timeout)

    async def focus(self, timeout: float = 0.55) -> dict:
        return await self._request(b"f", timeout)

    async def invoke(self, ref_id: str, *, editable: bool = False, timeout: float = 0.45) -> dict:
        """Directly click/activate an AT-SPI2 element via D-Bus without moving the user's hardware mouse."""
        clean_ref = "".join(ch for ch in str(ref_id or "") if ch.isalnum())[:16]
        if not clean_ref:
            return {"ok": False, "error": "Missing AT-SPI2 ref"}
        cmd = f"a{clean_ref}:{1 if editable else 0}\n".encode("ascii")
        return await self._request(cmd, timeout)

    async def _request(self, command: bytes, seconds: float) -> dict:
        """Bound queueing and scan time without reassigning a late reply."""
        unavailable = {"ok": False, "nodes": []}
        try:
            async with asyncio.timeout(seconds), self._lock:
                # The worker sends unnumbered replies. Keep exactly one request
                # in flight, even when its caller times out or is interrupted.
                if self.reply is not None and not self.reply.done():
                    await asyncio.shield(self.reply)
                if not self.proc or not self.reader or self.reader.done():
                    return unavailable
                assert self.proc.stdin
                self.proc.stdin.write(command)
                reply = self.reply = asyncio.get_running_loop().create_future()
                await self.proc.stdin.drain()
                return await asyncio.shield(reply)
        except (ConnectionError, TimeoutError):
            return unavailable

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
        self.reply = None


if __name__ == "__main__":
    worker()
