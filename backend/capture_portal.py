"""Fedora 45 Wayland ScreenCast + RemoteDesktop portal capture & PipeWire JPEG encoder.

Preserves persistent restore tokens (scoped cleanly per desktop .scope vs terminal),
streams 1024px-max Q75 JPEG frames via GStreamer pipewiresrc on demand (1 FPS when active,
paused when idle), and exposes the EIS fd for libei pointer/keyboard input.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
import io
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import time

from dbus_next import Message, MessageType, Variant as V
from dbus_next.aio import MessageBus
import gi
from PIL import Image, ImageDraw, ImageFont

from atspi_tree import Accessibility, Monitor, summarize_elements

gi.require_version("Gst", "1.0")
gi.require_version("GstVideo", "1.0")
from gi.repository import Gst, GstVideo

ROOT = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "skydive-v2/backend"
DEST = "org.freedesktop.portal.Desktop"
BASE = "/org/freedesktop/portal/desktop"
PREFIX = "org.freedesktop.portal."
SC, RD = PREFIX + "ScreenCast", PREFIX + "RemoteDesktop"


def private(path: Path = ROOT) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or path.stat().st_uid != os.getuid():
        raise PermissionError(path)
    path.chmod(0o700)
    return path


def atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name("." + secrets.token_hex(12))
    with tmp.open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(data)
    tmp.replace(path)


def _token() -> str:
    return "sky" + secrets.token_hex(14)


def portal_scope() -> str:
    """Separate restore tokens for GNOME .desktop scopes vs terminal runs."""
    try:
        text = Path("/proc/self/cgroup").read_text()
    except OSError:
        return ""
    match = re.search(r"/app-[^-]+-(.+?)-[0-9a-f]+\.scope\b", text)
    if not match:
        return ""
    raw = match[1].replace("\\x2d", "-")
    clean = re.sub(r"[^a-zA-Z0-9._-]", "_", raw)
    return clean if "." in clean else ""


def _unpack(options: dict) -> dict:
    return {k: v.value for k, v in options.items()}


def _ruler_font(size: int = 16):
    for font_path in (
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf",
        "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
    ):
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


_RULER_FONT = _ruler_font(15)
_SOM_FONT = _ruler_font(12)

PILL_GUARD_NORM_BOX = (340.0, 0.0, 660.0, 95.0)


def _box_iou(a: list[int] | tuple[int, int, int, int], b: list[int] | tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / float(union) if union > 0 else 0.0


def _in_pill_guard_logical(cx: float, cy: float, lw: float, lh: float) -> bool:
    nx = (cx / max(1.0, lw)) * 1000.0
    ny = (cy / max(1.0, lh)) * 1000.0
    x1, y1, x2, y2 = PILL_GUARD_NORM_BOX
    return x1 <= nx <= x2 and y1 <= ny <= y2


def ocr_extract_elements(
    image: Image.Image | None,
    monitor: Monitor,
    *,
    max_width: int = 900,
    timeout: float = 0.55,
) -> list[dict]:
    """Fast optional full-frame OCR word/phrase detector for web canvases lacking AT-SPI2 nodes."""
    if image is None:
        return []
    tess = shutil.which("tesseract")
    if not tess:
        return []
    iw, ih = image.size
    if iw < 64 or ih < 64:
        return []
    work = image
    downscale = 1.0
    if iw > max_width:
        downscale = max_width / float(iw)
        work = image.resize((max_width, max(1, round(ih * downscale))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    work.save(buf, format="PNG")
    try:
        out = subprocess.check_output(
            [tess, "stdin", "stdout", "--psm", "11", "tsv"],
            input=buf.getvalue(),
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        ).decode("utf-8", errors="ignore")
    except (OSError, subprocess.SubprocessError):
        return []

    raw_words: list[dict] = []
    for line in out.splitlines()[1:]:
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        text = cols[11].strip()
        if not text or len(text) < 2:
            continue
        try:
            conf = float(cols[10])
            bx, by, bw, bh = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9])
        except ValueError:
            continue
        if conf < 45.0 or bw < 10 or bh < 8:
            continue
        px1 = bx / downscale
        py1 = by / downscale
        px2 = (bx + bw) / downscale
        py2 = (by + bh) / downscale
        lx1, ly1 = monitor.physical_to_logical(px1, py1, (iw, ih))
        lx2, ly2 = monitor.physical_to_logical(px2, py2, (iw, ih))
        lw_box, lh_box = max(1, round(lx2 - lx1)), max(1, round(ly2 - ly1))
        if lw_box < 12 or lh_box < 10:
            continue
        raw_words.append(
            {
                "text": text,
                "x": round(lx1),
                "y": round(ly1),
                "w": lw_box,
                "h": lh_box,
            }
        )

    # Merge adjacent words on the same horizontal line into clean clickable phrase boxes
    raw_words.sort(key=lambda r: (round(r["y"] / 12), r["x"]))
    merged: list[dict] = []
    for witem in raw_words:
        if merged:
            prev = merged[-1]
            same_line = abs(prev["y"] - witem["y"]) <= max(10, min(prev["h"], witem["h"]))
            gap = witem["x"] - (prev["x"] + prev["w"])
            if same_line and -4 <= gap <= 16 and len(prev["text"]) + len(witem["text"]) < 42:
                nx1 = min(prev["x"], witem["x"])
                ny1 = min(prev["y"], witem["y"])
                nx2 = max(prev["x"] + prev["w"], witem["x"] + witem["w"])
                ny2 = max(prev["y"] + prev["h"], witem["y"] + witem["h"])
                prev["x"], prev["y"], prev["w"], prev["h"] = nx1, ny1, nx2 - nx1, ny2 - ny1
                prev["text"] = f"{prev['text']} {witem['text']}"
                continue
        merged.append(dict(witem))

    out_items: list[dict] = []
    for item in merged:
        rx, ry, rw, rh = item["x"], item["y"], item["w"], item["h"]
        cx, cy = round(rx + rw / 2.0), round(ry + rh / 2.0)
        if _in_pill_guard_logical(cx, cy, monitor.width, monitor.height):
            continue
        out_items.append(
            {
                "name": item["text"][:48],
                "role": "ocr",
                "rect": [rx, ry, rw, rh],
                "center": [cx, cy],
                "source": "ocr",
                "focused": False,
                "editable": False,
            }
        )
    return out_items


def build_som_elements(
    state: dict | None,
    image: Image.Image | None,
    monitor: Monitor,
    *,
    run_ocr: bool = True,
    max_elements: int = 48,
) -> list[dict]:
    """Collect, filter, deduplicate, and number visible interactive elements [1]..[N] for Set-of-Mark."""
    lw = max(1, int(monitor.width))
    lh = max(1, int(monitor.height))
    candidates: list[dict] = []

    for node in (state or {}).get("nodes") or ():
        if not node.get("enabled", True):
            continue
        rect = node.get("rect") or []
        if len(rect) != 4:
            continue
        rx, ry, rw, rh = [int(v) for v in rect]
        # Filter tiny noise boxes and full-window container frames
        if rw < 12 or rh < 10 or (rw * rh) < 180:
            continue
        if rw > lw * 0.85 and rh > lh * 0.80:
            continue
        name = " ".join((node.get("name") or "").split())[:48]
        is_interactive = bool(node.get("clickable") or node.get("editable") or node.get("focused"))
        if not is_interactive and not name:
            continue
        cx, cy = round(rx + rw / 2.0), round(ry + rh / 2.0)
        if _in_pill_guard_logical(cx, cy, lw, lh):
            continue
        candidates.append(
            {
                "name": name or (node.get("role") or "control"),
                "role": str(node.get("role") or "control"),
                "rect": [rx, ry, rw, rh],
                "center": [cx, cy],
                "source": "atspi",
                "atspi_ref": node.get("atspi_ref"),
                "focused": bool(node.get("focused", False)),
                "editable": bool(node.get("editable", False)),
                "priority": (
                    0 if node.get("focused") else (1 if node.get("editable") else (2 if node.get("clickable") else 3))
                ),
            }
        )

    # Supplement with fast downscaled OCR when AT-SPI2 exposes few elements overall OR few in the
    # page body (below y=110 browser toolbars) so web/canvas buttons always get clickable [N] badges!
    content_candidates = sum(1 for c in candidates if c["rect"][1] > 110)
    if run_ocr and image is not None and (len(candidates) < 12 or content_candidates < 12):
        for ocr_el in ocr_extract_elements(image, monitor):
            ocr_el["priority"] = 4
            candidates.append(ocr_el)

    # Keep the first accessible label when nested nodes differ only by
    # rounding. Prefer a tighter target for genuinely different bounds.
    candidates.sort(key=lambda c: c["priority"])
    kept: list[dict] = []
    for cand in candidates:
        cx, cy = cand["center"]
        duplicate = False
        for index, existing in enumerate(kept):
            ex, ey = existing["center"]
            overlap = _box_iou(cand["rect"], existing["rect"])
            if overlap >= 0.55 or (abs(cx - ex) <= 14 and abs(cy - ey) <= 12):
                if (
                    overlap < 0.85 and cand["priority"] == existing["priority"]
                    and cand["rect"][2] * cand["rect"][3] < existing["rect"][2] * existing["rect"][3]
                ):
                    kept[index] = cand
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
        if len(kept) >= max_elements:
            break

    # Number deterministically in visual reading order (top-to-bottom bands, left-to-right)
    kept.sort(key=lambda c: (round(c["rect"][1] / 22), c["rect"][0]))
    som: list[dict] = []
    for idx, item in enumerate(kept, 1):
        cx, cy = item["center"]
        som.append(
            {
                "id": idx,
                "name": item["name"],
                "role": item["role"],
                "rect": item["rect"],
                "center": [cx, cy],
                "norm_center": [round(cx * 1000 / lw), round(cy * 1000 / lh)],
                "source": item["source"],
                "atspi_ref": item.get("atspi_ref"),
                "focused": item["focused"],
                "editable": item["editable"],
            }
        )
    return som


def format_som_summary(state: dict, som_elements: list[dict]) -> str:
    """Format compact [SOM_ELEMENTS] index matching the [1]..[N] tags drawn on Gemini's screenshot."""
    app = (state or {}).get("app") or "Desktop"
    win = (state or {}).get("window") or ""
    scale = (state or {}).get("scale", 1.0)
    header = f"Set-of-Mark [N] tags + 0..1000 fallback | App: {app}"
    if win:
        header += f" | Window: {win[:72]}"
    header += f" | Scale: {scale}x"
    if (state or {}).get("protected"):
        return header + "\n[Protected password field visible — never type credentials]"
    if not som_elements:
        return summarize_elements(state)
    lines = [header]
    for el in som_elements:
        flags = []
        if el.get("focused"):
            flags.append("focused")
        if el.get("editable"):
            flags.append("editable")
        tag = f" ({','.join(flags)})" if flags else ""
        nx, ny = el["norm_center"]
        lines.append(f'[{el["id"]}] {el["role"]} "{el["name"][:44]}"{tag} @({nx},{ny})')
    return "\n".join(lines)


def encode_jpeg(
    image: Image.Image,
    *,
    max_width: int = 1280,
    quality: int = 80,
    ruler: bool = True,
    som_elements: list[dict] | None = None,
    logical_size: tuple[int, int] | None = None,
) -> tuple[bytes, tuple[int, int]]:
    """Sharp downscale to <= max_width px with 4-edge 100..900 rulers and Set-of-Mark [N] badges."""
    frame = image
    if frame.width > max_width:
        target_h = max(1, round(frame.height * max_width / frame.width))
        frame = frame.resize((max_width, target_h), Image.Resampling.BICUBIC)
    else:
        frame = frame.copy()

    if (ruler or som_elements) and frame.width >= 320 and frame.height >= 200:
        w, h = frame.size
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        if ruler:
            # Subtle 50-unit edge tick marks (clean interior, no visual clutter over text)
            for val in range(50, 1000, 100):
                gx = round(val * w / 1000.0)
                gy = round(val * h / 1000.0)
                draw.line([(gx, 0), (gx, 10)], fill=(56, 189, 248, 175), width=2)
                draw.line([(gx, h - 10), (gx, h)], fill=(56, 189, 248, 175), width=2)
                draw.line([(0, gy), (10, gy)], fill=(56, 189, 248, 175), width=2)
                draw.line([(w - 10, gy), (w, gy)], fill=(56, 189, 248, 175), width=2)
            # Crisp 100..900 calibration lines + large bold 4-edge numeric badges readable at any resolution
            for val in range(100, 1000, 100):
                gx = round(val * w / 1000.0)
                gy = round(val * h / 1000.0)
                draw.line([(gx, 0), (gx, h)], fill=(56, 189, 248, 48), width=1)
                draw.line([(0, gy), (w, gy)], fill=(56, 189, 248, 48), width=1)
                tag = str(val)
                draw.rectangle([gx - 18, 0, gx + 18, 18], fill=(15, 23, 42, 210))
                draw.text((gx - 15, 0), tag, fill=(248, 250, 252, 255), font=_RULER_FONT)
                draw.rectangle([gx - 18, h - 19, gx + 18, h], fill=(15, 23, 42, 210))
                draw.text((gx - 15, h - 18), tag, fill=(248, 250, 252, 255), font=_RULER_FONT)
                draw.rectangle([0, gy - 9, 34, gy + 10], fill=(15, 23, 42, 210))
                draw.text((2, gy - 9), tag, fill=(248, 250, 252, 255), font=_RULER_FONT)
                draw.rectangle([w - 35, gy - 9, w, gy + 10], fill=(15, 23, 42, 210))
                draw.text((w - 33, gy - 9), tag, fill=(248, 250, 252, 255), font=_RULER_FONT)

        if som_elements:
            lw = float(logical_size[0]) if logical_size and logical_size[0] > 0 else float(w)
            lh = float(logical_size[1]) if logical_size and logical_size[1] > 0 else float(h)
            sx, sy = w / lw, h / lh
            for el in som_elements:
                rx, ry, rw, rh = el["rect"]
                bx1 = max(0, min(w - 2, round(rx * sx)))
                by1 = max(0, min(h - 2, round(ry * sy)))
                bx2 = max(bx1 + 2, min(w - 1, round((rx + rw) * sx)))
                by2 = max(by1 + 2, min(h - 1, round((ry + rh) * sy)))
                focused = bool(el.get("focused"))
                border_col = (250, 204, 21, 210) if focused else (56, 189, 248, 155)
                draw.rectangle([bx1, by1, bx2, by2], outline=border_col, width=1)
                tag = str(el["id"])
                tw = 8 * len(tag) + 6
                th = 15
                tx = max(0, min(w - tw - 1, bx1))
                ty = max(0, by1 - th) if by1 >= th + 2 else min(h - th - 1, by1)
                badge_bg = (217, 119, 6, 238) if focused else (15, 23, 42, 238)
                badge_border = (254, 240, 138, 255) if focused else (250, 204, 21, 245)
                draw.rectangle([tx, ty, tx + tw, ty + th], fill=badge_bg, outline=badge_border, width=1)
                draw.text((tx + 3, ty), tag, fill=(255, 255, 255, 255), font=_SOM_FONT)

        frame = Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")

    buf = io.BytesIO()
    frame.save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue(), frame.size


def encode_zoom_jpeg(
    image: Image.Image,
    *,
    center_nx: float,
    center_ny: float,
    span_norm: float = 320.0,
    out_width: int = 960,
    quality: int = 84,
) -> tuple[bytes, dict]:
    """Crop a ~3x zoomed patch around (center_nx, center_ny) labeled in global 0..1000 coords."""
    if 0.0 <= center_nx <= 1.0 and 0.0 <= center_ny <= 1.0:
        center_nx *= 1000.0
        center_ny *= 1000.0
    img_w, img_h = image.size
    half = span_norm / 2.0
    nx1 = max(0.0, min(1000.0 - span_norm, center_nx - half))
    ny1 = max(0.0, min(1000.0 - span_norm, center_ny - half))
    nx2 = min(1000.0, nx1 + span_norm)
    ny2 = min(1000.0, ny1 + span_norm)

    px1 = round(nx1 * img_w / 1000.0)
    py1 = round(ny1 * img_h / 1000.0)
    px2 = max(px1 + 16, round(nx2 * img_w / 1000.0))
    py2 = max(py1 + 16, round(ny2 * img_h / 1000.0))

    crop = image.crop((px1, py1, px2, py2))
    target_h = max(1, round(crop.height * out_width / max(1, crop.width)))
    zoomed = crop.resize((out_width, target_h), Image.Resampling.BICUBIC)

    w, h = zoomed.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    step = 25
    start_x = int((nx1 // step + 1) * step)
    for xv in range(start_x, int(nx2), step):
        gx = round((xv - nx1) / (nx2 - nx1) * w)
        major = xv % 50 == 0
        draw.line([(gx, 0), (gx, h)], fill=(56, 189, 248, 70 if major else 30), width=1)
        if major:
            draw.rectangle([gx - 13, 0, gx + 13, 12], fill=(15, 23, 42, 200))
            draw.text((gx - 11, 1), str(xv), fill=(248, 250, 252, 250))
            draw.rectangle([gx - 13, h - 12, gx + 13, h], fill=(15, 23, 42, 200))
            draw.text((gx - 11, h - 11), str(xv), fill=(248, 250, 252, 250))
    start_y = int((ny1 // step + 1) * step)
    for yv in range(start_y, int(ny2), step):
        gy = round((yv - ny1) / (ny2 - ny1) * h)
        major = yv % 50 == 0
        draw.line([(0, gy), (w, gy)], fill=(56, 189, 248, 70 if major else 30), width=1)
        if major:
            draw.rectangle([0, gy - 6, 24, gy + 6], fill=(15, 23, 42, 200))
            draw.text((2, gy - 6), str(yv), fill=(248, 250, 252, 250))
            draw.rectangle([w - 25, gy - 6, w, gy + 6], fill=(15, 23, 42, 200))
            draw.text((w - 23, gy - 6), str(yv), fill=(248, 250, 252, 250))

    zoomed = Image.alpha_composite(zoomed.convert("RGBA"), overlay).convert("RGB")
    buf = io.BytesIO()
    zoomed.save(buf, format="JPEG", quality=quality, optimize=False)
    meta = {"nx1": round(nx1), "ny1": round(ny1), "nx2": round(nx2), "ny2": round(ny2)}
    return buf.getvalue(), meta


_TARGET_STOP_WORDS = frozenset(
    (
        "click",
        "clicks",
        "clicking",
        "tap",
        "tapping",
        "press",
        "pressing",
        "select",
        "selecting",
        "open",
        "opening",
        "hit",
        "the",
        "a",
        "an",
        "on",
        "in",
        "at",
        "to",
        "for",
        "of",
        "this",
        "that",
        "button",
        "btn",
        "link",
        "icon",
        "tab",
        "field",
        "input",
        "box",
        "textbox",
        "menu",
        "item",
        "option",
        "checkbox",
        "radio",
        "toggle",
        "switch",
        "badge",
        "element",
        "control",
        "label",
        "area",
        "bar",
        "card",
        "tile",
        "target",
    )
)
_GENERIC_SOM_NAMES = frozenset(
    (
        "control",
        "button",
        "push button",
        "panel",
        "frame",
        "image",
        "icon",
        "link",
        "text",
        "entry",
        "group",
        "section",
        "ocr",
    )
)


def extract_target_label(target_description: str, label: str = "") -> str:
    """Extract a crisp searchable UI label from label or target_description by stripping generic filler words."""
    clean_lbl = re.sub(r"\[\d+\]", " ", str(label or "")).strip()
    clean_lbl = " ".join(clean_lbl.split())
    if clean_lbl:
        return clean_lbl[:64]
    raw = str(target_description or "").strip()
    if not raw:
        return ""
    quoted = re.search(r"""["'“”‘’]([^"'“”‘’]{1,48})["'“”‘’]""", raw)
    if quoted:
        inner = " ".join(quoted.group(1).split())
        if inner:
            return inner[:64]
    cleaned = re.sub(r"\[\d+\]", " ", raw)
    tokens = re.findall(r"[A-Za-z0-9_+.-]+", cleaned)
    meaningful = [tok for tok in tokens if tok.casefold() not in _TARGET_STOP_WORDS]
    if meaningful:
        return " ".join(meaningful)[:64]
    return " ".join(cleaned.split())[:64]


def _som_match_score(query: str, name: str) -> float:
    """Return normalized match similarity (0.0..1.0) between a target label and a Set-of-Mark element name."""
    q_norm = " ".join(re.findall(r"[a-z0-9]+", str(query or "").casefold()))
    n_norm = " ".join(re.findall(r"[a-z0-9]+", str(name or "").casefold()))
    if not q_norm or not n_norm:
        return 0.0
    if q_norm == n_norm:
        return 1.0
    q_compact = q_norm.replace(" ", "")
    n_compact = n_norm.replace(" ", "")
    if q_compact == n_compact:
        return 0.98
    if len(q_compact) >= 3 and (
        q_compact in n_compact or (len(n_compact) >= 3 and n_compact in q_compact)
    ):
        ratio = min(len(q_compact), len(n_compact)) / float(max(len(q_compact), len(n_compact)))
        return 0.78 + 0.17 * ratio
    q_toks = [t for t in q_norm.split() if len(t) >= 2 or t.isdigit()]
    n_toks = [t for t in n_norm.split() if len(t) >= 2 or t.isdigit()]
    if not q_toks or not n_toks:
        return 0.0
    q_set, n_set = set(q_toks), set(n_toks)
    overlap = len(q_set & n_set)
    if overlap <= 0:
        return 0.0
    return (overlap / float(len(q_set))) * 0.72 * (0.5 + 0.5 * (overlap / float(len(n_set))))


def resolve_som_target(
    som_map: dict[int, dict] | None,
    *,
    element_id: int | None = None,
    lx: float | None = None,
    ly: float | None = None,
    label: str = "",
    target_description: str = "",
    screen_size: tuple[int, int] = (1536, 864),
    max_dist_px: float = 200.0,
    strict_mismatch: bool = False,
) -> tuple[dict | None, str]:
    """Validate Set-of-Mark [N] IDs and promote raw (x, y) + target_description clicks to exact [N] centers."""
    if not som_map:
        return None, ""
    search_lbl = extract_target_label(target_description, label)
    elements = [el for el in som_map.values() if el.get("center") and el.get("rect")]
    if not elements:
        return None, ""

    def _dist(el: dict) -> float:
        if lx is None or ly is None:
            return 0.0
        cx, cy = float(el["center"][0]), float(el["center"][1])
        return ((cx - lx) ** 2 + (cy - ly) ** 2) ** 0.5

    def _best_by_label(*, allow_global_exact: bool = True) -> dict | None:
        if not search_lbl:
            return None
        exact_hits: list[tuple[float, float, dict]] = []
        partial_hits: list[tuple[float, float, dict]] = []
        for el in elements:
            name = str(el.get("name") or "")
            if not name or name.casefold() in _GENERIC_SOM_NAMES:
                continue
            sc = _som_match_score(search_lbl, name)
            if sc < 0.60:
                continue
            d = _dist(el)
            if sc >= 0.96:
                exact_hits.append((-sc, d, el))
            else:
                partial_hits.append((-sc, d, el))
        if exact_hits:
            exact_hits.sort(key=lambda item: (item[0], item[1]))
            _neg_sc, d, best = exact_hits[0]
            if lx is None or ly is None:
                return best if len(exact_hits) == 1 else None
            if d <= max_dist_px:
                return best
            if allow_global_exact and len(exact_hits) == 1 and d <= 340.0:
                return best
        if partial_hits:
            partial_hits.sort(key=lambda item: (item[0], item[1]))
            _neg_sc, d, best = partial_hits[0]
            if lx is None or ly is None:
                return best if len(partial_hits) == 1 and (-_neg_sc) >= 0.78 else None
            # Keep partial matches tight so e.g. webpage "Search" never jumps up into Chrome's address bar
            dy = abs(float(best["center"][1]) - ly)
            if d <= min(max_dist_px, 46.0) and dy <= 32.0:
                return best
        return None

    # 1. Explicit element_id validation + stale-badge auto-rebind
    if element_id is not None:
        som_el = som_map.get(element_id)
        if som_el is not None:
            el_name = str(som_el.get("name") or "").strip()
            if (
                search_lbl
                and el_name
                and el_name.casefold() not in _GENERIC_SOM_NAMES
                and _som_match_score(search_lbl, el_name) == 0.0
            ):
                rebound = _best_by_label(allow_global_exact=True)
                if rebound is not None and int(rebound["id"]) != int(som_el["id"]):
                    return rebound, "som_validated_rebind"
                if strict_mismatch:
                    return None, "som_mismatch"
            return som_el, "som_id"
        # Requested badge ID went stale after UI refresh: auto-recover if target_description uniquely matches a fresh [M]
        rebound = _best_by_label(allow_global_exact=True)
        if rebound is not None:
            return rebound, "som_label_snap"
        return None, ""

    # 2. Fallback (lx, ly) without element_id: match Set-of-Mark label first, then tightest containing/nearby box
    by_label = _best_by_label(allow_global_exact=True)
    if by_label is not None:
        return by_label, "som_label_snap"

    if lx is not None and ly is not None:
        sw = max(1.0, float(screen_size[0]))
        sh = max(1.0, float(screen_size[1]))
        margin = 16.0
        box_hits: list[tuple[int, float, float, dict]] = []
        for el in elements:
            rx, ry, rw, rh = [float(v) for v in el["rect"]]
            if rw <= 0 or rh <= 0:
                continue
            # Never snap onto giant page containers
            if (rw * rh) > (sw * sh * 0.20) or (rw > sw * 0.45 and rh > sh * 0.35):
                continue
            inside = (rx <= lx <= rx + rw) and (ry <= ly <= ry + rh)
            near_box = (rx - margin <= lx <= rx + rw + margin) and (ry - margin <= ly <= ry + rh + margin)
            if not near_box:
                continue
            el_name = str(el.get("name") or "").strip()
            # Never pull onto a box whose visible label explicitly contradicts target_description
            if (
                search_lbl
                and el_name
                and el_name.casefold() not in _GENERIC_SOM_NAMES
                and _som_match_score(search_lbl, el_name) == 0.0
            ):
                continue
            area = rw * rh
            box_hits.append((0 if inside else 1, area, _dist(el), el))
        if box_hits:
            box_hits.sort(key=lambda item: (item[0], item[1], item[2]))
            return box_hits[0][3], "som_box_snap"

    return None, ""


def ocr_refine_label(
    image: Image.Image | None,
    logical_size: tuple[int, int],
    lx: float,
    ly: float,
    label: str,
    *,
    radius_px: int = 160,
) -> tuple[float, float, str] | None:
    """Fast ~35ms dynamic-DPI local crop OCR snap (single words + merged multi-word phrases)."""
    if image is None or not label or not label.strip():
        return None
    tess = shutil.which("tesseract")
    if not tess:
        return None
    clean_label = extract_target_label(label) or label
    words = [w for w in re.findall(r"[a-z0-9]+", clean_label.casefold()) if len(w) >= 2 or w.isdigit()]
    if not words:
        return None
    full_norm = "".join(words)

    lw, lh = max(1.0, float(logical_size[0])), max(1.0, float(logical_size[1]))
    iw, ih = image.size
    sx, sy = iw / lw, ih / lh
    cx, cy = lx * sx, ly * sy
    rx, ry = radius_px * sx, radius_px * sy

    x1 = max(0, int(cx - rx))
    y1 = max(0, int(cy - ry))
    x2 = min(iw, int(cx + rx))
    y2 = min(ih, int(cy + ry))
    if x2 - x1 < 24 or y2 - y1 < 16:
        return None

    crop = image.crop((x1, y1, x2, y2))
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    try:
        out = subprocess.check_output(
            [tess, "stdin", "stdout", "--psm", "11", "tsv"],
            input=buf.getvalue(),
            stderr=subprocess.DEVNULL,
            timeout=0.35,
        ).decode("utf-8", errors="ignore")
    except (OSError, subprocess.SubprocessError):
        return None

    raw_boxes: list[dict] = []
    for line in out.splitlines()[1:]:
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        text = cols[11].strip()
        if not text:
            continue
        try:
            bx, by, bw, bh = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9])
        except ValueError:
            continue
        if bw <= 0 or bh <= 0:
            continue
        raw_boxes.append({"text": text, "x": bx, "y": by, "w": bw, "h": bh})

    # Merge adjacent same-line words so multi-word buttons ("Stay signed out", "Sign in") snap dead-center!
    raw_boxes.sort(key=lambda r: (round(r["y"] / max(10, int(12 * sy))), r["x"]))
    candidates: list[dict] = list(raw_boxes)
    if len(words) >= 2:
        merged: list[dict] = []
        for item in raw_boxes:
            if merged:
                prev = merged[-1]
                same_line = abs(prev["y"] - item["y"]) <= max(10, min(prev["h"], item["h"]))
                gap = item["x"] - (prev["x"] + prev["w"])
                if same_line and -6 <= gap <= int(22 * sx) and len(prev["text"]) + len(item["text"]) < 54:
                    nx1 = min(prev["x"], item["x"])
                    ny1 = min(prev["y"], item["y"])
                    nx2 = max(prev["x"] + prev["w"], item["x"] + item["w"])
                    ny2 = max(prev["y"] + prev["h"], item["y"] + item["h"])
                    prev["x"], prev["y"], prev["w"], prev["h"] = nx1, ny1, nx2 - nx1, ny2 - ny1
                    prev["text"] = f"{prev['text']} {item['text']}"
                    continue
            merged.append(dict(item))
        candidates.extend(merged)

    hits: list[tuple[int, float, float, float, str]] = []
    for cand in candidates:
        text = cand["text"]
        norm = re.sub(r"[^a-z0-9]+", "", text.casefold())
        if not norm:
            continue
        rank = 99
        if norm == full_norm:
            rank = 0
        elif full_norm in norm or (len(norm) >= 4 and norm in full_norm):
            rank = 1
        elif norm in words:
            rank = 2
        elif any(len(w) >= 4 and w in norm for w in words):
            rank = 3
        if rank < 99:
            gx = (x1 + cand["x"] + cand["w"] / 2.0) / sx
            gy = (y1 + cand["y"] + cand["h"] / 2.0) / sy
            dist = ((gx - lx) ** 2 + (gy - ly) ** 2) ** 0.5
            if dist <= radius_px:
                hits.append((rank, dist, gx, gy, text))
    if not hits:
        return None
    hits.sort(key=lambda item: (item[0], item[1]))
    _rank, _dist, gx, gy, matched = hits[0]
    return gx, gy, f"ocr:{matched}"


class Portal:
    def __init__(self) -> None:
        self.bus: MessageBus | None = None
        self.owner: str | None = None
        self.sessions: set[str] = set()
        self.waiting: dict[str, asyncio.Future] = {}
        self.lost = asyncio.Event()
        self.session: str | None = None
        self.revoked = False
        self.video: Video | None = None
        self.eis: int | None = None
        self.props: dict = {}

    async def connect(self) -> None:
        self.bus = await MessageBus(negotiate_unix_fd=True).connect()
        self.owner = (
            await self.call(
                "org.freedesktop.DBus",
                "GetNameOwner",
                "s",
                [DEST],
                dest="org.freedesktop.DBus",
                path="/org/freedesktop/DBus",
            )
        ).body[0]
        self.bus.add_message_handler(self._on_signal)
        for iface in ("Request", "Session"):
            await self.call(
                "org.freedesktop.DBus",
                "AddMatch",
                "s",
                [f"type='signal',sender='{self.owner}',interface='{PREFIX}{iface}'"],
                dest="org.freedesktop.DBus",
                path="/org/freedesktop/DBus",
            )

    def _on_signal(self, msg: Message) -> None:
        if msg.message_type != MessageType.SIGNAL or msg.sender != self.owner:
            return
        if msg.interface == PREFIX + "Request" and msg.member == "Response":
            fut = self.waiting.pop(msg.path, None)
            if fut and not fut.done():
                fut.set_result(msg.body)
        elif (
            msg.interface == PREFIX + "Session"
            and msg.member == "Closed"
            and msg.path == self.session
        ):
            self.revoked = True
            self.lost.set()
            for fut in self.waiting.values():
                if not fut.done():
                    fut.set_exception(ConnectionError("Screen sharing ended"))
            self.waiting.clear()

    async def call(
        self,
        iface: str,
        method: str,
        sig: str = "",
        args: list | None = None,
        *,
        dest: str = DEST,
        path: str = BASE,
        prop: bool = False,
    ):
        assert self.bus is not None
        if prop:
            iface, method, sig, args = (
                "org.freedesktop.DBus.Properties",
                "Get",
                "ss",
                [iface, method],
            )
        reply = await self.bus.call(
            Message(
                destination=dest,
                path=path,
                interface=iface,
                member=method,
                signature=sig,
                body=args or [],
            )
        )
        if reply.message_type == MessageType.ERROR:
            raise PermissionError(reply.body[0] if reply.body else reply.error_name)
        return reply

    async def request(
        self, iface: str, method: str, sig: str, *args, options: dict | None = None
    ) -> dict:
        assert self.bus is not None
        handle = _token()
        sender = self.bus.unique_name[1:].replace(".", "_")
        path = f"{BASE}/request/{sender}/{handle}"
        fut = asyncio.get_running_loop().create_future()
        self.waiting[path] = fut
        try:
            reply = await self.call(
                iface,
                method,
                sig + "a{sv}",
                [*args, {**(options or {}), "handle_token": V("s", handle)}],
            )
            if reply.body[0] != path:
                self.waiting[reply.body[0]] = self.waiting.pop(path)
                path = reply.body[0]
            try:
                code, results = await asyncio.wait_for(fut, 120)
            except TimeoutError:
                raise PermissionError("Sharing timed out. Retry and select a monitor.") from None
            if code:
                raise PermissionError("Sharing declined or interrupted.")
            return _unpack(results)
        finally:
            self.waiting.pop(path, None)

    async def _create_session(self, iface: str) -> str:
        res = await self.request(iface, "CreateSession", "", options={"session_handle_token": V("s", _token())})
        handle = res["session_handle"]
        self.sessions.add(handle)
        return handle

    async def _open_fd(self, iface: str, method: str) -> int:
        r = await self.call(iface, method, "oa{sv}", [self.session, {}])
        return r.unix_fds[r.body[0]]

    async def start(self, *, control: bool = True, remember: bool = True, eis: bool = True) -> dict:
        iface = RD if control else SC
        self.session = s = await self._create_session(iface)
        version = (await self.call(iface, "version", prop=True)).body[0].value
        scope = portal_scope()
        kind = "remote" if control else "screen"
        token_file = private() / (f"{kind}.{scope}.token" if scope else f"{kind}.token")
        persist: dict = {}
        if remember and version >= (2 if control else 4):
            persist["persist_mode"] = V("u", 2)
            if token_file.exists():
                saved = token_file.read_text().strip()
                if saved:
                    persist["restore_token"] = V("s", saved)
        if control:
            await self.request(
                RD, "SelectDevices", "o", s, options={"types": V("u", 3), **persist}
            )
        caps = (await self.call(SC, "AvailableCursorModes", prop=True)).body[0].value
        opts: dict = {"types": V("u", 1), "multiple": V("b", False)}
        if caps & 1:
            opts["cursor_mode"] = V("u", 1)
        if not control:
            opts.update(persist)
        await self.request(SC, "SelectSources", "o", s, options=opts)
        res = await self.request(iface, "Start", "os", s, "")
        if persist:
            if res.get("restore_token"):
                atomic(token_file, res["restore_token"].encode())
            else:
                token_file.unlink(missing_ok=True)
        if control and (res.get("devices", 0) & 3) != 3:
            raise PermissionError("Both pointer and keyboard grants are required")
        streams = res.get("streams") or []
        if not streams:
            raise PermissionError("No monitor stream was shared")
        node, raw_props = streams[0]
        self.props = _unpack(raw_props)
        if control and eis:
            self.eis = await self._open_fd(RD, "ConnectToEIS")
        self.video = Video(
            await self._open_fd(SC, "OpenPipeWireRemote"),
            node,
            self.props.get("pipewire-serial"),
        )
        return self.props

    async def frame(self) -> Image.Image:
        if self.revoked or not self.bus or not self.bus.connected or not self.video:
            raise ConnectionError("Screen share ended")
        image = await asyncio.to_thread(self.video.pull)
        if self.revoked:
            raise ConnectionError("Screen share ended")
        return image

    async def close(self) -> None:
        if self.video:
            vid, self.video = self.video, None
            await asyncio.to_thread(vid.close)
        if self.eis is not None:
            fd, self.eis = self.eis, None
            with suppress(OSError):
                os.close(fd)
        for path in list(self.sessions):
            with suppress(Exception):
                await self.call(PREFIX + "Session", "Close", path=path)
        self.sessions.clear()
        if self.bus:
            bus, self.bus = self.bus, None
            bus.disconnect()
            with suppress(Exception):
                await bus.wait_for_disconnect()
        self.session = None
        self.revoked = False
        self.lost.clear()
        self.waiting.clear()


class Video:
    def __init__(self, fd: int, node: int, serial: int | None = None) -> None:
        Gst.init(None)
        self.fd = fd
        target = f"target-object={int(serial)}" if serial else f"path={int(node)}"
        try:
            self.pipe = Gst.parse_launch(
                f"pipewiresrc fd={fd} {target} keepalive-time=250 ! "
                "queue max-size-buffers=1 leaky=downstream ! videoconvert ! video/x-raw,format=RGB ! "
                "appsink name=frames sync=false drop=true max-buffers=1 enable-last-sample=false"
            )
            self.sink = self.pipe.get_by_name("frames")
            if self.pipe.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                raise RuntimeError("Unable to start PipeWire stream")
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _decode(sample) -> Image.Image:
        info = GstVideo.VideoInfo.new_from_caps(sample.get_caps())
        buf = sample.get_buffer()
        meta = GstVideo.buffer_get_video_meta(buf)
        layout = meta or info
        start = layout.offset[0]
        data = buf.extract_dup(start, buf.get_size() - start)
        return Image.frombytes(
            "RGB", (info.width, info.height), data, "raw", "RGB", layout.stride[0], 1
        )

    def pull(self) -> Image.Image:
        # Drain stale queued buffer before pulling the freshest PipeWire frame.
        self.sink.emit("try-pull-sample", 0)
        sample = self.sink.emit("try-pull-sample", 4 * Gst.SECOND)
        if sample is None:
            msg = self.pipe.get_bus().pop_filtered(Gst.MessageType.ERROR)
            raise RuntimeError(str(msg.parse_error()[0]) if msg else "No fresh PipeWire frame")
        return self._decode(sample)

    def close(self) -> None:
        if hasattr(self, "pipe") and self.pipe is not None:
            self.pipe.set_state(Gst.State.NULL)
            self.pipe = None
        with suppress(OSError):
            os.close(self.fd)


def frame_fingerprint(image: Image.Image) -> bytes:
    """Tiny 16x9 grayscale thumbnail (~0.15 ms) to skip sending duplicate static frames."""
    return image.convert("L").resize((16, 9), Image.Resampling.BILINEAR).tobytes()


def frames_differ(prev: bytes | None, curr: bytes, *, mean_delta: float = 2.5, peak_delta: int = 14) -> bool:
    if prev is None or len(prev) != len(curr):
        return True
    diffs = [abs(a - b) for a, b in zip(prev, curr, strict=True)]
    return (sum(diffs) / len(diffs)) >= mean_delta or max(diffs) >= peak_delta


def local_region_changed(
    before: Image.Image | None,
    after: Image.Image | None,
    logical_size: tuple[int, int],
    lx: float,
    ly: float,
    *,
    radius_px: int = 90,
) -> bool:
    """Detect whether a click changed the screen either globally or locally around (lx, ly)."""
    if before is None or after is None:
        return True
    if frames_differ(frame_fingerprint(before), frame_fingerprint(after), mean_delta=1.4, peak_delta=9):
        return True
    if before.size != after.size:
        return True
    iw, ih = before.size
    lw, lh = max(1.0, float(logical_size[0])), max(1.0, float(logical_size[1]))
    sx, sy = iw / lw, ih / lh
    cx, cy = lx * sx, ly * sy
    rx, ry = radius_px * sx, radius_px * sy
    x1 = max(0, int(cx - rx))
    y1 = max(0, int(cy - ry))
    x2 = min(iw, int(cx + rx))
    y2 = min(ih, int(cy + ry))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return True
    patch_a = before.crop((x1, y1, x2, y2)).convert("L").resize((24, 18), Image.Resampling.BILINEAR).tobytes()
    patch_b = after.crop((x1, y1, x2, y2)).convert("L").resize((24, 18), Image.Resampling.BILINEAR).tobytes()
    diffs = [abs(a - b) for a, b in zip(patch_a, patch_b, strict=True)]
    return (sum(diffs) / len(diffs)) >= 0.9 or max(diffs) >= 7


async def detect_mutter_display_config(
    bus: MessageBus | None,
    portal_props: dict | None = None,
) -> dict | None:
    """Query org.gnome.Mutter.DisplayConfig for exact fractional Wayland scale (1.0/1.25/1.5/2.0) and monitor origin."""
    if bus is None or not bus.connected:
        return None
    try:
        reply = await bus.call(
            Message(
                destination="org.gnome.Mutter.DisplayConfig",
                path="/org/gnome/Mutter/DisplayConfig",
                interface="org.gnome.Mutter.DisplayConfig",
                member="GetCurrentState",
                signature="",
                body=[],
            )
        )
        if reply.message_type == MessageType.ERROR or len(reply.body) < 3:
            return None
        _serial, monitors, logical_monitors = reply.body[0], reply.body[1], reply.body[2]
        # Map connector name -> active physical mode (width, height)
        phys_modes: dict[str, tuple[int, int]] = {}
        for mon in monitors:
            spec = mon[0]
            connector = str(spec[0]) if spec else ""
            for mode in mon[1]:
                mode_props = _unpack(mode[6]) if len(mode) > 6 and isinstance(mode[6], dict) else {}
                if mode_props.get("is-current"):
                    phys_modes[connector] = (int(mode[1]), int(mode[2]))
                    break

        target_pos = tuple((portal_props or {}).get("position") or ())
        best: dict | None = None
        for lm in logical_monitors:
            lx, ly, scale, transform, is_primary, lm_mons = lm[:6]
            scale_f = float(scale or 1.0)
            pw = ph = 0
            if lm_mons:
                conn = str(lm_mons[0][0])
                if conn in phys_modes:
                    pw, ph = phys_modes[conn]
                    if int(transform) in (1, 3, 5, 7):  # 90 / 270 deg rotation
                        pw, ph = ph, pw
            lw = round(pw / scale_f) if pw > 0 and scale_f > 0 else 0
            lh = round(ph / scale_f) if ph > 0 and scale_f > 0 else 0
            entry = {
                "x": int(lx),
                "y": int(ly),
                "scale": round(scale_f, 4),
                "primary": bool(is_primary),
                "physical_width": pw,
                "physical_height": ph,
                "logical_width": lw,
                "logical_height": lh,
            }
            if len(target_pos) == 2 and (int(lx), int(ly)) == (int(target_pos[0]), int(target_pos[1])):
                return entry
            if is_primary or best is None:
                best = entry
        return best
    except Exception:
        return None


@dataclass
class LiveFrame:
    jpeg_bytes: bytes
    jpeg_size: tuple[int, int]
    logical_size: tuple[int, int]
    state: dict
    summary: str
    fingerprint: bytes
    when: float
    som_elements: list[dict] | None = None
    scan_skipped: bool = False


class Capture:
    """Manages one ScreenCast + RemoteDesktop session + AT-SPI2 worker."""

    def __init__(self, *, control: bool = True) -> None:
        self.control = control
        self.portal = Portal()
        self.access = Accessibility()
        self.monitor = Monitor(0, 0, 1920, 1080)
        self.latest_image: Image.Image | None = None
        self.latest_state: dict | None = None
        self.latest_state_at: float = 0.0
        self.latest_summary: str = ""
        self.latest_som: dict[int, dict] = {}
        self.latest_som_list: list[dict] = []
        self.latest_fingerprint: bytes | None = None
        self.latest_jpeg: tuple[bytes, tuple[int, int]] | None = None
        self._state_generation: int | None = None
        self._frame_options: tuple | None = None
        self._started = False
        self._start_lock = asyncio.Lock()

    @property
    def is_ready(self) -> bool:
        return (
            self._started
            and not self.portal.revoked
            and self.portal.bus is not None
            and self.portal.bus.connected
        )

    async def start(self) -> Monitor:
        async with self._start_lock:
            if self.is_ready:
                return self.monitor
            await self.close()
            self.portal = Portal()
            await self.access.prepare()
            await self.portal.connect()
            props = await self.portal.start(control=self.control, remember=True, eis=self.control)
            display = await self.access.start()
            mutter_info = await detect_mutter_display_config(self.portal.bus, props)
            self.monitor = Monitor.primary(
                props,
                display,
                mutter_info=mutter_info,
                workarea=self.access.workarea,
            )
            self._started = True
            return self.monitor

    def guard(self) -> None:
        if not self.is_ready:
            raise ConnectionError("Screen capture session is not active")

    async def pull_live_frame(
        self,
        *,
        max_width: int = 1024,
        quality: int = 75,
        include_tree: bool = True,
        include_som: bool = True,
        include_ocr: bool = True,
        force_scan: bool = False,
        image: Image.Image | None = None,
    ) -> LiveFrame:
        self.guard()
        started = time.monotonic()
        if image is None:
            image = await self.portal.frame()
        fp = await asyncio.to_thread(frame_fingerprint, image)

        # Focus can change without moving enough pixels to change the hash.
        generation = self.access.generation
        options = (generation, image.size, max_width, quality, include_tree, include_som, include_ocr)
        frame_unchanged = (
            not force_scan
            and self._frame_options == options
            and self.latest_fingerprint is not None
            and not frames_differ(self.latest_fingerprint, fp)
            and self.latest_state is not None
            and self.latest_jpeg is not None
        )
        if frame_unchanged:
            self.latest_image = image
            return LiveFrame(
                jpeg_bytes=self.latest_jpeg[0],
                jpeg_size=self.latest_jpeg[1],
                logical_size=(self.monitor.width, self.monitor.height),
                state=self.latest_state,
                summary=self.latest_summary,
                fingerprint=fp,
                when=started,
                som_elements=list(self.latest_som_list),
                scan_skipped=True,
            )

        if include_tree:
            raw_tree = await self.access.tree(timeout=0.35)
            if self.access.generation != generation:
                raw_tree = {"ok": False, "nodes": []}
        else:
            raw_tree = {"ok": False, "nodes": []}

        state = self.monitor.ground(raw_tree, image.size)
        if include_som and include_tree:
            som_list = await asyncio.to_thread(
                build_som_elements, state, image, self.monitor, run_ocr=include_ocr
            )
            summary = format_som_summary(state, som_list)
        else:
            som_list = []
            summary = summarize_elements(state)

        jpeg_bytes, jpeg_size = await asyncio.to_thread(
            encode_jpeg,
            image,
            max_width=max_width,
            quality=quality,
            som_elements=som_list if (include_som and som_list) else None,
            logical_size=(self.monitor.width, self.monitor.height),
        )
        self.latest_image = image
        self.latest_state = state
        self.latest_state_at = time.monotonic()
        self.latest_summary = summary
        self.latest_som_list = som_list
        self.latest_som = {int(el["id"]): el for el in som_list}
        self.latest_fingerprint = fp
        self.latest_jpeg = (jpeg_bytes, jpeg_size)
        self._state_generation = generation if raw_tree.get("ok") else None
        self._frame_options = options if not include_tree or raw_tree.get("ok") else None
        return LiveFrame(
            jpeg_bytes=jpeg_bytes,
            jpeg_size=jpeg_size,
            logical_size=(self.monitor.width, self.monitor.height),
            state=state,
            summary=summary,
            fingerprint=fp,
            when=started,
            som_elements=som_list,
            scan_skipped=False,
        )

    async def capture_screenshot(
        self,
        *,
        save_file: bool = True,
        ruler: bool = True,
        zoom_x: float | None = None,
        zoom_y: float | None = None,
    ) -> tuple[bytes, dict]:
        """Pull a fresh full-resolution frame, optionally save PNG to ~/Pictures/Screenshots, and return JPEG."""
        self.guard()
        image = await self.portal.frame()
        self.latest_image = image
        info: dict = {
            "ok": True,
            "width": image.width,
            "height": image.height,
            "logical_size": [self.monitor.width, self.monitor.height],
        }
        if save_file:
            shots_dir = Path.home() / "Pictures" / "Screenshots"
            shots_dir.mkdir(parents=True, exist_ok=True)
            filename = f"Skydive-{time.strftime('%Y%m%d-%H%M%S')}.png"
            out_path = shots_dir / filename
            await asyncio.to_thread(image.save, out_path, format="PNG")
            info["saved_path"] = str(out_path)
        if zoom_x is not None and zoom_y is not None:
            jpeg_bytes, zmeta = await asyncio.to_thread(
                encode_zoom_jpeg, image, center_nx=float(zoom_x), center_ny=float(zoom_y)
            )
            info["zoom"] = zmeta
        else:
            jpeg_bytes, _ = await asyncio.to_thread(
                encode_jpeg, image, max_width=1280 if ruler else 1920, quality=82, ruler=ruler
            )
        return jpeg_bytes, info

    async def refresh_tree(
        self, max_age: float = 0.8, timeout: float = 0.25, *, strict: bool = False
    ) -> dict | None:
        """Read current UI targets. Strict callers require a fresh, uninterrupted scan."""
        if not self.is_ready:
            return None
        generation = self.access.generation
        if (
            not strict
            and max_age > 0
            and self.latest_state is not None
            and self._state_generation == generation
            and (time.monotonic() - self.latest_state_at) <= max_age
        ):
            return self.latest_state
        try:
            read = self.access.focus if strict else self.access.tree
            raw_tree = await read(timeout=timeout)
        except (ConnectionError, TimeoutError):
            return None
        if not self.is_ready or self.access.generation != generation or not raw_tree or not raw_tree.get("ok"):
            return None
        size = self.latest_image.size if self.latest_image is not None else (self.monitor.width, self.monitor.height)
        state = self.monitor.ground(raw_tree, size)
        if strict:
            return None if state["protected"] else state
        self.latest_state = state
        self.latest_state_at = time.monotonic()
        self._state_generation = generation
        self.latest_summary = summarize_elements(state)
        # A standalone tree has no matching numbered image. Rebuild the pair
        # on the next frame instead of attaching stale targets to this tree.
        self._frame_options = None
        self.latest_som = {}
        self.latest_som_list = []
        return state

    async def close(self) -> None:
        self._started = False
        try:
            await self.access.close()
        finally:
            await self.portal.close()
        self.latest_state = None
        self.latest_state_at = 0.0
        self.latest_image = None
        self.latest_summary = ""
        self.latest_som = {}
        self.latest_som_list = []
        self.latest_fingerprint = None
        self.latest_jpeg = None
        self._state_generation = None
        self._frame_options = None
