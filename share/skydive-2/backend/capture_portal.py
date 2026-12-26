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


def encode_jpeg(
    image: Image.Image,
    *,
    max_width: int = 1280,
    quality: int = 80,
    ruler: bool = True,
) -> tuple[bytes, tuple[int, int]]:
    """Sharp downscale to <= max_width px with bold, legible 4-edge 100..900 calibration grid."""
    frame = image
    if frame.width > max_width:
        target_h = max(1, round(frame.height * max_width / frame.width))
        frame = frame.resize((max_width, target_h), Image.Resampling.BICUBIC)
    else:
        frame = frame.copy()

    if ruler and frame.width >= 320 and frame.height >= 200:
        w, h = frame.size
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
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
            draw.line([(gx, 0), (gx, h)], fill=(56, 189, 248, 56), width=1)
            draw.line([(0, gy), (w, gy)], fill=(56, 189, 248, 56), width=1)
            tag = str(val)
            # Top & bottom badges
            draw.rectangle([gx - 18, 0, gx + 18, 18], fill=(15, 23, 42, 210))
            draw.text((gx - 15, 0), tag, fill=(248, 250, 252, 255), font=_RULER_FONT)
            draw.rectangle([gx - 18, h - 19, gx + 18, h], fill=(15, 23, 42, 210))
            draw.text((gx - 15, h - 18), tag, fill=(248, 250, 252, 255), font=_RULER_FONT)
            # Left & right badges
            draw.rectangle([0, gy - 9, 34, gy + 10], fill=(15, 23, 42, 210))
            draw.text((2, gy - 9), tag, fill=(248, 250, 252, 255), font=_RULER_FONT)
            draw.rectangle([w - 35, gy - 9, w, gy + 10], fill=(15, 23, 42, 210))
            draw.text((w - 33, gy - 9), tag, fill=(248, 250, 252, 255), font=_RULER_FONT)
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


def ocr_refine_label(
    image: Image.Image | None,
    logical_size: tuple[int, int],
    lx: float,
    ly: float,
    label: str,
    *,
    radius_px: int = 150,
) -> tuple[float, float, str] | None:
    """Optional ~35ms local crop OCR snap (when tesseract is installed) for webpage buttons/links."""
    if image is None or not label or not label.strip():
        return None
    tess = shutil.which("tesseract")
    if not tess:
        return None
    words = [w for w in re.findall(r"[a-z0-9]+", label.casefold()) if len(w) >= 2]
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

    hits: list[tuple[int, float, float, float, str]] = []
    for line in out.splitlines()[1:]:
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        text = cols[11].strip()
        if not text:
            continue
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
            try:
                bx, by, bw, bh = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9])
            except ValueError:
                continue
            if bw <= 0 or bh <= 0:
                continue
            gx = (x1 + bx + bw / 2.0) / sx
            gy = (y1 + by + bh / 2.0) / sy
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


@dataclass
class LiveFrame:
    jpeg_bytes: bytes
    jpeg_size: tuple[int, int]
    logical_size: tuple[int, int]
    state: dict
    summary: str
    fingerprint: bytes
    when: float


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
            self.monitor = Monitor.primary(props, display)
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
    ) -> LiveFrame:
        self.guard()
        started = time.monotonic()
        if include_tree:
            frame_task = asyncio.create_task(self.portal.frame())
            tree_task = asyncio.create_task(self.access.tree(timeout=1.2))
            image, raw_tree = await asyncio.gather(frame_task, tree_task)
        else:
            image = await self.portal.frame()
            raw_tree = {"ok": False, "nodes": []}

        jpeg_bytes, jpeg_size = await asyncio.to_thread(
            encode_jpeg, image, max_width=max_width, quality=quality
        )
        fp = await asyncio.to_thread(frame_fingerprint, image)
        state = self.monitor.ground(raw_tree, image.size)
        summary = summarize_elements(state)
        self.latest_image = image
        self.latest_state = state
        self.latest_state_at = time.monotonic()
        self.latest_summary = summary
        return LiveFrame(
            jpeg_bytes=jpeg_bytes,
            jpeg_size=jpeg_size,
            logical_size=(self.monitor.width, self.monitor.height),
            state=state,
            summary=summary,
            fingerprint=fp,
            when=started,
        )

    async def capture_screenshot(
        self,
        *,
        save_file: bool = True,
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
                encode_jpeg, image, max_width=1280, quality=82, ruler=True
            )
        return jpeg_bytes, info

    async def refresh_tree(self, max_age: float = 0.8, timeout: float = 0.25) -> dict | None:
        """Fast AT-SPI2 refresh before clicking so newly opened UI snaps without adding latency."""
        if not self.is_ready:
            return self.latest_state
        if self.latest_state is not None and (time.monotonic() - self.latest_state_at) <= max_age:
            return self.latest_state
        raw_tree = await self.access.tree(timeout=timeout)
        if raw_tree.get("ok"):
            state = self.monitor.ground(raw_tree, (self.monitor.width, self.monitor.height))
            self.latest_state = state
            self.latest_state_at = time.monotonic()
            self.latest_summary = summarize_elements(state)
        return self.latest_state

    async def close(self) -> None:
        self._started = False
        try:
            await self.access.close()
        finally:
            await self.portal.close()
        self.latest_state = None
        self.latest_summary = ""
