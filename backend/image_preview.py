"""Ephemeral Wayland preview. Isolate GTK4 from the backend's GTK3 bindings."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import io
import math
import os
import sys

_MAX_BYTES = 32 << 20
_SCRIPT = os.path.abspath(__file__)


class ImagePreview:
    """One in-memory image per backend. Closing the pipe dismisses the preview."""

    def __init__(self):
        self._process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()

    async def show(self, jpeg_bytes: bytes, duration: float = 12.0) -> bool:
        if (
            not jpeg_bytes.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n"))
            or len(jpeg_bytes) > _MAX_BYTES
            or not math.isfinite(duration)
        ):
            return False
        env = {
            k: os.environ[k]
            for k in ("HOME", "LANG", "XDG_RUNTIME_DIR", "WAYLAND_DISPLAY")
            if k in os.environ
        }
        env.update(GDK_BACKEND="wayland", GSK_RENDERER="cairo", GTK_A11Y="none")
        proc = None
        shown = False
        try:
            async with self._lock:
                await self._dismiss()
                proc = self._process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-I",
                    "-B",
                    _SCRIPT,
                    str(len(jpeg_bytes)),
                    str(min(30.0, max(0.25, duration))),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    env=env,
                )
            async with asyncio.timeout(3):
                proc.stdin.write(jpeg_bytes)
                await proc.stdin.drain()
                mapped = await proc.stdout.readline()
                shown = (
                    mapped == b"MAPPED\n"
                    and proc is self._process
                    and proc.returncode is None
                )
                return shown
        except (OSError, TimeoutError):
            return False
        finally:
            if proc and not shown:
                async with self._lock:
                    if proc is self._process:
                        await self._dismiss()

    async def _dismiss(self) -> None:
        proc, self._process = self._process, None
        if proc is None:
            return
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), 0.4)
        except (TimeoutError, asyncio.CancelledError) as exc:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            if isinstance(exc, asyncio.CancelledError):
                raise

    async def close(self) -> None:
        async with self._lock:
            await self._dismiss()


def _decode(data: bytes, bounds: tuple[int, int]):
    from PIL import Image

    with Image.open(io.BytesIO(data), formats=("PNG", "JPEG")) as image:
        if image.width * image.height > 40_000_000:
            raise ValueError("Image too large")
        image.thumbnail(bounds, Image.Resampling.LANCZOS)
        return image.convert("RGBA")


def _display(data: bytes, seconds: float) -> None:
    import gi

    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_foreign("cairo")
    import cairo
    from gi.repository import Gdk, GLib, Gtk

    display = Gdk.Display.get_default()
    if display is None or not display.get_monitors().get_n_items():
        return
    area = display.get_monitors().get_item(0).get_geometry()
    image = _decode(data, (int(area.width * 0.7), int(area.height * 0.7)))
    texture = Gdk.MemoryTexture.new(
        image.width,
        image.height,
        Gdk.MemoryFormat.R8G8B8A8,
        GLib.Bytes.new(image.tobytes()),
        image.width * 4,
    )
    picture = Gtk.Picture.new_for_paintable(texture)
    picture.set_content_fit(Gtk.ContentFit.CONTAIN)
    picture.set_can_target(False)
    window = Gtk.Window(title="Sky", decorated=False, resizable=False, focusable=False)
    window.set_can_target(False)
    window.set_default_size(image.width + 24, image.height + 24)
    window.set_child(picture)
    css = Gtk.CssProvider()
    css.load_from_string("""
        window { background: rgba(16,19,27,0.92); border: 1px solid rgba(225,239,255,0.32);
                 border-radius: 18px; padding: 11px; }
    """)
    Gtk.StyleContext.add_provider_for_display(
        display, css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
    )
    loop = GLib.MainLoop()

    def stop(*_):
        loop.quit()
        return GLib.SOURCE_REMOVE

    window.connect("close-request", stop)
    # stdin remains open after the length-delimited image, including while mapped.
    GLib.io_add_watch(
        0, GLib.PRIORITY_HIGH, GLib.IO_HUP | GLib.IO_ERR | GLib.IO_IN, stop
    )
    window.realize()
    surface = window.get_surface()
    surface.set_input_region(cairo.Region())

    def ready():
        if not window.get_mapped() or not surface.get_mapped():
            return GLib.SOURCE_CONTINUE
        surface.set_input_region(cairo.Region())
        print("MAPPED", flush=True)
        GLib.timeout_add(int(seconds * 1000), stop)
        return GLib.SOURCE_REMOVE

    window.set_visible(True)
    GLib.timeout_add(16, ready)
    try:
        loop.run()
    finally:
        window.destroy()


if __name__ == "__main__":
    length = int(sys.argv[1])
    if 0 < length <= _MAX_BYTES:
        raw = sys.stdin.buffer.read(length)
        if len(raw) == length:
            _display(raw, float(sys.argv[2]))
