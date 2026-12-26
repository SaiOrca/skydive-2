"""No window or real compositor is used by these tests."""

import asyncio
import io
import os
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

from image_preview import ImagePreview, _decode


def frame(fmt="PNG"):
    buf = io.BytesIO()
    Image.new("RGB", (320, 160), "teal").save(buf, fmt)
    return buf.getvalue()


def child(reply=b"MAPPED\n"):
    return Mock(
        stdin=Mock(drain=AsyncMock()),
        stdout=Mock(readline=AsyncMock(return_value=reply)),
        returncode=None,
        wait=AsyncMock(return_value=0),
    )


class PreviewTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.preview = ImagePreview()
        self.addAsyncCleanup(self.preview.close)
        self.spawn = self.enterContext(
            patch("image_preview.asyncio.create_subprocess_exec")
        )

    def test_decode_both_formats_keeps_aspect(self):
        for fmt in ("PNG", "JPEG"):
            image = _decode(frame(fmt), (150, 100))
            self.assertEqual(image.size, (150, 75))
            self.assertEqual(image.mode, "RGBA")

    async def test_only_bytes_on_stdin_and_replace_cleanly(self):
        first, second = child(), child()
        self.spawn.side_effect = [first, second]
        data = frame("JPEG")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-secret"}):
            self.assertTrue(await self.preview.show(data))
        first.stdin.write.assert_called_once_with(data)
        self.assertNotIn("fake-secret", str(self.spawn.call_args))
        self.assertNotIn(data, self.spawn.call_args.args)
        self.assertEqual(float(self.spawn.call_args.args[-1]), 12)
        self.assertTrue(await self.preview.show(frame(), duration=90))
        first.stdin.close.assert_called_once()
        first.wait.assert_awaited_once()
        self.assertEqual(float(self.spawn.call_args.args[-1]), 30)
        await self.preview.close()
        await self.preview.close()
        second.stdin.close.assert_called_once()
        second.wait.assert_awaited_once()

    async def test_invalid_input_and_failure_before_map(self):
        self.assertFalse(await self.preview.show(b"not an image"))
        self.spawn.assert_not_awaited()
        proc = self.spawn.return_value = child(b"")
        self.assertFalse(await self.preview.show(frame()))
        proc.stdin.close.assert_called_once()
        proc.wait.assert_awaited_once()

    async def test_cancellation_closes_stdin_and_reaps_child(self):
        proc = self.spawn.return_value = child()
        entered = asyncio.Event()

        async def waiting():
            entered.set()
            await asyncio.Event().wait()

        proc.stdout.readline.side_effect = waiting
        task = asyncio.create_task(self.preview.show(frame()))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        proc.stdin.close.assert_called_once()
        proc.wait.assert_awaited_once()

    async def test_stuck_child_is_killed(self):
        proc = self.spawn.return_value = child()
        self.assertTrue(await self.preview.show(frame()))
        proc.wait.side_effect = [TimeoutError(), -9]
        await self.preview.close()
        proc.kill.assert_called_once()
        self.assertEqual(proc.wait.await_count, 2)
