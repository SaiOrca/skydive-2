"""Offline regressions for AT-SPI focus freshness and frame deduplication."""

import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

from atspi_tree import Accessibility, CONTROL_STATES, FocusLookup, Monitor, scan
from capture_portal import Capture, build_som_elements


def tree(pid=42):
    return {
        "ok": True,
        "pid": pid,
        "app": "Test editor",
        "window": "Untitled",
        "nodes": [
            {
                "role": "entry",
                "rect": [100, 100, 200, 30],
                "enabled": True,
                "editable": True,
                "focused": True,
            },
        ],
    }


class FreshTreeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cap = Capture(control=False)
        self.cap._started = True
        self.cap.monitor = Monitor(0, 0, 640, 360)
        self.cap.portal.bus = SimpleNamespace(connected=True)
        self.cap.portal.frame = AsyncMock(return_value=Image.new("RGB", (800, 450)))
        self.cap.access.tree = AsyncMock(return_value=tree())
        self.cap.access.focus = self.cap.access.tree

    async def test_strict_tree_bypasses_cache_and_uses_physical_image_size(self):
        cap = self.cap
        await cap.pull_live_frame(include_ocr=False)
        cap.access.tree.return_value = tree(43)
        state = await cap.refresh_tree(strict=True)
        self.assertEqual(state["pid"], 43)
        self.assertEqual(state["nodes"][0]["pixel_rect"], [125, 125, 250, 37])
        self.assertEqual(cap.access.tree.await_count, 2)

    async def test_strict_tree_never_falls_back_to_previous_focus(self):
        cap = self.cap
        await cap.refresh_tree()
        for reply in ({"ok": False}, {"ok": True, "protected": True}):
            cap.access.tree.return_value = reply
            self.assertIsNone(await cap.refresh_tree(max_age=0, strict=True))
        for failure in (TimeoutError, ConnectionError):
            cap.access.tree.side_effect = failure
            self.assertIsNone(await cap.refresh_tree(max_age=0, strict=True))
        cap.portal.revoked = True
        self.assertIsNone(await cap.refresh_tree(max_age=0, strict=True))

    async def test_generation_changes_before_and_during_scan(self):
        cap = self.cap
        await cap.refresh_tree()
        cap.access.generation += 1
        cap.access.tree.return_value = tree(81)
        self.assertEqual((await cap.refresh_tree(max_age=20))["pid"], 81)

        async def lost_focus(**_):
            cap.access.generation += 1
            return tree(99)

        cap.access.tree.side_effect = lost_focus
        self.assertIsNone(await cap.refresh_tree(max_age=0, timeout=0.55, strict=True))

    async def test_portal_revoked_during_scan(self):
        cap = self.cap

        async def revoked(**_):
            cap.portal.revoked = True
            return tree()

        cap.access.tree.side_effect = revoked
        self.assertIsNone(await cap.refresh_tree(strict=True))

    async def test_static_pixels_changed_focus_and_requested_ocr(self):
        cap = self.cap
        await cap.pull_live_frame(include_ocr=False)
        self.assertTrue((await cap.pull_live_frame(include_ocr=False)).scan_skipped)
        cap.access.generation += 1
        cap.access.tree.return_value = tree(43)
        second = await cap.pull_live_frame(include_ocr=False)
        self.assertFalse(second.scan_skipped)
        self.assertEqual(second.state["pid"], 43)
        with patch("capture_portal.ocr_extract_elements", return_value=[]) as ocr:
            self.assertFalse((await cap.pull_live_frame(include_ocr=True)).scan_skipped)
            self.assertTrue((await cap.pull_live_frame(include_ocr=True)).scan_skipped)
            ocr.assert_called_once()

    async def test_static_pixels_do_not_perpetuate_failed_scan(self):
        cap = self.cap
        cap.access.tree.side_effect = [{"ok": False}, tree()]
        await cap.pull_live_frame(include_ocr=False)
        frame = await cap.pull_live_frame(include_ocr=False)
        self.assertFalse(frame.scan_skipped)
        self.assertEqual(frame.state["pid"], 42)

    async def test_image_only_frame_is_not_a_valid_cached_tree(self):
        cap = self.cap
        await cap.pull_live_frame(include_tree=False)
        self.assertTrue((await cap.pull_live_frame(include_tree=False)).scan_skipped)
        cap.access.tree.assert_not_awaited()
        self.assertEqual((await cap.refresh_tree())["pid"], 42)

    def test_first_matching_label_wins_when_bounds_differ_by_a_pixel(self):
        nodes = [
            {"name": "First", "rect": [100, 180, 90, 26], "clickable": True},
            {"name": "Duplicate", "rect": [101, 181, 89, 25], "clickable": True},
        ]
        som = build_som_elements({"nodes": nodes}, None, self.cap.monitor)
        self.assertEqual([item["name"] for item in som], ["First"])


class WorkerReplyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.access = Accessibility()
        self.stdout = asyncio.StreamReader()
        self.writes = asyncio.Queue()
        self.stdin = SimpleNamespace(
            write=Mock(side_effect=self.writes.put_nowait), drain=AsyncMock()
        )
        self.access.proc = SimpleNamespace(stdin=self.stdin, stdout=self.stdout)
        self.access.reader = asyncio.create_task(self.access._receive())

    async def asyncTearDown(self):
        self.stdout.feed_eof()
        await self.access.reader

    async def wait_for_write(self):
        self.assertEqual(await asyncio.wait_for(self.writes.get(), 1), b"?")

    async def test_focus_has_its_own_query_and_discards_an_expired_tree(self):
        self.assertFalse((await self.access.tree(timeout=0.01))["ok"])
        await self.wait_for_write()
        fresh = asyncio.create_task(self.access.focus())
        await asyncio.sleep(0)
        self.stdout.feed_data(b'{"ok":true,"pid":1}\n')
        self.assertEqual(await asyncio.wait_for(self.writes.get(), 1), b"f")
        self.stdout.feed_data(b'{"ok":true,"pid":2}\n')
        self.assertEqual((await fresh)["pid"], 2)

    async def test_late_worker_result_never_satisfies_next_request(self):
        self.assertFalse((await self.access.tree(timeout=0.01))["ok"])
        await self.wait_for_write()
        fresh = asyncio.create_task(self.access.tree(timeout=0.5))
        await asyncio.sleep(0)
        self.stdout.feed_data(b'{"ok":true,"pid":1}\n')
        await self.wait_for_write()
        self.stdout.feed_data(b'{"ok":true,"pid":2}\n')
        self.assertEqual((await fresh)["pid"], 2)

    async def test_cancelled_request_does_not_leak_its_result(self):
        first = asyncio.create_task(self.access.tree())
        await self.wait_for_write()
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        fresh = asyncio.create_task(self.access.tree(timeout=0.5))
        await asyncio.sleep(0)
        self.stdout.feed_data(b'{"ok":true,"pid":10}\n')
        await self.wait_for_write()
        self.stdout.feed_data(b'{"ok":true,"pid":11}\n')
        self.assertEqual((await fresh)["pid"], 11)

    async def test_timeout_includes_lock_wait(self):
        async with self.access._lock:
            async with asyncio.timeout(0.5):
                self.assertFalse((await self.access.tree(timeout=0.01))["ok"])
        self.stdin.write.assert_not_called()


class Accessible:
    def __init__(self, role, *states, children=(), name="", path="/42"):
        self.role = role
        self.states = {"showing", *states}
        self.children = list(children)
        self.name = name
        self.path = path
        self.parent = None
        self.clearCache = Mock()
        self.text = SimpleNamespace(
            characterCount=17,
            caretOffset=5,
            getNSelections=Mock(return_value=1),
            getSelection=Mock(return_value=(3, 5)),
            getText=Mock(side_effect=AssertionError("must not read text")),
        )
        self.queryText = Mock(return_value=self.text)
        for child in children:
            child.parent = self

    def getApplication(self):
        return self if self.role == "application" else self.parent.getApplication()

    def getState(self):
        return SimpleNamespace(contains=self.states.__contains__)

    def getRole(self):
        return self.role

    def getRoleName(self):
        return self.role

    def get_process_id(self):
        return 42

    @property
    def childCount(self):
        return len(self.children)

    def getChildAtIndex(self, i):
        return self.children[i]


class FocusLookupTests(unittest.TestCase):
    def setUp(self):
        self.field = Accessible(
            "entry",
            "enabled",
            "editable",
            "focused",
            name="Not returned",
            path="/entry/3",
        )
        self.window = Accessible(
            "frame", "active", children=[self.field], name="Test application"
        )
        self.app = Accessible("application", children=[self.window], name="Browser")
        desktop = Accessible("desktop", children=[self.app])
        flags = (
            "showing",
            "focused",
            "active",
            "sensitive",
            "enabled",
            "editable",
            "read_only",
            *CONTROL_STATES,
        )
        self.a = SimpleNamespace(
            Registry=SimpleNamespace(getDesktop=Mock(return_value=desktop)),
            ROLE_PASSWORD_TEXT="password text",
            **{"STATE_" + key.upper(): key for key in flags},
        )
        self.lookup = FocusLookup()

    def test_event_source_avoids_desktop_scan_and_rechecks_counts(self):
        self.lookup.change(
            SimpleNamespace(
                type="object:state-changed:focused", detail1=1, source=self.field
            )
        )
        state = self.lookup.read(self.a)
        self.assertEqual(state["pid"], 42)
        node = state["nodes"][0]
        self.assertEqual(node["focus_id"], "/entry/3")
        self.assertEqual(node["character_count"], 17)
        self.assertEqual(node["caret_offset"], 5)
        self.assertEqual(node["selected_length"], 2)
        self.assertNotIn("Not returned", str(state))
        self.field.text.characterCount += 6
        self.field.text.getNSelections.return_value = 0
        updated = self.lookup.read(self.a)["nodes"][0]
        self.assertEqual(updated["focus_id"], node["focus_id"])
        self.assertEqual(updated["selected_length"], 0)
        self.assertEqual(updated["character_count"], 23)
        self.field.text.getText.assert_not_called()
        self.a.Registry.getDesktop.assert_not_called()
        self.field.clearCache.assert_called()

    def test_no_metrics_when_text_interface_is_unavailable(self):
        self.field.queryText.side_effect = NotImplementedError
        node = self.lookup.read(self.a)["nodes"][0]
        self.assertTrue(node["focused"] and node["editable"])
        self.assertNotIn("character_count", node)

    def test_focus_loss_and_deactivation_drop_cached_node(self):
        self.assertTrue(self.lookup.read(self.a)["ok"])
        self.field.states.remove("focused")
        self.assertFalse(self.lookup.read(self.a)["ok"])
        self.field.states.add("focused")
        self.assertTrue(self.lookup.read(self.a)["ok"])
        self.window.states.remove("active")
        self.assertFalse(self.lookup.read(self.a)["ok"])

    def test_nonfocused_password_does_not_block_other_fields(self):
        password = Accessible("password text", "enabled", "editable")
        password.parent = self.window
        self.window.children.insert(0, password)
        self.assertTrue(self.lookup.read(self.a)["ok"])
        full = scan(self.a, [0, 0, 640, 360, 1, 1], [0, 0, 640, 360])
        self.assertEqual([node["role"] for node in full["nodes"]], ["entry"])
        password.queryText.assert_not_called()

    def test_password_or_sensitive_label_never_queried(self):
        for role, name in (("password text", ""), ("entry", "Passcode")):
            self.field.role = role
            self.field.name = name
            self.assertTrue(self.lookup.read(self.a)["protected"])
            full = scan(self.a, [0, 0, 640, 360, 1, 1], [0, 0, 640, 360])
            self.assertTrue(full["protected"])
            self.assertEqual(full["nodes"], [])
        self.field.queryText.assert_not_called()

    def test_focus_after_120_siblings_without_extents(self):
        self.window.children[:0] = [Accessible("button") for _ in range(155)]
        self.assertTrue(self.lookup.read(self.a)["ok"])
        full = scan(self.a, [0, 0, 640, 360, 1, 1], [0, 0, 640, 360])
        node = full["nodes"][0]
        self.assertEqual(node["focus_id"], "/entry/3")
        self.assertTrue(node["keyboard_only"])
        self.assertFalse(node["clickable"])
        self.assertEqual(node["character_count"], 17)
        for rect in (None, [], [0, 0, -1, -1], [-1000, 0, 100, 20], [640, 0, 120, 30]):
            node.update(rect=rect, keyboard_only=False)
            target = Monitor(0, 0, 640, 360).ground(full, (640, 360))["nodes"][0]
            self.assertEqual(target["focus_id"], "/entry/3")
            self.assertEqual(target["rect"], [])
            self.assertTrue(target["keyboard_only"])

    def test_application_can_answer_focus_without_enumerating_children(self):
        self.window.getChildAtIndex = Mock(
            side_effect=AssertionError("unexpected walk")
        )
        self.a.StateSet = SimpleNamespace(new=Mock(return_value=object()))
        collection = SimpleNamespace(
            MATCH_ALL=1,
            SORT_ORDER_CANONICAL=1,
            createMatchRule=Mock(return_value=object()),
            getMatches=Mock(return_value=[self.field]),
        )
        self.window.queryCollection = Mock(return_value=collection)
        node = self.lookup.read(self.a)["nodes"][0]
        self.assertEqual(node["focus_id"], self.field.path)
        self.window.getChildAtIndex.assert_not_called()
        collection.getMatches.return_value = [
            self.field,
            Accessible("entry", "focused"),
        ]
        self.assertFalse(FocusLookup().read(self.a)["ok"])

    def test_read_only_or_disabled_fields_never_queried(self):
        for flag in ("enabled", "editable"):
            self.field.states.remove(flag)
            self.assertFalse(self.lookup.read(self.a)["nodes"][0][flag])
            self.field.states.add(flag)
        self.field.states.add("read_only")
        self.assertFalse(self.lookup.read(self.a)["nodes"][0]["editable"])
        self.field.queryText.assert_not_called()
