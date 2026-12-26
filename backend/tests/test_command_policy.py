"""User-intent and focused-target regressions. No desktop input is sent."""

import unittest

from command_policy import Command, is_stop, safe_focus


class TypingPolicyTests(unittest.TestCase):
    def test_literal_payloads_preserve_case_spaces_and_words(self):
        for prompt, expected in (
            ("type hello world", "hello world"),
            ("Sky, please type “hello  World!”", "hello  World!"),
            ("type a", "a"),
            ("type: stop", "stop"),
            ('type "faster"', "faster"),
            ('type "press enter"', "press enter"),
            ('type "X and press Enter"', "X and press Enter"),
            ('type "  a b  "', "  a b  "),
            ("Hey Sky, could you please type out hello?", "hello"),
        ):
            with self.subTest(prompt=prompt):
                cmd = Command.parse(prompt)
                self.assertTrue(cmd.direct)
                self.assertEqual(cmd.literal, expected)
                self.assertTrue(cmd.allow_write(expected, False))
                self.assertFalse(cmd.allow_write(expected, True))
                self.assertFalse(cmd.allow_write(expected + "!", False))

    def test_feedback_and_quoted_examples_are_not_typing_commands(self):
        for prompt in (
            "Type faster please",
            "Sky, type a bit faster!",
            "Could you type more quickly?",
            "Type as fast as you can",
            "Type at 90 chars per second",
            "type slowly",
            "type of keyboard",
            "type in a more natural way",
            'read "click here, then type hello"',
            "Show me how to click and type hello",
            "Should I click and type this?",
            "If I say go, type this",
            'Don’t click and type "x"',
            'type "x" but cancel it',
            "type now and press Enter",
            "type hello but wait",
            "type 'broken",
            'type ""',
        ):
            with self.subTest(prompt=prompt):
                cmd = Command.parse(prompt)
                self.assertFalse(cmd.may_type)
                self.assertFalse(cmd.enter)

    def test_only_explicit_positive_enter_suffix_submits(self):
        for prompt in (
            "type hello and press enter",
            'type "hello", then hit return!',
            "type hello, press Enter",
        ):
            with self.subTest(prompt=prompt):
                cmd = Command.parse(prompt)
                self.assertTrue(cmd.enter)
                self.assertTrue(cmd.allow_write("hello", True))
        for prompt in (
            "type hello but don't press Enter",
            'type "hello" and do not hit return',
            "type hello without pressing Enter",
            "type hello, don't press Enter",
            "type hello and never press enter",
            "type hello and press enter but don't press enter",
        ):
            with self.subTest(prompt=prompt):
                cmd = Command.parse(prompt)
                self.assertFalse(cmd.enter)
                self.assertFalse(cmd.allow_hotkey("Return"))
                self.assertFalse(cmd.allow_write("hello", True))
                self.assertTrue(cmd.allow_write("hello", False))
                self.assertEqual(cmd.literal, "hello")

    def test_compound_commands_are_never_run_as_a_literal_block(self):
        for prompt in (
            'Click the search field and type "XyZ" and press Enter',
            'Click "Search" and type "XyZ"',
            'type "XyZ" in "Search"',
            'type "XyZ" then click "Submit"',
            "type XyZ, click another button",
            "type XyZ into the search box",
            "type XyZ then click submit",
        ):
            with self.subTest(prompt=prompt):
                cmd = Command.parse(prompt)
                self.assertTrue(cmd.may_type)
                self.assertFalse(cmd.direct)
                self.assertTrue(cmd.allow_write("XyZ", cmd.enter))
                self.assertFalse(cmd.allow_write("wrong", False))
        for prompt in (
            "solve this and type the answer",
            "type this",
            "type a brief explanation",
        ):
            cmd = Command.parse(prompt)
            self.assertTrue(cmd.may_type)
            self.assertFalse(cmd.direct)
            self.assertIsNone(cmd.literal)
            self.assertFalse(cmd.allow_write("text\nmore", False))
            self.assertFalse(cmd.allow_write("test\tfield", False))

    def test_mixed_shortcuts_cannot_type_or_submit(self):
        for keys in (
            "Ctrl+Shift+V",
            ["Ctrl_R", "V"],
            ["Shift_R", "Insert"],
            "Shift+KP0",
            "Alt_R+E",
            "AltGr+A",
            "Ctrl+Shift+U",
            "Enter",
            "Space",
            "KPDecimal",
            "Ctrl+Alt+F1",
            "Shift+K",
            "Ctrl+L+P",
        ):
            with self.subTest(keys=keys):
                self.assertFalse(Command().allow_hotkey(keys))
        for keys in ("Ctrl+L", "Alt+Tab", "Escape", "Super", "Ctrl+Shift+T"):
            self.assertTrue(Command().allow_hotkey(keys))
        letter = Command.parse("Press A")
        self.assertTrue(letter.allow_hotkey("A"))
        self.assertFalse(letter.allow_hotkey("A+Tab"))
        self.assertFalse(letter.allow_hotkey("Shift+A"))
        self.assertTrue(Command.parse("hit enter").allow_hotkey("Enter"))
        self.assertTrue(Command.parse("play this game").allow_hotkey("W+D", game=True))
        self.assertFalse(Command().allow_hotkey("Ctrl+V", game=True))

    def test_only_valid_single_editable_targets_are_safe(self):
        node = dict(
            enabled=True, editable=True, focused=True, role="text", keyboard_only=True
        )
        state = dict(pid=44, nodes=[node])
        self.assertTrue(safe_focus(state))
        for bad in (
            dict(pid=-1),
            dict(nodes=None),
            dict(nodes=[node, node]),
            dict(ok=False),
            dict(nodes=[dict(node, role="")]),
            dict(nodes=[dict(node, name="Password")]),
        ):
            self.assertFalse(safe_focus({**state, **bad}))

    def test_stop_remains_separate_from_written_words(self):
        self.assertTrue(is_stop("Hey Sky, stop typing!"))
        self.assertTrue(is_stop("Sky stop typing now."))
        self.assertFalse(is_stop('type "stop"'))

    def test_natural_voice_requests_keep_literal_payloads(self):
        for prompt, literal in (
            ("Sky! Type, hello", "hello"),
            ("Sky: type: Hello, World!", "Hello, World!"),
            ("Hey, Sky. Can you just type, hello?", "hello"),
            ("Hey Sky, could you please just type: Alpha  two?", "Alpha  two"),
            ('Sky please type "MiXeD"', "MiXeD"),
            ("I want you to type Hello there", "Hello there"),
            ("I’d like you to just type out: hello", "hello"),
            ("Sky, I need you to type, “hello”", "hello"),
            ("Sky, please enter the text: sample", "sample"),
            ("Hey, Sky! Will you please type, hello and then press enter?", "hello"),
        ):
            with self.subTest(prompt=prompt):
                command = Command.parse(prompt)
                self.assertTrue(command.direct)
                self.assertEqual(command.literal, literal)
                self.assertEqual(command.enter, "press enter" in prompt)
                self.assertTrue(command.allow_write(literal, command.enter))
                self.assertFalse(command.allow_write("invented", False))
        self.assertTrue(is_stop("Hey, Sky! Please stop typing now!"))
        self.assertFalse(is_stop("Hey, Sky! Please type: stop"))

    def test_spoken_composite_requests_retain_keyboard_scope(self):
        for prompt in (
            "Sky, can you open the editor and then type, Hi?",
            "Open the editor, and then please type: Hi",
            "Hey, Sky! Press Control L, then just type Hi",
            "Press Ctrl L then type Hi",
            'Click "Input" and write "Hi" into the focused text field',
            "Sky, write Hi in the text field",
            "Please write Hi into this input box",
            "I want you to write Hi in the search bar",
        ):
            with self.subTest(prompt=prompt):
                command = Command.parse(prompt)
                self.assertTrue(command.may_type)
                self.assertFalse(command.direct)
                self.assertTrue(command.allow_write("Hi", False))
                self.assertFalse(command.allow_write("HI", False))
                self.assertFalse(command.enter)
        for prompt in (
            "Can you just type it here?",
            "Sky, I want you to type the answer",
            "Solve this, and then type the answer",
            "Write the answer in the text box",
            "Click the field and then type the result",
        ):
            with self.subTest(prompt=prompt):
                command = Command.parse(prompt)
                self.assertTrue(command.may_type)
                self.assertIsNone(command.literal)
                self.assertFalse(command.direct)

    def test_speech_about_typing_does_not_authorize_typing(self):
        for prompt in (
            "Can you just type faster?",
            "Sky, I want you to type a bit quicker",
            "I want you to type only when I ask",
            "Sky, type using real keys",
            "I want you to type, not paste",
            "My example was open a window and then type hello",
            "You used to open the editor and type hello",
            "It keeps trying to click and type hello",
            "I said, type hello",
            "I want you to be able to open a window and type a command",
            "For example, press Control L and type hello",
            "Can you tell me to press Ctrl L and type examples?",
            "Describe what it means to click and type something",
            "Sky: don't type: Hi",
            "Sky, write a poem",
            "Can you write about a text field?",
            'Write "hello in the text field"',
            "Write a message in English",
            "Open the editor and start writing the answer",
            "Please click the text field",
            "Hey, Sky! Open the editor",
        ):
            with self.subTest(prompt=prompt):
                command = Command.parse(prompt)
                self.assertFalse(command.may_type)
                self.assertFalse(command.enter)
