"""Permissions are scoped to a single user request, never to model output."""

import re
from dataclasses import dataclass

from memory_store import SECRET_PATTERN
from wayland_input import MODIFIERS, SYMBOLS, parse_key_chord

# Voice transcription can punctuate both the wake word and the verb. Only
# parse these fillers at the start, preserving punctuation within the payload.
_PREFIX = re.compile(
    r"^(?:(?:hey[\s,.!?:]+)?(?:sky|skydive)[\s,.!?:]+)?"
    r"(?:please[,\s]+)?"
    r"(?:(?P<question>can|could|would|will)\s+you[,\s]+"
    r"|(?:i (?:want|need|would like)|i['’]d like) you to[,\s]+)?"
    r"(?:(?:please|just)[,\s]+){0,2}",
    re.I,
)
_CLAUSE = r"(?:,\s*(?:and\s+)?(?:then\s+)?|\s+(?:and\s+(?:then\s+)?|then\s+))"
_ACTION = r"(?:^|" + _CLAUSE + r"(?:(?:please|just)[,\s]+){0,2})"
_PAYLOAD = r"(?:\s*[:,]\s*|\s+)(.+)$"
_TYPE = re.compile(
    _ACTION + r"(?:type(?: out)?|enter (?:the )?text)" + _PAYLOAD, re.I | re.S
)
_WRITE = re.compile(_ACTION + r"write" + _PAYLOAD, re.I | re.S)
# “Write a poem” is a request for an answer. Only a named keyboard
# destination gives “write” permission to enter text on the desktop.
_FIELD = re.compile(
    r"\s+in(?:to)?\s+(?:(?:the|this|that|a|my)\s+)?(?:(?:focused|active|selected|current)\s+)?"
    r"(?:text\s*(?:field|box|area)|input(?:\s*(?:field|box))?|(?:address|search)\s*(?:field|box|bar))[.!?]*$",
    re.I,
)
# A quoted target before "and type" is valid, but a phrase *inside*
# an example or a quotation never grants permission.
_LABEL = re.compile(r""""[^"]*"|“[^”]*”|‘[^’]*’|(?<!\w)'[^']*'""")
_NOT_COMMAND = re.compile(
    r"^(?:i|we|you|it|he|she|they|that|this|my|the model|say|tell|discuss|mention|make it|"
    r"example|be able to|learn to|understand|talk about|is it|are you)\b|"
    r"\b(?:do not|don['’]?t|never|without|avoid|no|stop|cancel|not|if|unless|how|why|what|"
    r"when|explain|describe|should|for example|instead of|rather than)\b|[\"“”‘]|(?<!\w)'",
    re.I,
)
_ENTER = r"(?:press|hit|tap) (?:enter|return)[.!?]*"
# Submission is a separate instruction. "don't press Enter" must never be
# interpreted as a positive suffix or included in the typed payload.
_SUBMIT = re.compile(_CLAUSE + _ENTER + "$", re.I)
_NO_SUBMIT = re.compile(
    r",?\s+(?:(?:but|and|then) )?(?:(?:do not|don['’]?t|never) (?:press|hit|tap) "
    r"|without (?:pressing |hitting |tapping )?)(?:enter|return)[.!?]*$",
    re.I,
)
_FEEDBACK = re.compile(
    r"(?:^of\s|^like\s|^in a (?:more |less )?\w+ way\b|^(?:now|again|manually|fast|slow)\b"
    r"|^(?:not|when|only (?:when|if)|using (?:real |the )?(?:keys|keyboard))\b"
    r"|\b(?:faster|slower|quicker|quickly|slowly|as fast as|\d+ (?:cps|wpm|chars? per|characters per))\b)",
    re.I,
)
_CANCEL = re.compile(
    r"(?:,|\b(?:but|and|then))\s*(?:wait|stop|cancel|don't|don’t|do not|never mind)\b",
    re.I,
)
# A destination or another action requires desktop grounding. Keep the
# literal portion pinned so a model can't rewrite it while choosing a target.
_FOLLOW = re.compile(
    r"(?:,?\s+(?:in|into|onto|inside|on|then)|(?:,\s*|\s+and )"
    r"(?:then|press|hit|click|open|send|submit|type))\b",
    re.I,
)
_REFERENCE = re.compile(
    r"^(?:it|this|that|these|those|what|in|into|on|here|there|exactly|anything|something)\b"
    r"|^(?:the|a|an|my|your|some)\s",
    re.I,
)
_QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’", chr(96): chr(96)}


def is_stop(prompt: str) -> bool:
    return bool(
        re.fullmatch(
            r"(?:stop|cancel|abort|pause|halt|hold on)(?: (?:typing|it))?(?: (?:now|please))?[.!?]*",
            _PREFIX.sub("", prompt.strip()),
            re.I,
        )
    )


def safe_focus(state: dict | None) -> bool:
    if not state or state.get("ok") is False or state.get("protected"):
        return False
    pid = state.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        return False
    focused = [n for n in state.get("nodes") or () if n.get("focused")]
    if len(focused) != 1:
        return False
    node = focused[0]
    role = str(node.get("role") or "").strip()
    return bool(
        node.get("enabled")
        and node.get("editable")
        and not node.get("protected")
        and role
        and not re.search(r"terminal|password", role, re.I)
        and not SECRET_PATTERN.search(str(node.get("name") or ""))
    )


@dataclass(frozen=True)
class Command:
    text: str = ""
    may_type: bool = False
    literal: str | None = None
    enter: bool = False
    direct: bool = False

    @classmethod
    def parse(cls, prompt: str) -> "Command":
        prompt = prompt.strip()
        prefix = _PREFIX.match(prompt)
        text = prompt[prefix.end() :]
        match = _TYPE.search(text) or _WRITE.search(text)
        if not match:
            return cls(text, enter=bool(re.fullmatch(_ENTER, text, re.I)))
        if _NOT_COMMAND.search(_LABEL.sub("", text[: match.start()])):
            return cls(text)

        body = match[1].strip()
        if prefix["question"]:
            body = body.removesuffix("?").rstrip()
        body, deny_enter = _NO_SUBMIT.subn("", body)
        body, enter = _SUBMIT.subn("", body)
        body = body.rstrip()
        if not body or re.fullmatch(_ENTER, body, re.I):
            return cls(text)

        if match.re is _WRITE and not _FIELD.search(body):
            return cls(text)
        direct = match.start() == 0 and match.re is _TYPE
        if body[0] in _QUOTES:
            # Ignore apostrophes within words and keep following quoted labels
            # outside the text to type.
            end = re.search(re.escape(_QUOTES[body[0]]) + r"(?!\w)", body[1:])
            close = end.end() if end else -1
            if close < 2:
                return cls(text)
            literal = body[1:close]
            tail = body[close + 1 :].strip()
            if _CANCEL.search(tail):
                return cls(text)
            direct = direct and tail in ("", ".", "!")
        else:
            if _FEEDBACK.search(body) or _CANCEL.search(body):
                return cls(text)
            parts = _FOLLOW.split(body, maxsplit=1)
            literal = None if _REFERENCE.search(parts[0]) else parts[0]
            direct = direct and len(parts) == 1 and literal is not None
        return cls(text, True, literal, bool(enter and not deny_enter), direct)

    def allow_write(self, value: str, enter: bool) -> bool:
        return bool(
            self.may_type
            and isinstance(value, str)
            and value
            and (self.literal is None or self.literal == value)
            and (not enter or self.enter)
            and value.isprintable()
            and not SECRET_PATTERN.search(value)
        )

    def allow_hotkey(self, keys: str | list[str], *, game: bool = False) -> bool:
        # Use the same chord parser as the libei sender, including aliases and
        # blocked system combinations. Right Alt doubles as AltGr on Fedora.
        try:
            mods, normal = parse_key_chord(keys)
        except (ValueError, PermissionError):
            return False
        ctrl = MODIFIERS["Ctrl"] in mods or MODIFIERS["Ctrl_R"] in mods
        shift = MODIFIERS["Shift"] in mods or MODIFIERS["Shift_R"] in mods
        if (ctrl and "V" in normal) or (shift and "Insert" in normal):
            return False
        if (ctrl and shift and "U" in normal) or MODIFIERS["AltGr"] in mods:
            return False
        if any(k in ("Enter", "Return", "KPEnter") for k in normal):
            return self.enter and not mods and len(normal) == 1
        if ctrl or any(MODIFIERS[k] in mods for k in ("Super", "Super_R", "Alt")):
            return len(normal) == 1
        if game:
            return True
        for key in normal:
            if (
                len(key) == 1
                or key in SYMBOLS
                or key in ("Space", "Spacebar")
                or key.startswith("KP")
            ):
                return bool(
                    not mods
                    and len(normal) == 1
                    and re.fullmatch(
                        r"(?:press|tap|hit) (?:the )?"
                        + re.escape(key)
                        + r"(?: key)?[.!?]*",
                        self.text,
                        re.I,
                    )
                )
        return True
