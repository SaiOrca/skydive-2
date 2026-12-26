"""Comprehensive Fedora GNOME + App Keyboard Shortcut Book & <15ms Instant Command Router.

Provides two capabilities for Skydive 2.0:
1. `match_instant_command(prompt, app, window)` — executes unambiguous shortcut,
   tab, navigation, media, editing, scroll, and local app-launch commands in <15 ms
   with zero cloud latency and zero token burn.
2. `format_shortcut_book(app, window)` — injects a crisp, app-tailored cheat-sheet
   of real keyboard shortcuts into Groq, OpenRouter, and Gemini so every model knows
   exact hotkeys before clicking slowly.
"""

from __future__ import annotations

import re
from typing import Any

# Full categorized Fedora 45 GNOME + Application Shortcut Book
SHORTCUT_BOOK: dict[str, list[tuple[str, str]]] = {
    "gnome": [
        ("Alt+Tab", "Switch application window"),
        ("Alt+grave", "Switch windows of same app"),
        ("Super", "Open GNOME Activities overview"),
        ("Super+Up", "Maximize window"),
        ("Super+Down", "Restore / unmaximize window"),
        ("Super+Left", "Snap window left half"),
        ("Super+Right", "Snap window right half"),
        ("Super+H", "Minimize window"),
        ("Alt+F4", "Close active window"),
        ("Ctrl+Alt+Right", "Next workspace"),
        ("Ctrl+Alt+Left", "Previous workspace"),
        ("Super+L", "Lock screen"),
        ("Print", "Screenshot tool"),
    ],
    "browser": [
        ("Ctrl+L", "Focus address / search bar"),
        ("Ctrl+T", "Open new tab"),
        ("Ctrl+W", "Close current tab"),
        ("Ctrl+Shift+T", "Reopen last closed tab"),
        ("Ctrl+Tab", "Next tab"),
        ("Ctrl+Shift+Tab", "Previous tab"),
        ("Ctrl+1..8", "Jump to tab 1..8 (Ctrl+9 last tab)"),
        ("Alt+Left", "Go back"),
        ("Alt+Right", "Go forward"),
        ("Ctrl+R", "Reload page (Ctrl+Shift+R hard reload)"),
        ("Ctrl+F", "Find text on page"),
        ("Ctrl+D", "Bookmark page"),
        ("Ctrl+H", "History"),
        ("Ctrl+J", "Downloads"),
        ("Ctrl+Shift+N", "New incognito / private window"),
        ("Ctrl+plus", "Zoom in"),
        ("Ctrl+minus", "Zoom out"),
        ("Ctrl+0", "Reset zoom"),
        ("F11", "Toggle fullscreen"),
    ],
    "youtube": [
        ("/", "Focus YouTube search box"),
        ("k", "Play / pause video"),
        ("f", "Toggle fullscreen"),
        ("m", "Mute / unmute video"),
        ("j", "Rewind 10 seconds"),
        ("l", "Forward 10 seconds"),
        ("Left", "Rewind 5 seconds"),
        ("Right", "Forward 5 seconds"),
        ("Shift+N", "Next video"),
        ("Shift+P", "Previous video"),
        ("c", "Toggle captions / subtitles"),
        ("t", "Theater mode"),
        ("i", "Miniplayer"),
        ("Up", "Volume up 5%"),
        ("Down", "Volume down 5%"),
    ],
    "editor": [
        ("Ctrl+A", "Select all"),
        ("Ctrl+C", "Copy"),
        ("Ctrl+V", "Paste"),
        ("Ctrl+X", "Cut"),
        ("Ctrl+Z", "Undo"),
        ("Ctrl+Shift+Z", "Redo"),
        ("Ctrl+S", "Save"),
        ("Ctrl+F", "Find"),
        ("Ctrl+H", "Find and replace"),
        ("Home", "Line start"),
        ("End", "Line end"),
        ("Ctrl+Home", "Document top"),
        ("Ctrl+End", "Document bottom"),
    ],
    "vscode": [
        ("Ctrl+Shift+P", "Command Palette"),
        ("Ctrl+P", "Quick Open file"),
        ("Ctrl+grave", "Toggle integrated terminal"),
        ("Ctrl+B", "Toggle sidebar"),
        ("Ctrl+slash", "Toggle line comment"),
        ("Ctrl+Shift+F", "Search across workspace"),
        ("Ctrl+W", "Close editor tab"),
        ("F5", "Start debugging"),
        ("Ctrl+S", "Save file"),
    ],
    "terminal": [
        ("Ctrl+Shift+C", "Copy in terminal"),
        ("Ctrl+Shift+V", "Paste in terminal"),
        ("Ctrl+Shift+T", "New terminal tab"),
        ("Ctrl+Shift+W", "Close terminal tab"),
        ("Ctrl+L", "Clear terminal screen"),
        ("Ctrl+C", "Interrupt running process"),
        ("Ctrl+D", "Exit shell / EOF"),
        ("Ctrl+R", "Reverse command history search"),
    ],
    "files": [
        ("Ctrl+L", "Edit location path bar"),
        ("Ctrl+T", "New folder tab"),
        ("Ctrl+W", "Close folder tab"),
        ("Ctrl+H", "Toggle hidden dotfiles"),
        ("Ctrl+Shift+N", "Create new folder"),
        ("F2", "Rename selected file"),
        ("Alt+Up", "Parent folder"),
        ("Alt+Left", "Back folder"),
        ("Ctrl+F", "Search files"),
    ],
    "blender": [
        ("G", "Grab / Move"),
        ("R", "Rotate"),
        ("S", "Scale"),
        ("E", "Extrude"),
        ("Tab", "Toggle Edit / Object mode"),
        ("Shift+A", "Add mesh / object"),
        ("X", "Delete selected"),
        ("Ctrl+Z", "Undo"),
        ("F3", "Operator search menu"),
        ("Numpad1", "Front view (Numpad3=Right, Numpad7=Top)"),
        ("A", "Select all"),
        ("N", "Toggle properties sidebar"),
    ],
    "media": [
        ("AudioPlay", "Play / pause media"),
        ("AudioNext", "Next track"),
        ("AudioPrev", "Previous track"),
        ("AudioMute", "Mute / unmute audio"),
        ("AudioRaiseVolume", "Volume up"),
        ("AudioLowerVolume", "Volume down"),
    ],
}

_BROWSER_RE = re.compile(r"\b(chrome|chromium|firefox|brave|edge|vivaldi|epiphany|browser)\b", re.I)
_YOUTUBE_RE = re.compile(r"\byoutube\b", re.I)
_VSCODE_RE = re.compile(r"\b(code|vs\s*code|vscodium|cursor|antigravity|windsurf)\b", re.I)
_TERM_RE = re.compile(r"\b(terminal|ptyxis|konsole|alacritty|kitty|wezterm|gnome-terminal|bash|zsh)\b", re.I)
_FILES_RE = re.compile(r"\b(files|nautilus|dolphin|thunar)\b", re.I)
_BLENDER_RE = re.compile(r"\bblender\b", re.I)

_WAKE_PREFIX_RE = re.compile(
    r"^(?:(?:hey|hi|ok|okay)[\s,]+)?(?:sky|skydive)[\s,.:!-]+|"
    r"^(?:please|just|can you|could you|now)[\s,]+",
    re.I,
)
_LOCAL_OPEN_RE = re.compile(r"^open\s+(?:the\s+)?([a-z0-9][a-z0-9 ._-]{1,24})$", re.I)


def _strip_fillers(prompt: str) -> str:
    clean = " ".join(str(prompt or "").strip().split()).rstrip(".!?")
    for _ in range(3):
        nxt = _WAKE_PREFIX_RE.sub("", clean).strip()
        if nxt == clean:
            break
        clean = nxt
    return clean.strip()


def detect_app_categories(app: str = "", window: str = "") -> list[str]:
    """Choose the highest-value shortcut book categories for the active app/window."""
    hay = f"{app} {window}"
    cats: list[str] = []
    if _YOUTUBE_RE.search(hay):
        cats.append("youtube")
    if _BROWSER_RE.search(hay) or _YOUTUBE_RE.search(hay):
        cats.append("browser")
    if _VSCODE_RE.search(hay):
        cats.append("vscode")
    if _TERM_RE.search(hay):
        cats.append("terminal")
    if _FILES_RE.search(hay):
        cats.append("files")
    if _BLENDER_RE.search(hay):
        cats.append("blender")
    if not cats:
        cats.extend(["browser", "editor"])
    elif "editor" not in cats and "terminal" not in cats:
        cats.append("editor")
    cats.append("gnome")
    return cats[:3]


def format_shortcut_book(app: str = "", window: str = "", *, compact: bool = True) -> str:
    """Render a compact, high-signal Shortcut Book tailored to the current window (~90-140 tokens)."""
    cats = detect_app_categories(app, window)
    lines = ["[SHORTCUT_BOOK — prefer these instant hotkeys over slow mouse clicks]"]
    for cat in cats:
        pairs = SHORTCUT_BOOK.get(cat) or ()
        limit = 10 if compact else len(pairs)
        joined = ", ".join(f"{k}={desc}" for k, desc in pairs[:limit])
        lines.append(f"- {cat.upper()}: {joined}")
    return "\n".join(lines)


_SPOKEN_MOD_MAP: dict[str, str] = {
    "ctrl": "Ctrl",
    "control": "Ctrl",
    "alt": "Alt",
    "shift": "Shift",
    "super": "Super",
    "win": "Super",
    "windows": "Super",
    "meta": "Super",
    "cmd": "Super",
    "command": "Super",
}
_SPOKEN_KEY_MAP: dict[str, str] = {
    "enter": "Return",
    "return": "Return",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "space": "Space",
    "spacebar": "Space",
    "backspace": "BackSpace",
    "delete": "Delete",
    "del": "Delete",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "home": "Home",
    "end": "End",
    "pageup": "PageUp",
    "pagedown": "PageDown",
    "plus": "plus",
    "minus": "minus",
    "slash": "slash",
    "grave": "grave",
    "backtick": "grave",
    "print": "Print",
    "screenshot": "Print",
}


def parse_spoken_hotkey(prompt: str) -> str | None:
    """Parse any spoken/typed shortcut key combo (e.g. 'press control shift t', 'ctrl l', 'alt f4', 'f11')."""
    clean = _strip_fillers(prompt)
    if not clean or len(clean) > 42:
        return None
    low = clean.casefold()
    low = re.sub(r"^(?:press|hit|tap|do|use|send)\s+(?:the\s+)?", "", low).strip()
    low = re.sub(r"\s+(?:key|keys|shortcut|combo|hotkey)$", "", low).strip()
    low = re.sub(r"\bpage\s+up\b", "pageup", low)
    low = re.sub(r"\bpage\s+down\b", "pagedown", low)
    raw_tokens = [t for t in re.split(r"[\s+]+", low) if t and t != "plus"]
    # Preserve literal "plus" when preceded by a modifier (e.g. "ctrl plus")
    if re.search(r"\b(?:ctrl|control|alt|shift|super)\s+plus$", low):
        raw_tokens.append("plus")
    if not raw_tokens or len(raw_tokens) > 4:
        return None

    mods: list[str] = []
    keys: list[str] = []
    for tok in raw_tokens:
        if tok in _SPOKEN_MOD_MAP and not keys:
            mod = _SPOKEN_MOD_MAP[tok]
            if mod not in mods:
                mods.append(mod)
        elif tok in _SPOKEN_KEY_MAP:
            keys.append(_SPOKEN_KEY_MAP[tok])
        elif re.fullmatch(r"f(?:[1-9]|1[0-2])", tok):
            keys.append(tok.upper())
        elif len(tok) == 1 and tok.isalnum():
            keys.append(tok.upper() if mods else tok)
        else:
            return None

    # Allow bare Super / Windows key to open GNOME Activities Overview & system search
    if len(mods) == 1 and mods[0] == "Super" and not keys:
        return "Super"

    # Require at least one modifier+key, OR an explicit function/special key (avoid hijacking bare single words)
    if len(keys) != 1:
        return None
    if not mods and not (
        re.fullmatch(r"F(?:[1-9]|1[0-2])", keys[0])
        or keys[0] in ("Return", "Escape", "Tab", "Space", "BackSpace", "Delete", "PageUp", "PageDown")
    ):
        return None
    return "+".join([*mods, keys[0]])


def match_instant_command(
    prompt: str,
    *,
    app: str = "",
    window: str = "",
) -> dict[str, Any] | None:
    """Match explicit spoken shortcut keys or pure 1-step key/scroll/app actions in <15ms.

    Never pre-scripts multi-step workflows—leaves all reasoning and complex tasks to the live AI models.
    """
    clean = _strip_fillers(prompt)
    if not clean or len(clean) > 48:
        return None
    low = clean.casefold()
    # Never hijack compound/multi-step commands ("open new tab and go to...")
    if re.search(r"\b(and|then|after|until|all|every|for\s+\d+|find out|explain|solve|write)\b", low):
        return None

    # 0. Any direct spoken/typed keyboard shortcut ("ctrl l", "press control shift t", "alt f4", "f11")
    spoken_combo = parse_spoken_hotkey(clean)
    if spoken_combo:
        return {"kind": "hotkey", "keys": spoken_combo, "label": spoken_combo}

    hay = f"{app} {window}"
    on_youtube = bool(_YOUTUBE_RE.search(hay))
    in_terminal = bool(_TERM_RE.search(hay))

    # 1. Exact browser / tab / navigation shortcuts
    direct_hotkeys: list[tuple[re.Pattern[str], str, str]] = [
        (re.compile(r"^(?:open\s+)?new\s+tab$"), "Ctrl+Shift+T" if in_terminal else "Ctrl+T", "New tab"),
        (re.compile(r"^close\s+(?:this\s+|the\s+|current\s+)?tab$"), "Ctrl+Shift+W" if in_terminal else "Ctrl+W", "Close tab"),
        (re.compile(r"^(?:reopen|restore|undo\s+close)\s+(?:the\s+|last\s+)?tab$"), "Ctrl+Shift+T", "Reopen tab"),
        (re.compile(r"^(?:next|switch)\s+tab$"), "Ctrl+Tab", "Next tab"),
        (re.compile(r"^(?:prev|previous)\s+tab$"), "Ctrl+Shift+Tab", "Previous tab"),
        (re.compile(r"^(?:go\s+)?back(?:\s+page)?$"), "Alt+Left", "Go back"),
        (re.compile(r"^(?:go\s+)?forward(?:\s+page)?$"), "Alt+Right", "Go forward"),
        (re.compile(r"^(?:reload|refresh)(?:\s+(?:the\s+|this\s+)?page)?$"), "Ctrl+R", "Reload"),
        (re.compile(r"^(?:hard\s+reload|hard\s+refresh)$"), "Ctrl+Shift+R", "Hard reload"),
        (re.compile(r"^(?:focus\s+)?(?:address|url)\s+bar$"), "Ctrl+L", "Address bar"),
        (re.compile(r"^(?:open\s+)?(?:browser\s+)?history$"), "Ctrl+H", "History"),
        (re.compile(r"^(?:open\s+)?downloads$"), "Ctrl+J", "Downloads"),
        (re.compile(r"^(?:bookmark|add\s+bookmark)(?:\s+this)?$"), "Ctrl+D", "Bookmark"),
        (re.compile(r"^(?:new\s+)?(?:incognito|private)\s+window$"), "Ctrl+Shift+N", "Private window"),
        (re.compile(r"^(?:toggle\s+|exit\s+)?full\s*screen$"), "f" if on_youtube else "F11", "Fullscreen"),
        # Editing & clipboard
        (re.compile(r"^select\s+all$"), "Ctrl+A", "Select all"),
        (re.compile(r"^copy(?:\s+(?:it|this|that|text))?$"), "Ctrl+Shift+C" if in_terminal else "Ctrl+C", "Copy"),
        (re.compile(r"^paste(?:\s+(?:it|here))?$"), "Ctrl+Shift+V" if in_terminal else "Ctrl+V", "Paste"),
        (re.compile(r"^cut(?:\s+(?:it|this|that))?$"), "Ctrl+X", "Cut"),
        (re.compile(r"^undo(?:\s+(?:it|that))?$"), "Ctrl+Z", "Undo"),
        (re.compile(r"^redo(?:\s+(?:it|that))?$"), "Ctrl+Shift+Z", "Redo"),
        (re.compile(r"^save(?:\s+(?:it|file|this))?$"), "Ctrl+S", "Save"),
        # Window & desktop management
        (re.compile(r"^(?:open\s+|show\s+)?(?:activities|overview|app\s+launcher|super\s+menu)$"), "Super", "Activities overview"),
        (re.compile(r"^(?:switch\s+(?:window|app)|alt\s+tab)$"), "Alt+Tab", "Switch window"),
        (re.compile(r"^maximize(?:\s+(?:the\s+|this\s+)?window)?$"), "Super+Up", "Maximize"),
        (re.compile(r"^(?:unmaximize|restore\s+window)$"), "Super+Down", "Restore window"),
        (re.compile(r"^minimize(?:\s+(?:the\s+|this\s+)?window)?$"), "Super+H", "Minimize"),
        (re.compile(r"^snap\s+(?:window\s+)?left$"), "Super+Left", "Snap left"),
        (re.compile(r"^snap\s+(?:window\s+)?right$"), "Super+Right", "Snap right"),
        (re.compile(r"^close\s+(?:this\s+|the\s+|active\s+)?window$"), "Alt+F4", "Close window"),
        (re.compile(r"^next\s+workspace$"), "Ctrl+Alt+Right", "Next workspace"),
        (re.compile(r"^(?:prev|previous)\s+workspace$"), "Ctrl+Alt+Left", "Previous workspace"),
        # Zoom
        (re.compile(r"^zoom\s+in$"), "Ctrl+plus", "Zoom in"),
        (re.compile(r"^zoom\s+out$"), "Ctrl+minus", "Zoom out"),
        (re.compile(r"^reset\s+zoom$"), "Ctrl+0", "Reset zoom"),
        # Video & media controls
        (re.compile(r"^(?:pause|play|resume|play\s+pause)(?:\s+(?:the\s+)?video)?$"), "k" if on_youtube else "Space", "Play / pause"),
        (re.compile(r"^(?:mute|unmute)(?:\s+(?:the\s+)?(?:video|audio|sound))?$"), "m" if on_youtube else "AudioMute", "Mute"),
        (re.compile(r"^next\s+video$"), "Shift+N" if on_youtube else "AudioNext", "Next video"),
        (re.compile(r"^(?:prev|previous)\s+video$"), "Shift+P" if on_youtube else "AudioPrev", "Previous video"),
        (re.compile(r"^(?:toggle\s+)?(?:captions|subtitles)$"), "c", "Captions"),
        (re.compile(r"^(?:skip\s+forward|forward\s+10(?:\s+seconds?)?)$"), "l" if on_youtube else "Right", "Forward 10s"),
        (re.compile(r"^(?:rewind|back\s+10(?:\s+seconds?)?)$"), "j" if on_youtube else "Left", "Rewind 10s"),
        (re.compile(r"^(?:volume\s+up|louder|increase\s+volume)$"), "AudioRaiseVolume", "Volume up"),
        (re.compile(r"^(?:volume\s+down|quieter|decrease\s+volume)$"), "AudioLowerVolume", "Volume down"),
        (re.compile(r"^(?:press\s+)?(?:enter|return)$"), "Return", "Enter"),
        (re.compile(r"^(?:press\s+)?(?:escape|esc)$"), "Escape", "Escape"),
        (re.compile(r"^(?:press\s+)?tab$"), "Tab", "Tab"),
    ]
    for pattern, keys, label in direct_hotkeys:
        if pattern.fullmatch(low):
            return {"kind": "hotkey", "keys": keys, "label": label}

    # 2. Instant tab jump: "tab 1" .. "tab 9" / "go to tab 3"
    tab_m = re.fullmatch(r"(?:go\s+to\s+|switch\s+to\s+)?tab\s+([1-9])", low)
    if tab_m:
        return {"kind": "hotkey", "keys": f"Ctrl+{tab_m.group(1)}", "label": f"Tab {tab_m.group(1)}"}

    # 3. Instant scroll: "scroll down", "scroll up", "scroll down a lot", "page down", "page up"
    scroll_m = re.fullmatch(r"(?:scroll|go)\s+(down|up|left|right)(?:\s+(more|a\s+lot|fast))?", low)
    if scroll_m:
        direction = scroll_m.group(1)
        amount = 10 if scroll_m.group(2) else 5
        return {"kind": "scroll", "direction": direction, "amount": amount, "label": f"Scrolling {direction}"}
    if low in ("page down", "pagedown"):
        return {"kind": "hotkey", "keys": "PageDown", "label": "Page down"}
    if low in ("page up", "pageup"):
        return {"kind": "hotkey", "keys": "PageUp", "label": "Page up"}

    # 4. Pure local app launch ("open terminal", "open calculator", "open chrome")
    app_m = _LOCAL_OPEN_RE.fullmatch(clean)
    if app_m:
        app_q = app_m.group(1).strip()
        if len(app_q.split()) <= 3:
            return {"kind": "open_app", "app_name": app_q, "label": f"Opening {app_q}"}

    return None
