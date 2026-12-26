"""Local, private mistake & self-correction lesson memory for Skydive 2.0.

Persists per-app mistakes to avoid, verified fixes, and user preferences in SQLite
at ~/.local/share/skydive-v2/lessons.db (mode 0600). Secret-filtered so passwords,
API keys, and tokens are never stored.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sqlite3
import time

DEFAULT_DB = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "skydive-v2/lessons.db"

SECRET_PATTERN = re.compile(
    r"(?:password|passwd|passcode|otp|pin\b|secret|api[_-]?key|token|bearer|cvv|ssn|"
    r"credit\s*card|sk-[a-z0-9]{10,}|aq\.[a-z0-9._-]{10,}|aiza[a-z0-9_-]{10,})",
    re.I,
)

VALID_KINDS = frozenset(("mistake", "fix", "preference"))


def _clean_text(text: str, limit: int = 180) -> str:
    return " ".join(str(text or "").split())[:limit]


def _clean_app(app: str) -> str:
    cleaned = _clean_text(app, 48).casefold()
    return cleaned or "global"


class LessonMemory:
    """Sub-millisecond SQLite memory so Skydive learns from mistakes and never repeats them."""

    def __init__(self, path: Path = DEFAULT_DB) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = sqlite3.connect(str(self.path))
        self.db.row_factory = sqlite3.Row
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS lessons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                app TEXT NOT NULL,
                kind TEXT NOT NULL,
                lesson TEXT NOT NULL,
                hits INTEGER NOT NULL DEFAULT 1,
                updated_at REAL NOT NULL,
                UNIQUE(app, kind, lesson)
            );
            CREATE INDEX IF NOT EXISTS idx_lessons_app_updated
                ON lessons(app, updated_at DESC);
            """
        )
        self.db.commit()

    def record(self, app: str, lesson: str, *, kind: str = "mistake") -> bool:
        """Save a mistake/fix/preference lesson unless it looks sensitive."""
        clean_lesson = _clean_text(lesson, 180)
        if len(clean_lesson) < 6 or SECRET_PATTERN.search(clean_lesson):
            return False
        norm_kind = kind.strip().casefold()
        if norm_kind not in VALID_KINDS:
            norm_kind = "mistake"
        norm_app = _clean_app(app)
        now = time.time()
        self.db.execute(
            """
            INSERT INTO lessons(app, kind, lesson, hits, updated_at)
            VALUES (?, ?, ?, 1, ?)
            ON CONFLICT(app, kind, lesson) DO UPDATE SET
                hits = hits + 1,
                updated_at = excluded.updated_at
            """,
            (norm_app, norm_kind, clean_lesson, now),
        )
        # Keep the store compact (max 150 most recent/useful lessons)
        self.db.execute(
            """
            DELETE FROM lessons WHERE id NOT IN (
                SELECT id FROM lessons ORDER BY hits DESC, updated_at DESC LIMIT 150
            )
            """
        )
        self.db.commit()
        return True

    def relevant(self, app: str = "", *, limit: int = 8) -> list[dict]:
        """Return the highest-signal lessons for the active app plus global lessons."""
        norm_app = _clean_app(app)
        rows = self.db.execute(
            """
            SELECT app, kind, lesson, hits
            FROM lessons
            WHERE app IN (?, 'global')
            ORDER BY CASE WHEN app = ? THEN 0 ELSE 1 END, hits DESC, updated_at DESC
            LIMIT ?
            """,
            (norm_app, norm_app, max(1, min(20, int(limit)))),
        ).fetchall()
        return [dict(r) for r in rows]

    def format_context(self, app: str = "", *, limit: int = 8) -> str:
        rows = self.relevant(app, limit=limit)
        if not rows:
            return ""
        lines = ["[LEARNED_LESSONS — apply automatically and never repeat past mistakes]"]
        for r in rows:
            tag = {"mistake": "AVOID", "fix": "USE", "preference": "PREF"}.get(r["kind"], "NOTE")
            scope = r["app"] if r["app"] != "global" else "all"
            lines.append(f"- [{tag} · {scope}] {r['lesson']}")
        return "\n".join(lines)

    def count(self) -> int:
        row = self.db.execute("SELECT COUNT(*) FROM lessons").fetchone()
        return int(row[0]) if row else 0

    def forget_all(self) -> int:
        cur = self.db.execute("DELETE FROM lessons")
        self.db.commit()
        return cur.rowcount

    def close(self) -> None:
        self.db.close()
