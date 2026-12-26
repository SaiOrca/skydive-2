"""Local, private RL-style experience memory, strategy playbooks, and mistake lessons for Skydive 2.0.

Persists per-app mistakes to avoid, verified fixes, action-outcome reward scores (+1/-1),
and learned strategy playbooks (rules, controls, winning tactics) in SQLite at
~/.local/share/skydive-v2/lessons.db (mode 0600). Secret-filtered so passwords,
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
AVOID_TTL_SEC = 600.0  # Expire avoid/mistake rules after 10 minutes so temporary UI states never poison future turns
COORD_ONLY_RE = re.compile(r"^(?:click_at\()?\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*\)?$", re.I)


def _clean_text(text: str, limit: int = 180) -> str:
    return " ".join(str(text or "").split())[:limit]


def _clean_app(app: str) -> str:
    cleaned = _clean_text(app, 48).casefold()
    return cleaned or "global"


def _clean_scope_key(value: str, limit: int = 96) -> str:
    return _clean_text(value, limit).casefold()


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
                window_title TEXT NOT NULL DEFAULT '',
                element_text TEXT NOT NULL DEFAULT '',
                hits INTEGER NOT NULL DEFAULT 1,
                updated_at REAL NOT NULL,
                expires_at REAL,
                UNIQUE(app, kind, lesson)
            );
            CREATE INDEX IF NOT EXISTS idx_lessons_app_updated
                ON lessons(app, updated_at DESC);
            CREATE TABLE IF NOT EXISTS avoid_rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                app TEXT NOT NULL,
                window_title TEXT NOT NULL,
                element_text TEXT NOT NULL,
                reason TEXT NOT NULL,
                hits INTEGER NOT NULL DEFAULT 1,
                updated_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                UNIQUE(app, window_title, element_text)
            );
            CREATE INDEX IF NOT EXISTS idx_avoid_scope_exp
                ON avoid_rules(app, window_title, expires_at DESC);
            CREATE TABLE IF NOT EXISTS experiences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                app TEXT NOT NULL,
                window_title TEXT NOT NULL DEFAULT '',
                element_text TEXT NOT NULL DEFAULT '',
                action TEXT NOT NULL,
                outcome TEXT NOT NULL,
                reward INTEGER NOT NULL,
                ts REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_experiences_app_ts
                ON experiences(app, ts DESC);
            CREATE TABLE IF NOT EXISTS playbooks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain TEXT NOT NULL UNIQUE,
                rules TEXT NOT NULL DEFAULT '',
                strategy TEXT NOT NULL DEFAULT '',
                reward_score REAL NOT NULL DEFAULT 0.0,
                wins INTEGER NOT NULL DEFAULT 0,
                losses INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_playbooks_score
                ON playbooks(reward_score DESC, updated_at DESC);
            """
        )
        # Non-destructive schema migration for existing ~/.local/share/skydive-v2/lessons.db files
        self._ensure_columns("lessons", {"window_title": "TEXT NOT NULL DEFAULT ''", "element_text": "TEXT NOT NULL DEFAULT ''", "expires_at": "REAL"})
        self._ensure_columns("experiences", {"window_title": "TEXT NOT NULL DEFAULT ''", "element_text": "TEXT NOT NULL DEFAULT ''"})
        self.db.commit()

    def _ensure_columns(self, table: str, cols: dict[str, str]) -> None:
        existing = {row[1] for row in self.db.execute(f"PRAGMA table_info({table})").fetchall()}
        for col, ddl in cols.items():
            if col not in existing:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")

    def purge_expired(self, *, now: float | None = None) -> int:
        """Expire stale avoid/mistake rules (>10 min old) so temporary UI states never poison future turns."""
        ts = time.time() if now is None else float(now)
        c1 = self.db.execute("DELETE FROM avoid_rules WHERE expires_at <= ?", (ts,))
        c2 = self.db.execute("DELETE FROM lessons WHERE expires_at IS NOT NULL AND expires_at <= ?", (ts,))
        removed = (c1.rowcount or 0) + (c2.rowcount or 0)
        if removed:
            self.db.commit()
        return removed

    def record(
        self,
        app: str,
        lesson: str,
        *,
        kind: str = "mistake",
        window_title: str = "",
        element_text: str = "",
        ttl_sec: float | None = None,
        now: float | None = None,
    ) -> bool:
        """Save a mistake/fix/preference lesson unless it looks sensitive (mistakes expire after 10 min)."""
        clean_lesson = _clean_text(lesson, 180)
        if len(clean_lesson) < 6 or SECRET_PATTERN.search(clean_lesson):
            return False
        norm_kind = kind.strip().casefold()
        if norm_kind not in VALID_KINDS:
            norm_kind = "mistake"
        norm_app = _clean_app(app)
        norm_win = _clean_scope_key(window_title, 96)
        norm_el = _clean_scope_key(element_text, 64)
        ts = time.time() if now is None else float(now)
        # Mistake/avoid lessons automatically expire after 10 min; fixes & preferences stay persistent
        if norm_kind == "mistake":
            eff_ttl = AVOID_TTL_SEC if ttl_sec is None else max(0.0, float(ttl_sec))
            expires_at: float | None = (ts + eff_ttl) if eff_ttl > 0 else None
        else:
            expires_at = (ts + float(ttl_sec)) if (ttl_sec is not None and ttl_sec > 0) else None
        self.db.execute(
            """
            INSERT INTO lessons(app, kind, lesson, window_title, element_text, hits, updated_at, expires_at)
            VALUES (?, ?, ?, ?, ?, 1, ?, ?)
            ON CONFLICT(app, kind, lesson) DO UPDATE SET
                hits = hits + 1,
                window_title = CASE WHEN excluded.window_title != '' THEN excluded.window_title ELSE lessons.window_title END,
                element_text = CASE WHEN excluded.element_text != '' THEN excluded.element_text ELSE lessons.element_text END,
                updated_at = excluded.updated_at,
                expires_at = excluded.expires_at
            """,
            (norm_app, norm_kind, clean_lesson, norm_win, norm_el, ts, expires_at),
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

    def record_avoid(
        self,
        app: str,
        window_title: str,
        element_text: str,
        reason: str,
        *,
        ttl_sec: float = AVOID_TTL_SEC,
        now: float | None = None,
    ) -> bool:
        """Record a strictly scoped (app_name, window_title, element_text) avoid rule expiring after 10 min.

        Refuses generic/empty targets or raw coordinate strings so temporary UI states never cause panic clicks.
        """
        norm_app = _clean_scope_key(app, 48)
        norm_win = _clean_scope_key(window_title, 96)
        norm_el = _clean_scope_key(element_text, 64)
        clean_reason = _clean_text(reason, 160)
        if not norm_app or norm_app == "global" or not norm_win or len(norm_el) < 2:
            return False
        if COORD_ONLY_RE.match(norm_el):
            return False
        if SECRET_PATTERN.search(norm_el) or SECRET_PATTERN.search(clean_reason):
            return False
        ts = time.time() if now is None else float(now)
        expires_at = ts + max(10.0, float(ttl_sec))
        self.purge_expired(now=ts)
        self.db.execute(
            """
            INSERT INTO avoid_rules(app, window_title, element_text, reason, hits, updated_at, expires_at)
            VALUES (?, ?, ?, ?, 1, ?, ?)
            ON CONFLICT(app, window_title, element_text) DO UPDATE SET
                reason = excluded.reason,
                hits = hits + 1,
                updated_at = excluded.updated_at,
                expires_at = excluded.expires_at
            """,
            (norm_app, norm_win, norm_el, clean_reason or "no expected change", ts, expires_at),
        )
        self.db.commit()
        return True

    def relevant_avoids(
        self,
        app: str,
        window_title: str,
        *,
        visible_elements: list[str] | set[str] | None = None,
        now: float | None = None,
        limit: int = 5,
    ) -> list[dict]:
        """Return ONLY non-expired avoid rules matching the exact (app, window_title, element_text) scope."""
        ts = time.time() if now is None else float(now)
        self.purge_expired(now=ts)
        norm_app = _clean_scope_key(app, 48)
        norm_win = _clean_scope_key(window_title, 96)
        if not norm_app or not norm_win:
            return []
        rows = self.db.execute(
            """
            SELECT app, window_title, element_text, reason, hits, expires_at
            FROM avoid_rules
            WHERE app = ? AND window_title = ? AND expires_at > ?
            ORDER BY hits DESC, updated_at DESC
            LIMIT ?
            """,
            (norm_app, norm_win, ts, max(1, min(15, int(limit)))),
        ).fetchall()
        results = [dict(r) for r in rows]
        if visible_elements is not None:
            vis_norm = {_clean_scope_key(v, 64) for v in visible_elements if v}
            results = [r for r in results if r["element_text"] in vis_norm]
        return results[:limit]

    def relevant(
        self,
        app: str = "",
        *,
        window: str = "",
        now: float | None = None,
        limit: int = 8,
    ) -> list[dict]:
        """Return highest-signal non-expired lessons for the active app/window plus global lessons."""
        ts = time.time() if now is None else float(now)
        self.purge_expired(now=ts)
        norm_app = _clean_app(app)
        norm_win = _clean_scope_key(window, 96)
        rows = self.db.execute(
            """
            SELECT app, kind, lesson, window_title, element_text, hits
            FROM lessons
            WHERE app IN (?, 'global')
              AND (expires_at IS NULL OR expires_at > ?)
              AND (kind != 'mistake' OR window_title = '' OR window_title = ?)
            ORDER BY CASE WHEN app = ? THEN 0 ELSE 1 END, hits DESC, updated_at DESC
            LIMIT ?
            """,
            (norm_app, ts, norm_win, norm_app, max(1, min(20, int(limit)))),
        ).fetchall()
        return [dict(r) for r in rows]

    def list_all(self, *, limit: int = 8, now: float | None = None) -> list[dict]:
        """Return the most recent/frequent non-expired lessons across all apps."""
        ts = time.time() if now is None else float(now)
        self.purge_expired(now=ts)
        rows = self.db.execute(
            """
            SELECT app, kind, lesson, window_title, element_text, hits
            FROM lessons
            WHERE expires_at IS NULL OR expires_at > ?
            ORDER BY updated_at DESC, hits DESC
            LIMIT ?
            """,
            (ts, max(1, min(20, int(limit)))),
        ).fetchall()
        return [dict(r) for r in rows]

    def record_experience(
        self,
        app: str,
        action: str,
        outcome: str,
        reward: int,
        *,
        window_title: str = "",
        element_text: str = "",
        now: float | None = None,
    ) -> dict:
        """Log an RL action outcome (+1 worked, -1 failed) and auto-create strictly scoped 10-min avoid rules."""
        clean_action = _clean_text(action, 120)
        clean_outcome = _clean_text(outcome, 160)
        if not clean_action or SECRET_PATTERN.search(clean_action) or SECRET_PATTERN.search(clean_outcome):
            return {"recorded": False, "auto_lesson_created": False, "recent_failures": 0}
        norm_app = _clean_app(app)
        norm_win = _clean_scope_key(window_title, 96)
        norm_el = _clean_scope_key(element_text, 64)
        clamped = max(-2, min(2, int(reward)))
        ts = time.time() if now is None else float(now)
        self.purge_expired(now=ts)
        self.db.execute(
            "INSERT INTO experiences(app, window_title, element_text, action, outcome, reward, ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (norm_app, norm_win, norm_el, clean_action, clean_outcome, clamped, ts),
        )
        # Keep the experience replay buffer compact (last 400 action trials)
        self.db.execute(
            """
            DELETE FROM experiences WHERE id NOT IN (
                SELECT id FROM experiences ORDER BY ts DESC LIMIT 400
            )
            """
        )
        # Reinforce or penalize any matching domain playbook automatically
        if clamped > 0:
            self.db.execute(
                """
                UPDATE playbooks
                SET reward_score = ROUND(reward_score * 0.90 + ?, 2),
                    wins = wins + 1,
                    updated_at = ?
                WHERE domain = ?
                """,
                (float(clamped), ts, norm_app),
            )
        elif clamped < 0:
            self.db.execute(
                """
                UPDATE playbooks
                SET reward_score = ROUND(reward_score * 0.90 + ?, 2),
                    losses = losses + 1,
                    updated_at = ?
                WHERE domain = ?
                """,
                (float(clamped), ts, norm_app),
            )

        auto_avoid = False
        recent_fails = 0
        if clamped < 0:
            row = self.db.execute(
                """
                SELECT COUNT(*) FROM experiences
                WHERE app = ? AND window_title = ? AND action = ? AND reward < 0 AND ts >= ?
                """,
                (norm_app, norm_win, clean_action, ts - AVOID_TTL_SEC),
            ).fetchone()
            recent_fails = int(row[0]) if row else 0
            # Strictly scope auto-avoid rules to exact (app, window_title, element_text) — never generic regions!
            if recent_fails >= 2 and norm_win and norm_el:
                auto_avoid = self.record_avoid(
                    norm_app,
                    norm_win,
                    norm_el,
                    clean_outcome or "no expected change",
                    ttl_sec=AVOID_TTL_SEC,
                    now=ts,
                )
        self.db.commit()
        return {
            "recorded": True,
            "auto_lesson_created": auto_avoid,
            "recent_failures": recent_fails,
        }

    def upsert_playbook(
        self,
        domain: str,
        *,
        rules: str = "",
        strategy: str = "",
        reward_delta: float = 0.0,
    ) -> bool:
        """Store or refine learned rules, mechanics, and winning strategy for any game, app, or logical workflow."""
        norm_domain = _clean_app(domain)
        clean_rules = _clean_text(rules, 240)
        clean_strategy = _clean_text(strategy, 260)
        if not (clean_rules or clean_strategy):
            return False
        if SECRET_PATTERN.search(clean_rules) or SECRET_PATTERN.search(clean_strategy):
            return False
        now = time.time()
        delta = max(-2.0, min(2.0, float(reward_delta)))
        win_inc = 1 if delta > 0 else 0
        loss_inc = 1 if delta < 0 else 0
        existing = self.db.execute(
            "SELECT rules, strategy, reward_score, wins, losses FROM playbooks WHERE domain = ?",
            (norm_domain,),
        ).fetchone()
        if existing:
            merged_rules = clean_rules or existing["rules"]
            merged_strategy = clean_strategy or existing["strategy"]
            new_score = round(float(existing["reward_score"]) * 0.85 + delta, 2)
            self.db.execute(
                """
                UPDATE playbooks
                SET rules = ?, strategy = ?, reward_score = ?,
                    wins = wins + ?, losses = losses + ?, updated_at = ?
                WHERE domain = ?
                """,
                (merged_rules, merged_strategy, new_score, win_inc, loss_inc, now, norm_domain),
            )
        else:
            self.db.execute(
                """
                INSERT INTO playbooks(domain, rules, strategy, reward_score, wins, losses, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (norm_domain, clean_rules, clean_strategy, round(delta, 2), win_inc, loss_inc, now),
            )
        self.db.execute(
            """
            DELETE FROM playbooks WHERE id NOT IN (
                SELECT id FROM playbooks ORDER BY reward_score DESC, updated_at DESC LIMIT 80
            )
            """
        )
        self.db.commit()
        return True

    def get_playbook(self, domain: str) -> dict | None:
        norm = _clean_app(domain)
        row = self.db.execute(
            "SELECT domain, rules, strategy, reward_score, wins, losses FROM playbooks WHERE domain = ?",
            (norm,),
        ).fetchone()
        return dict(row) if row else None

    def relevant_playbooks(self, app: str = "", *, window: str = "", limit: int = 3) -> list[dict]:
        norm_app = _clean_app(app)
        norm_scope = _clean_text(f"{app} {window}", 120).casefold() or norm_app
        rows = self.db.execute(
            """
            SELECT domain, rules, strategy, reward_score, wins, losses
            FROM playbooks
            WHERE domain = ?
               OR (LENGTH(domain) >= 3 AND ? LIKE '%' || domain || '%')
               OR (LENGTH(?) >= 3 AND domain LIKE '%' || ? || '%')
            ORDER BY CASE WHEN domain = ? THEN 0 ELSE 1 END, reward_score DESC, updated_at DESC
            LIMIT ?
            """,
            (norm_app, norm_scope, norm_app, norm_app, norm_app, max(1, min(6, int(limit)))),
        ).fetchall()
        return [dict(r) for r in rows]

    def recent_failures(
        self,
        app: str = "",
        *,
        window: str = "",
        now: float | None = None,
        limit: int = 3,
    ) -> list[dict]:
        norm_app = _clean_app(app)
        norm_win = _clean_scope_key(window, 96)
        ts = time.time() if now is None else float(now)
        cutoff = ts - AVOID_TTL_SEC
        if norm_win:
            rows = self.db.execute(
                """
                SELECT action, outcome, element_text, COUNT(*) AS fails
                FROM experiences
                WHERE app = ? AND window_title = ? AND reward < 0 AND ts >= ?
                GROUP BY action, outcome, element_text
                ORDER BY MAX(ts) DESC
                LIMIT ?
                """,
                (norm_app, norm_win, cutoff, max(1, min(5, int(limit)))),
            ).fetchall()
        else:
            rows = self.db.execute(
                """
                SELECT action, outcome, element_text, COUNT(*) AS fails
                FROM experiences
                WHERE app = ? AND reward < 0 AND ts >= ?
                GROUP BY action, outcome, element_text
                ORDER BY MAX(ts) DESC
                LIMIT ?
                """,
                (norm_app, cutoff, max(1, min(5, int(limit)))),
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self, *, now: float | None = None) -> dict:
        self.purge_expired(now=now)
        lessons = self.count(now=now)
        pb_row = self.db.execute("SELECT COUNT(*) FROM playbooks").fetchone()
        av_row = self.db.execute("SELECT COUNT(*) FROM avoid_rules").fetchone()
        exp_row = self.db.execute(
            "SELECT COUNT(*), SUM(CASE WHEN reward > 0 THEN 1 ELSE 0 END) FROM experiences"
        ).fetchone()
        total_exp = int(exp_row[0]) if exp_row and exp_row[0] else 0
        pos_exp = int(exp_row[1]) if exp_row and exp_row[1] else 0
        return {
            "lessons": lessons,
            "avoids": int(av_row[0]) if av_row else 0,
            "playbooks": int(pb_row[0]) if pb_row else 0,
            "experiences": total_exp,
            "success_rate": round(pos_exp / total_exp, 2) if total_exp else 1.0,
        }

    def top_winning_actions(
        self,
        app: str = "",
        *,
        window: str = "",
        limit: int = 4,
    ) -> list[dict]:
        """Return highest-reward proven actions for this app/window so RL visibly adapts policy."""
        norm_app = _clean_app(app)
        if not norm_app or norm_app == "global":
            return []
        rows = self.db.execute(
            """
            SELECT action,
                   SUM(CASE WHEN reward > 0 THEN 1 ELSE 0 END) AS wins,
                   SUM(CASE WHEN reward < 0 THEN 1 ELSE 0 END) AS losses,
                   SUM(reward) AS score
            FROM experiences
            WHERE app = ?
            GROUP BY action
            HAVING wins >= 1 AND score > 0
            ORDER BY score DESC, wins DESC, MAX(ts) DESC
            LIMIT ?
            """,
            (norm_app, max(1, min(6, int(limit)))),
        ).fetchall()
        out = []
        for r in rows:
            w, l = int(r["wins"] or 0), int(r["losses"] or 0)
            out.append(
                {
                    "action": r["action"],
                    "wins": w,
                    "losses": l,
                    "score": int(r["score"] or 0),
                    "win_rate": round(w / max(1, w + l) * 100),
                }
            )
        return out

    def format_context(
        self,
        app: str = "",
        *,
        window: str = "",
        visible_elements: list[str] | set[str] | None = None,
        now: float | None = None,
        limit: int = 8,
    ) -> str:
        ts = time.time() if now is None else float(now)
        self.purge_expired(now=ts)
        sections: list[str] = []
        rows = self.relevant(app, window=window, now=ts, limit=limit)
        if rows:
            lines = ["[LEARNED_LESSONS — apply automatically and never repeat past mistakes]"]
            for r in rows:
                tag = {"mistake": "AVOID", "fix": "USE", "preference": "PREF"}.get(r["kind"], "NOTE")
                scope = r["app"] if r["app"] != "global" else "all"
                lines.append(f"- [{tag} · {scope}] {r['lesson']}")
            sections.append("\n".join(lines))

        wins = self.top_winning_actions(app, window=window, limit=4) if app else []
        if wins:
            w_lines = ["[RL_PROVEN_ACTIONS — highest-reward actions that worked in this app; prefer these]"]
            for w in wins:
                w_lines.append(f"- {w['action']} ({w['win_rate']}% success, +{w['score']} reward)")
            sections.append("\n".join(w_lines))

        avoids = self.relevant_avoids(app, window, visible_elements=visible_elements, now=ts, limit=5) if (app and window) else []
        if avoids:
            av_lines = ["[SCOPED_AVOID — exact (app, window, element) rules active for 10 min]"]
            for av in avoids:
                av_lines.append(f"- [AVOID · {av['element_text']}] {av['reason']} (x{av['hits']})")
            sections.append("\n".join(av_lines))

        playbooks = self.relevant_playbooks(app, window=window, limit=2) if (app or window) else []
        if playbooks:
            pb_lines = ["[STRATEGY_PLAYBOOK — proven rules & tactics ranked by experience reward]"]
            for pb in playbooks:
                score_str = f"{pb['reward_score']:+.1f} ({pb['wins']}W/{pb['losses']}L)"
                parts = []
                if pb["rules"]:
                    parts.append(f"Rules: {pb['rules']}")
                if pb["strategy"]:
                    parts.append(f"Strategy: {pb['strategy']}")
                pb_lines.append(f"- [{pb['domain']} {score_str}] {' | '.join(parts)}")
            sections.append("\n".join(pb_lines))

        fails = self.recent_failures(app, window=window, now=ts, limit=3) if app else []
        if fails:
            f_lines = ["[RECENT_FAILED_ACTIONS — adapt strategy; do NOT repeat these]"]
            for f in fails:
                el_tag = f" on '{f['element_text']}'" if f.get("element_text") else ""
                f_lines.append(f"- {f['action']}{el_tag} failed x{f['fails']} ({f['outcome']})")
            sections.append("\n".join(f_lines))

        return "\n\n".join(sections)

    def count(self, *, now: float | None = None) -> int:
        self.purge_expired(now=now)
        row = self.db.execute("SELECT COUNT(*) FROM lessons").fetchone()
        return int(row[0]) if row else 0

    def forget_all(self) -> int:
        cur_l = self.db.execute("DELETE FROM lessons")
        self.db.execute("DELETE FROM avoid_rules")
        self.db.execute("DELETE FROM playbooks")
        self.db.execute("DELETE FROM experiences")
        self.db.commit()
        return cur_l.rowcount

    def close(self) -> None:
        self.db.close()
