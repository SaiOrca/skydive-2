"""Official 'Sign in with ChatGPT' OAuth 2.0 (PKCE) manager & native GTK4 sign-in popup.

Uses OpenAI's documented OpenID Connect / OAuth 2.0 endpoints (`https://auth.openai.com`)
with `chatgpt.tokens.use.direct`, RFC 7591 dynamic client registration or an explicit
`OPENAI_OAUTH_CLIENT_ID` (`oaiapp_...`), official Codex CLI (`codex login` / `~/.codex/auth.json`)
session discovery, and optional `OPENAI_API_KEY` fallback.

All credentials are stored strictly locally with mode 0600 and never logged or sent to the overlay.
"""

from __future__ import annotations

import asyncio
import base64
from contextlib import suppress
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse
import webbrowser

import httpx

LOG = logging.getLogger("skydive.chatgpt_auth")

OPENAI_ISSUER = "https://auth.openai.com"
OPENAI_DISCOVERY_URL = f"{OPENAI_ISSUER}/.well-known/openid-configuration"
OPENAI_AUTHORIZE_URL = f"{OPENAI_ISSUER}/api/accounts/authorize"
OPENAI_TOKEN_URL = f"{OPENAI_ISSUER}/api/accounts/oauth/token"
OPENAI_API_RESOURCE = "https://api.openai.com/v1"
OPENAI_OAUTH_SCOPES = "openid profile email offline_access chatgpt.tokens.use.direct"

DEFAULT_TERRA_MODEL = os.environ.get("OPENAI_TERRA_MODEL", "gpt-6.1-terra").strip() or "gpt-6.1-terra"
AVAILABLE_TERRA_MODELS = (
    "gpt-6.1-terra",
    "gpt-6.1-terra-mini",
    "gpt-5.4",
    "gpt-4o",
)

DEFAULT_AUTH_PATH = (
    Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "skydive-2" / "chatgpt_auth.json"
)
DEFAULT_CODEX_AUTH_PATH = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"
_SCRIPT = os.path.abspath(__file__)


def generate_pkce_pair() -> tuple[str, str]:
    """Generate RFC 7636 PKCE (code_verifier, S256 code_challenge)."""
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def decode_jwt_claims(token: str) -> dict[str, Any]:
    """Decode unsigned JWT payload claims strictly for UI display (email/name/exp)."""
    parts = str(token or "").split(".")
    if len(parts) < 2:
        return {}
    payload = parts[1]
    pad = "=" * ((4 - len(payload) % 4) % 4)
    try:
        raw = base64.urlsafe_b64decode(payload + pad)
        data = json.loads(raw.decode("utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def build_authorize_url(
    *,
    client_id: str,
    redirect_uri: str,
    state: str,
    code_challenge: str,
    authorize_endpoint: str = OPENAI_AUTHORIZE_URL,
    scope: str = OPENAI_OAUTH_SCOPES,
    resource: str = OPENAI_API_RESOURCE,
) -> str:
    """Build OpenAI's official 'Sign in with ChatGPT' OAuth 2.0 + PKCE authorization URL."""
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "scope": scope,
        "resource": resource,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    return f"{authorize_endpoint}?{urlencode(params)}"


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with suppress(OSError):
        os.chmod(path.parent, 0o700)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    raw = json.dumps(data, indent=2, sort_keys=True).encode("utf-8")
    with tmp.open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(raw)
    tmp.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        if not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


class ChatGPTAuthManager:
    """Manages official ChatGPT OAuth 2.0 tokens, Codex CLI session reuse, and API key fallback."""

    def __init__(
        self,
        auth_path: Path | None = None,
        codex_path: Path | None = None,
    ) -> None:
        self.auth_path = Path(auth_path) if auth_path is not None else DEFAULT_AUTH_PATH
        self.codex_path = Path(codex_path) if codex_path is not None else DEFAULT_CODEX_AUTH_PATH
        self._refresh_lock = asyncio.Lock()

    def load(self) -> dict[str, Any]:
        return _read_json(self.auth_path)

    def save(self, data: dict[str, Any]) -> None:
        _atomic_write_json(self.auth_path, data)

    def read_codex_session(self) -> dict[str, Any] | None:
        """Read an active official OpenAI Codex CLI ChatGPT session without mutating its rotating tokens."""
        data = _read_json(self.codex_path)
        if not data:
            return None
        tokens = data.get("tokens") if isinstance(data.get("tokens"), dict) else data
        access = str(tokens.get("access_token") or "").strip()
        api_key = str(data.get("OPENAI_API_KEY") or "").strip()
        if not access and not api_key:
            return None
        id_token = str(tokens.get("id_token") or "")
        claims = decode_jwt_claims(id_token) or decode_jwt_claims(access)
        exp = float(claims.get("exp") or 0.0)
        return {
            "auth_mode": "codex" if access else "api_key",
            "access_token": access or api_key,
            "email": str(claims.get("email") or ""),
            "name": str(claims.get("name") or ""),
            "expires_at": exp,
            "account_id": str(tokens.get("account_id") or claims.get("sub") or ""),
        }

    def selected_model(self) -> str:
        env_model = os.environ.get("OPENAI_TERRA_MODEL", "").strip()
        if env_model:
            return env_model
        stored = str(self.load().get("model") or "").strip()
        return stored or DEFAULT_TERRA_MODEL

    def popup_dismissed(self) -> bool:
        return bool(self.load().get("skipped_popup", False))

    def set_popup_dismissed(self, dismissed: bool = True) -> None:
        data = self.load()
        data["skipped_popup"] = bool(dismissed)
        self.save(data)

    def status(self) -> dict[str, Any]:
        """Return safe non-secret authentication state (strictly manual sign-in — NEVER auto-logs in)."""
        stored = self.load()
        mode = str(stored.get("auth_mode") or "").strip()
        if mode == "chatgpt_oauth" and stored.get("access_token"):
            return {
                "signed_in": True,
                "auth_mode": "chatgpt_oauth",
                "email": str(stored.get("email") or ""),
                "name": str(stored.get("name") or ""),
                "model": self.selected_model(),
                "has_refresh": bool(stored.get("refresh_token")),
            }
        if mode == "codex":
            codex = self.read_codex_session()
            if codex:
                return {
                    "signed_in": True,
                    "auth_mode": "codex",
                    "email": codex["email"],
                    "name": codex["name"],
                    "model": self.selected_model(),
                    "has_refresh": False,
                }
        if mode == "api_key" and stored.get("api_key"):
            return {
                "signed_in": True,
                "auth_mode": "api_key",
                "email": "",
                "name": "OpenAI API Key",
                "model": self.selected_model(),
                "has_refresh": False,
            }
        return {
            "signed_in": False,
            "auth_mode": "",
            "email": "",
            "name": "",
            "model": self.selected_model(),
            "has_refresh": False,
        }

    def has_active_session(self) -> bool:
        return bool(self.status().get("signed_in"))

    def current_token_sync(self) -> str:
        """Fast synchronous lookup of the manually signed-in Bearer token (never auto-adopts tokens)."""
        stored = self.load()
        mode = str(stored.get("auth_mode") or "").strip()
        if mode == "chatgpt_oauth" and stored.get("access_token"):
            return str(stored["access_token"]).strip()
        if mode == "codex":
            codex = self.read_codex_session()
            if codex:
                return codex["access_token"]
        if mode == "api_key" and stored.get("api_key"):
            return str(stored["api_key"]).strip()
        return ""

    async def ensure_valid_access_token(self, *, force_refresh: bool = False) -> str:
        """Return a valid Bearer token for the manually signed-in session, refreshing OAuth when expiring."""
        stored = self.load()
        mode = str(stored.get("auth_mode") or "").strip()
        if mode == "chatgpt_oauth" and stored.get("access_token"):
            exp = float(stored.get("expires_at") or 0.0)
            needs_refresh = force_refresh or (exp > 0.0 and time.time() >= exp - 120.0)
            if needs_refresh and stored.get("refresh_token") and stored.get("client_id"):
                refreshed = await self.refresh_oauth_token()
                if refreshed:
                    return refreshed
            return str(stored.get("access_token") or "").strip()
        if mode == "codex":
            codex = self.read_codex_session()
            return codex["access_token"] if codex else ""
        if mode == "api_key" and stored.get("api_key"):
            return str(stored["api_key"]).strip()
        return ""

    async def refresh_oauth_token(self) -> str:
        """Rotate an expiring ChatGPT OAuth refresh_token atomically via OpenAI's token endpoint."""
        async with self._refresh_lock:
            stored = self.load()
            if stored.get("auth_mode") != "chatgpt_oauth":
                return ""
            refresh_tok = str(stored.get("refresh_token") or "").strip()
            client_id = str(stored.get("client_id") or "").strip()
            token_url = str(stored.get("token_endpoint") or OPENAI_TOKEN_URL).strip()
            if not refresh_tok or not client_id:
                return ""
            form = {
                "grant_type": "refresh_token",
                "refresh_token": refresh_tok,
                "client_id": client_id,
            }
            try:
                async with httpx.AsyncClient(timeout=12.0) as client:
                    resp = await client.post(
                        token_url,
                        data=form,
                        headers={"Accept": "application/json"},
                    )
                if resp.status_code != 200:
                    LOG.warning("ChatGPT OAuth token refresh failed (HTTP %d)", resp.status_code)
                    return ""
                body = resp.json()
                new_access = str(body.get("access_token") or "").strip()
                if not new_access:
                    return ""
                expires_in = float(body.get("expires_in") or 3600.0)
                stored["access_token"] = new_access
                if body.get("refresh_token"):
                    stored["refresh_token"] = str(body["refresh_token"]).strip()
                if body.get("id_token"):
                    stored["id_token"] = str(body["id_token"]).strip()
                    claims = decode_jwt_claims(stored["id_token"])
                    if claims.get("email"):
                        stored["email"] = str(claims["email"])
                    if claims.get("name"):
                        stored["name"] = str(claims["name"])
                stored["expires_at"] = round(time.time() + expires_in, 1)
                stored["updated_at"] = round(time.time(), 1)
                self.save(stored)
                LOG.info("Refreshed ChatGPT OAuth access token cleanly")
                return new_access
            except Exception as exc:
                LOG.warning("ChatGPT OAuth refresh error (%s)", type(exc).__name__)
                return ""

    def save_api_key(self, api_key: str, *, model: str = "") -> dict[str, Any]:
        clean = str(api_key or "").strip()
        if not clean:
            return {"ok": False, "error": "API key cannot be empty"}
        data = self.load()
        data.update(
            {
                "auth_mode": "api_key",
                "api_key": clean,
                "model": (model or data.get("model") or DEFAULT_TERRA_MODEL).strip(),
                "skipped_popup": False,
                "signed_out": False,
                "updated_at": round(time.time(), 1),
            }
        )
        self.save(data)
        return {"ok": True, **self.status()}

    def adopt_codex_session(self, *, model: str = "") -> dict[str, Any]:
        codex = self.read_codex_session()
        if not codex:
            return {"ok": False, "error": "No active Codex ChatGPT sign-in found"}
        data = self.load()
        data.update(
            {
                "auth_mode": "codex",
                "email": codex["email"],
                "name": codex["name"],
                "model": (model or data.get("model") or DEFAULT_TERRA_MODEL).strip(),
                "skipped_popup": False,
                "signed_out": False,
                "updated_at": round(time.time(), 1),
            }
        )
        self.save(data)
        return {"ok": True, **self.status()}

    def set_model(self, model: str) -> None:
        clean = str(model or "").strip()
        if not clean:
            return
        data = self.load()
        data["model"] = clean
        self.save(data)

    def sign_out(self) -> None:
        data = self.load()
        self.save(
            {
                "auth_mode": "",
                "model": str(data.get("model") or DEFAULT_TERRA_MODEL),
                "skipped_popup": True,
                "signed_out": True,
                "updated_at": round(time.time(), 1),
            }
        )

    def _discover_oidc(self, client: httpx.Client) -> dict[str, str]:
        endpoints = {
            "authorization_endpoint": OPENAI_AUTHORIZE_URL,
            "token_endpoint": OPENAI_TOKEN_URL,
            "registration_endpoint": "",
        }
        try:
            resp = client.get(OPENAI_DISCOVERY_URL)
            if resp.status_code == 200:
                doc = resp.json()
                for key in ("authorization_endpoint", "token_endpoint", "registration_endpoint"):
                    if isinstance(doc.get(key), str) and doc[key].startswith("https://"):
                        endpoints[key] = doc[key]
        except Exception:
            pass
        return endpoints

    def _register_dynamic_client(
        self,
        client: httpx.Client,
        registration_endpoint: str,
        redirect_uri: str,
    ) -> str:
        if not registration_endpoint:
            return ""
        payload = {
            "client_name": "Skydive 2.0",
            "application_type": "native",
            "redirect_uris": [redirect_uri],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        }
        try:
            resp = client.post(
                registration_endpoint,
                json=payload,
                headers={"Accept": "application/json"},
            )
            if resp.status_code in (200, 201):
                body = resp.json()
                cid = str(body.get("client_id") or "").strip()
                if cid:
                    return cid
        except Exception as exc:
            LOG.debug("Dynamic client registration skipped (%s)", type(exc).__name__)
        return ""

    def sign_in_interactive_sync(
        self,
        *,
        client_id: str = "",
        model: str = "",
        timeout_sec: float = 180.0,
        open_browser: bool = True,
    ) -> dict[str, Any]:
        """Run official browser-based 'Sign in with ChatGPT' OAuth 2.0 PKCE flow (or official `codex login`)."""
        chosen_model = (model or self.selected_model() or DEFAULT_TERRA_MODEL).strip()
        stored = self.load()
        configured_cid = (
            client_id.strip()
            or os.environ.get("OPENAI_OAUTH_CLIENT_ID", "").strip()
            or str(stored.get("client_id") or "").strip()
        )

        # Start ephemeral loopback redirect receiver on 127.0.0.1
        result_box: dict[str, Any] = {}
        done_evt = threading.Event()
        expected_state = secrets.token_urlsafe(24)

        class _CallbackHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                if parsed.path != "/auth/callback":
                    self.send_response(404)
                    self.end_headers()
                    return
                qs = parse_qs(parsed.query)
                result_box["state"] = (qs.get("state") or [""])[0]
                result_box["code"] = (qs.get("code") or [""])[0]
                result_box["error"] = (qs.get("error") or [""])[0]
                result_box["error_description"] = (qs.get("error_description") or [""])[0]
                ok = bool(result_box["code"]) and result_box["state"] == expected_state and not result_box["error"]
                html = (
                    "<!doctype html><html><body style='font-family:system-ui;background:#0f172a;color:#f8fafc;"
                    "display:flex;align-items:center;justify-content:center;height:100vh;margin:0'>"
                    "<div style='text-align:center;padding:32px;border:1px solid #38bdf8;border-radius:16px;"
                    "background:#111827'><h2>"
                    + ("Signed in to Skydive 2.0" if ok else "Sign-in did not complete")
                    + "</h2><p style='color:#94a3b8'>"
                    + (
                        "GPT-6.1 Terra is ready. You can close this browser tab and return to Skydive."
                        if ok
                        else (result_box["error_description"] or result_box["error"] or "Please try again.")
                    )
                    + "</p></div></body></html>"
                ).encode("utf-8")
                self.send_response(200 if ok else 400)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                done_evt.set()

        server = HTTPServer(("127.0.0.1", 0), _CallbackHandler)
        port = server.server_address[1]
        redirect_uri = f"http://127.0.0.1:{port}/auth/callback"
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()

        try:
            with httpx.Client(timeout=15.0) as client:
                endpoints = self._discover_oidc(client)
                effective_cid = configured_cid or self._register_dynamic_client(
                    client, endpoints["registration_endpoint"], redirect_uri
                )
                if not effective_cid:
                    # Strictly manual fresh browser login via official `codex login` CLI when installed
                    codex_bin = shutil.which("codex")
                    if codex_bin:
                        proc = subprocess.run(
                            [codex_bin, "login"],
                            check=False,
                            timeout=timeout_sec,
                        )
                        if proc.returncode == 0:
                            adopted = self.adopt_codex_session(model=chosen_model)
                            if adopted.get("ok"):
                                return adopted
                    return {
                        "ok": False,
                        "error": (
                            "No OpenAI OAuth client_id registered yet. Install OpenAI's official `codex` CLI "
                            "(`npm i -g @openai/codex`) for browser ChatGPT sign-in, click 'Use Existing Codex Login' "
                            "if shown, or enter an OpenAI OAuth Client ID (`oaiapp_...`) or API key below."
                        ),
                    }

                verifier, challenge = generate_pkce_pair()
                auth_url = build_authorize_url(
                    client_id=effective_cid,
                    redirect_uri=redirect_uri,
                    state=expected_state,
                    code_challenge=challenge,
                    authorize_endpoint=endpoints["authorization_endpoint"],
                )
                if open_browser:
                    if not webbrowser.open(auth_url):
                        with suppress(Exception):
                            subprocess.Popen(
                                ["xdg-open", auth_url],
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                            )

                if not done_evt.wait(timeout=timeout_sec):
                    return {"ok": False, "error": "Browser sign-in timed out. Please try again."}
                if result_box.get("error"):
                    return {
                        "ok": False,
                        "error": result_box.get("error_description") or result_box["error"],
                    }
                if result_box.get("state") != expected_state or not result_box.get("code"):
                    return {"ok": False, "error": "OAuth state mismatch; sign-in cancelled for safety."}

                token_resp = client.post(
                    endpoints["token_endpoint"],
                    data={
                        "grant_type": "authorization_code",
                        "code": result_box["code"],
                        "redirect_uri": redirect_uri,
                        "client_id": effective_cid,
                        "code_verifier": verifier,
                    },
                    headers={"Accept": "application/json"},
                )
                if token_resp.status_code != 200:
                    return {
                        "ok": False,
                        "error": f"Token exchange failed (HTTP {token_resp.status_code}).",
                    }
                body = token_resp.json()
                access_token = str(body.get("access_token") or "").strip()
                if not access_token:
                    return {"ok": False, "error": "No access token returned by OpenAI."}
                id_token = str(body.get("id_token") or "").strip()
                claims = decode_jwt_claims(id_token) or decode_jwt_claims(access_token)
                expires_in = float(body.get("expires_in") or 3600.0)
                record = {
                    "auth_mode": "chatgpt_oauth",
                    "access_token": access_token,
                    "refresh_token": str(body.get("refresh_token") or "").strip(),
                    "id_token": id_token,
                    "expires_at": round(time.time() + expires_in, 1),
                    "email": str(claims.get("email") or ""),
                    "name": str(claims.get("name") or ""),
                    "account_id": str(claims.get("sub") or ""),
                    "client_id": effective_cid,
                    "token_endpoint": endpoints["token_endpoint"],
                    "model": chosen_model,
                    "skipped_popup": False,
                    "signed_out": False,
                    "updated_at": round(time.time(), 1),
                }
                self.save(record)
                return {"ok": True, **self.status()}
        except Exception as exc:
            return {"ok": False, "error": f"Sign-in failed ({type(exc).__name__})"}
        finally:
            server.shutdown()
            server.server_close()


async def show_signin_popup(*, timeout_sec: float = 240.0) -> dict[str, Any]:
    """Launch the isolated native GTK4 'Sign in with ChatGPT' popup window on Wayland."""
    env = {
        k: os.environ[k]
        for k in (
            "HOME",
            "PATH",
            "LANG",
            "USER",
            "DISPLAY",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "XDG_RUNTIME_DIR",
            "WAYLAND_DISPLAY",
            "DBUS_SESSION_BUS_ADDRESS",
            "OPENAI_OAUTH_CLIENT_ID",
            "OPENAI_TERRA_MODEL",
            "CODEX_HOME",
        )
        if k in os.environ
    }
    env.setdefault("GDK_BACKEND", "wayland")
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-B",
            _SCRIPT,
            "--popup",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        if proc.returncode not in (0, None) and err:
            LOG.warning("ChatGPT sign-in popup stderr: %s", err.decode("utf-8", errors="ignore").strip()[:240])
        line = (out or b"").decode("utf-8", errors="ignore").strip().splitlines()
        if line:
            with suppress(ValueError):
                parsed = json.loads(line[-1])
                if isinstance(parsed, dict):
                    return parsed
        return {"action": "closed", "signed_in": ChatGPTAuthManager().has_active_session()}
    except TimeoutError:
        with suppress(Exception):
            proc.kill()
        return {"action": "timeout", "signed_in": ChatGPTAuthManager().has_active_session()}
    except OSError as exc:
        LOG.warning("Could not open ChatGPT sign-in popup (%s)", type(exc).__name__)
        return {"action": "unavailable", "signed_in": ChatGPTAuthManager().has_active_session()}


def _run_gtk4_popup() -> None:
    """Native Fedora Wayland GTK4 frosted-glass 'Sign in with ChatGPT' popup."""
    import gi

    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    from gi.repository import Gdk, GLib, Gtk

    auth = ChatGPTAuthManager()
    st = auth.status()
    codex_info = auth.read_codex_session()
    result_payload: dict[str, Any] = {"action": "closed", "signed_in": st["signed_in"]}

    app = Gtk.Application(application_id="ai.skydive.signin")

    def on_activate(gtk_app: Gtk.Application) -> None:
        display = Gdk.Display.get_default()
        if display is not None:
            css = Gtk.CssProvider()
            css.load_from_string(
                """
                window.skydive-signin {
                    background: #0f172a;
                    color: #f8fafc;
                }
                .card {
                    background: rgba(15, 23, 42, 0.96);
                    border: 1px solid rgba(56, 189, 248, 0.42);
                    border-radius: 18px;
                    padding: 24px;
                }
                .title { font-size: 20px; font-weight: 700; color: #f8fafc; }
                .subtitle { font-size: 13px; color: #94a3b8; }
                .status-ok { color: #34d399; font-size: 13px; font-weight: 600; }
                .status-info { color: #7dd3fc; font-size: 12px; }
                .status-err { color: #f87171; font-size: 12px; }
                button.primary {
                    background: #10a37f;
                    color: #ffffff;
                    font-weight: 700;
                    border-radius: 10px;
                    padding: 10px 18px;
                }
                button.primary:hover { background: #0d8f6f; }
                button.secondary {
                    background: rgba(51, 65, 85, 0.85);
                    color: #e2e8f0;
                    border-radius: 10px;
                    padding: 8px 14px;
                }
                entry, passwordentry {
                    background: rgba(30, 41, 59, 0.9);
                    color: #f8fafc;
                    border: 1px solid rgba(148, 163, 184, 0.35);
                    border-radius: 8px;
                    padding: 6px 10px;
                }
                """
            )
            Gtk.StyleContext.add_provider_for_display(
                display, css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
            )

        win = Gtk.ApplicationWindow(application=gtk_app, title="Skydive 2.0 · Sign in with ChatGPT")
        win.add_css_class("skydive-signin")
        win.set_default_size(450, -1)
        win.set_resizable(False)

        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14)
        root.add_css_class("card")
        win.set_child(root)

        title = Gtk.Label(label="Sign in with ChatGPT", xalign=0)
        title.add_css_class("title")
        root.append(title)

        sub = Gtk.Label(
            label="Connect your ChatGPT account to power Skydive 2.0 with live GPT-6.1 Terra screen vision and voice.",
            xalign=0,
            wrap=True,
        )
        sub.add_css_class("subtitle")
        root.append(sub)

        status_lbl = Gtk.Label(xalign=0, wrap=True)
        if st["signed_in"]:
            who = st["email"] or st["name"] or st["auth_mode"]
            status_lbl.set_text(f"Signed in ({who}) · Active model: {st['model']}")
            status_lbl.add_css_class("status-ok")
        elif codex_info is not None:
            who = codex_info.get("email") or "existing account"
            status_lbl.set_text(f"Manual sign-in required. Found local ChatGPT/Codex session ({who}) — choose below.")
            status_lbl.add_css_class("status-info")
        else:
            status_lbl.set_text("Manual sign-in required. Choose your Terra model and sign in with ChatGPT.")
            status_lbl.add_css_class("status-info")
        root.append(status_lbl)

        # Model picker
        model_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        model_row.append(Gtk.Label(label="Model:", xalign=0))
        model_choices = list(AVAILABLE_TERRA_MODELS)
        cur_model = auth.selected_model()
        if cur_model not in model_choices:
            model_choices.insert(0, cur_model)
        model_dd = Gtk.DropDown.new_from_strings(model_choices)
        model_dd.set_selected(model_choices.index(cur_model))
        model_dd.set_hexpand(True)
        model_row.append(model_dd)
        root.append(model_row)

        def selected_model() -> str:
            idx = model_dd.get_selected()
            return model_choices[idx] if 0 <= idx < len(model_choices) else DEFAULT_TERRA_MODEL

        # Primary Sign in with ChatGPT button (strictly manual browser sign-in)
        btn_chatgpt = Gtk.Button(label="Sign in with ChatGPT in Browser (GPT-6.1 Terra)")
        btn_chatgpt.add_css_class("primary")
        root.append(btn_chatgpt)

        btn_codex: Gtk.Button | None = None
        if codex_info is not None:
            who_codex = codex_info.get("email") or "local session"
            btn_codex = Gtk.Button(label=f"Use Existing ChatGPT / Codex Login ({who_codex})")
            btn_codex.add_css_class("secondary")

            def on_use_codex(_btn) -> None:
                mdl = selected_model()
                res = auth.adopt_codex_session(model=mdl)
                if res.get("ok"):
                    result_payload.update(action="signed_in", signed_in=True, model=mdl)
                    win.close()
                else:
                    set_busy(False, str(res.get("error") or "Could not load Codex session."), "status-err")

            btn_codex.connect("clicked", on_use_codex)
            root.append(btn_codex)

        # Optional advanced credentials expander (OAuth Client ID or API Key)
        adv = Gtk.Expander(label="Advanced: OpenAI OAuth Client ID (oaiapp_...) or API Key")
        adv_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        adv_box.set_margin_top(6)
        cid_entry = Gtk.Entry()
        cid_entry.set_placeholder_text("Optional OAuth Client ID (oaiapp_...)")
        saved_cid = str(auth.load().get("client_id") or os.environ.get("OPENAI_OAUTH_CLIENT_ID") or "")
        if saved_cid:
            cid_entry.set_text(saved_cid)
        adv_box.append(cid_entry)

        key_entry = Gtk.PasswordEntry()
        key_entry.set_show_peek_icon(True)
        key_entry.set_property("placeholder-text", "Or paste OpenAI API key (sk-...)")
        adv_box.append(key_entry)

        btn_save_key = Gtk.Button(label="Use OpenAI API Key with Terra")
        btn_save_key.add_css_class("secondary")
        adv_box.append(btn_save_key)
        adv.set_child(adv_box)
        root.append(adv)

        # Footer action row
        footer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        btn_skip = Gtk.Button(label="Use Gemini / Groq instead")
        btn_skip.add_css_class("secondary")
        btn_skip.set_hexpand(True)
        footer.append(btn_skip)

        if st["signed_in"]:
            btn_signout = Gtk.Button(label="Sign out")
            btn_signout.add_css_class("secondary")

            def on_signout(_btn):
                auth.sign_out()
                result_payload.update(action="signed_out", signed_in=False)
                win.close()

            btn_signout.connect("clicked", on_signout)
            footer.append(btn_signout)
        root.append(footer)

        def set_busy(busy: bool, msg: str = "", css_cls: str = "status-info") -> None:
            btn_chatgpt.set_sensitive(not busy)
            if btn_codex is not None:
                btn_codex.set_sensitive(not busy)
            btn_save_key.set_sensitive(not busy)
            btn_skip.set_sensitive(not busy)
            if msg:
                for cls in ("status-ok", "status-info", "status-err"):
                    status_lbl.remove_css_class(cls)
                status_lbl.add_css_class(css_cls)
                status_lbl.set_text(msg)

        def on_chatgpt_click(_btn) -> None:
            mdl = selected_model()
            cid = cid_entry.get_text().strip()
            set_busy(True, "Opening ChatGPT sign-in in your browser...", "status-info")

            def worker() -> None:
                res = auth.sign_in_interactive_sync(client_id=cid, model=mdl)

                def finish() -> bool:
                    if res.get("ok"):
                        result_payload.update(action="signed_in", signed_in=True, model=mdl)
                        win.close()
                    else:
                        adv.set_expanded(True)
                        set_busy(False, str(res.get("error") or "Sign-in failed."), "status-err")
                    return GLib.SOURCE_REMOVE

                GLib.idle_add(finish)

            threading.Thread(target=worker, daemon=True).start()

        def on_save_key(_btn) -> None:
            raw_key = key_entry.get_text().strip()
            mdl = selected_model()
            res = auth.save_api_key(raw_key, model=mdl)
            if res.get("ok"):
                result_payload.update(action="signed_in", signed_in=True, model=mdl)
                win.close()
            else:
                set_busy(False, str(res.get("error") or "Enter a valid OpenAI API key."), "status-err")

        def on_skip(_btn) -> None:
            auth.set_model(selected_model())
            if not auth.has_active_session():
                auth.set_popup_dismissed(True)
            result_payload.update(action="skipped", signed_in=auth.has_active_session())
            win.close()

        btn_chatgpt.connect("clicked", on_chatgpt_click)
        btn_save_key.connect("clicked", on_save_key)
        btn_skip.connect("clicked", on_skip)
        win.present()

    app.connect("activate", on_activate)
    app.run([])
    print(json.dumps(result_payload), flush=True)


if __name__ == "__main__":
    if "--popup" in sys.argv:
        _run_gtk4_popup()
    elif "--signin" in sys.argv:
        mgr = ChatGPTAuthManager()
        print(json.dumps(mgr.sign_in_interactive_sync()))
    elif "--status" in sys.argv:
        print(json.dumps(ChatGPTAuthManager().status()))
