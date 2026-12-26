#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$SCRIPT_DIR"

if (( EUID == 0 )); then
  echo "Launch from your Wayland user session (not root)." >&2
  exit 1
fi

export PYTHONDONTWRITEBYTECODE=1

# Load GEMINI_API_KEY, GROQ_API_KEY, and optional free provider keys from user config or local .env
for env_file in "${XDG_CONFIG_HOME:-$HOME/.config}/skydive-2/env" "$SCRIPT_DIR/.env"; do
  if [[ -f "$env_file" ]]; then
    while IFS='=' read -r k v; do
      [[ -z "$k" || "$k" == \#* ]] && continue
      k="${k#export }"
      k="${k// /}"
      if [[ -z "${!k:-}" ]]; then
        v="${v%\"}"
        v="${v#\"}"
        v="${v%\'}"
        v="${v#\'}"
        export "$k=$v"
      fi
    done < "$env_file"
  fi
done

DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/skydive-v2"
mkdir -p "$DATA_DIR"
chmod 700 "$DATA_DIR"

SYSTEM_PY="/usr/bin/python3"
"$SYSTEM_PY" - <<'PY'
import ctypes
import sys

if sys.version_info < (3, 12):
    raise SystemExit("Python 3.12+ required")

try:
    import gi, dbus_next, pyatspi, PIL, cairo
    gi.require_foreign("cairo")
    if "4.0" not in gi.Repository.get_default().enumerate_versions("Gtk"):
        raise ImportError("GTK4 missing")
    for ns, version in (("Gdk", "3.0"), ("Gst", "1.0"), ("GstVideo", "1.0")):
        gi.require_version(ns, version)
    for lib in ("libei.so.1", "libxkbcommon.so.0", "libportaudio.so.2"):
        ctypes.CDLL(lib)
except (ImportError, ValueError, OSError) as exc:
    raise SystemExit(
        f"Missing Fedora system dependency: {exc}\n"
        "Install with:\n"
        "  sudo dnf install python3-gobject python3-dbus-next python3-pyatspi python3-pillow "
        "gtk3 gtk4 python3-cairo gstreamer1-plugins-base pipewire-gstreamer pipewire-utils portaudio libei libxkbcommon"
    )
PY

case " $* " in
  *" --check "*|*" --help "*|*" -h "*) ;;
  *)
    exec 9>"$DATA_DIR/gemini-live.lock"
    if ! flock -n 9; then
      echo "Skydive Gemini Live backend is already running." >&2
      exit 1
    fi
    ;;
esac

# Keep the venv on native Linux storage (never on NTFS noexec mounts)
VENV_DIR="$DATA_DIR/gemini-live-venv"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  "$SYSTEM_PY" -m venv --system-site-packages "$VENV_DIR"
fi

PY="$VENV_DIR/bin/python"
if ! "$PY" -c 'import google.genai, websockets, sounddevice, numpy, httpx' 2>/dev/null; then
  mapfile -t deps < <("$SYSTEM_PY" -c 'import tomllib; print(*tomllib.load(open("pyproject.toml","rb"))["project"]["dependencies"], sep="\n")')
  "$PY" -m pip install --disable-pip-version-check --upgrade "${deps[@]}"
fi

exec "$PY" -B -u "$SCRIPT_DIR/main.py" "$@"
