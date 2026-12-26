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

# Load GEMINI_API_KEY from user config or local .env when launched from Super key
for env_file in "${XDG_CONFIG_HOME:-$HOME/.config}/skydive-2/env" "$SCRIPT_DIR/.env"; do
  if [[ -z "${GEMINI_API_KEY:-}" && -f "$env_file" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$env_file"
    set +a
  fi
done

DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/skydive-v2"
mkdir -p "$DATA_DIR"
chmod 700 "$DATA_DIR"

SYSTEM_PY="$(command -v python3)"
"$SYSTEM_PY" - <<'PY'
import ctypes
import sys

if sys.version_info < (3, 12):
    raise SystemExit("Python 3.12+ required")

try:
    import gi, pyatspi, PIL
    for ns, version in (("Gdk", "3.0"), ("Gst", "1.0"), ("GstVideo", "1.0")):
        gi.require_version(ns, version)
    for lib in ("libei.so.1", "libxkbcommon.so.0", "libportaudio.so.2"):
        ctypes.CDLL(lib)
except (ImportError, ValueError, OSError) as exc:
    raise SystemExit(
        f"Missing Linux system dependency: {exc}\n"
        "Fedora: sudo dnf install python3-gobject python3-dbus-next python3-pyatspi python3-pillow "
        "gtk3 gstreamer1-plugins-base pipewire-gstreamer pipewire-utils portaudio libei libxkbcommon\n"
        "Ubuntu/Debian: sudo apt install python3-venv python3-gi python3-pyatspi python3-pil "
        "libgtk-3-0 gstreamer1.0-plugins-base gstreamer1.0-pipewire libportaudio2 libei1 libxkbcommon0"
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

VENV_DIR="$DATA_DIR/gemini-live-venv"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  "$SYSTEM_PY" -m venv --system-site-packages "$VENV_DIR"
fi

PY="$VENV_DIR/bin/python"
if ! "$PY" -c 'import google.genai, websockets, sounddevice, numpy, dbus_next' 2>/dev/null; then
  mapfile -t deps < <("$SYSTEM_PY" -c 'import tomllib; print(*tomllib.load(open("pyproject.toml","rb"))["project"]["dependencies"], sep="\n")')
  "$PY" -m pip install --disable-pip-version-check --upgrade "${deps[@]}" "dbus-next>=0.2.3"
fi

exec "$PY" -B -u "$SCRIPT_DIR/main.py" "$@"
