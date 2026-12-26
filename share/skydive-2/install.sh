#!/usr/bin/env bash
set -euo pipefail

# Skydive 2.0 Installer (Linux Wayland / GNOME)
# Installs the standalone overlay, Gemini Live backend, desktop icon, and Super-key launcher.

if (( EUID == 0 )); then
  echo "Please run this installer as your normal desktop user (not root)." >&2
  exit 1
fi

SRC_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="$HOME/.local/bin"
DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/skydive-2"
ICON_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/256x256/apps"
APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
CFG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/skydive-2"
ENV_FILE="$CFG_DIR/env"

echo "=========================================="
echo "  Installing Skydive 2.0 (Linux Wayland)"
echo "=========================================="
echo

# 1. Check required Linux runtime packages
check_deps() {
  python3 - <<'PY' 2>/dev/null
import ctypes, sys
assert sys.version_info >= (3, 12), "Python 3.12+ required"
import gi, pyatspi, PIL
for ns, ver in (("Gdk", "3.0"), ("Gst", "1.0"), ("GstVideo", "1.0")):
    gi.require_version(ns, ver)
for lib in ("libei.so.1", "libxkbcommon.so.0", "libportaudio.so.2"):
    ctypes.CDLL(lib)
PY
}

if ! check_deps; then
  echo "[1/4] Some system libraries are missing."
  if command -v dnf >/dev/null 2>&1; then
    echo "Installing Fedora dependencies via dnf (may prompt for sudo password)..."
    sudo dnf install -y \
      python3-gobject python3-dbus-next python3-pyatspi python3-pillow \
      gtk3 gstreamer1-plugins-base pipewire-gstreamer pipewire-utils \
      portaudio libei libxkbcommon
  elif command -v apt-get >/dev/null 2>&1; then
    echo "Installing Debian/Ubuntu dependencies via apt..."
    sudo apt-get update
    sudo apt-get install -y \
      python3-venv python3-gi python3-pyatspi python3-pil \
      libgtk-3-0 gstreamer1.0-plugins-base gstreamer1.0-pipewire \
      libportaudio2 libei1 libxkbcommon0 gir1.2-gtk-3.0 gir1.2-gst-plugins-base-1.0
  elif command -v pacman >/dev/null 2>&1; then
    echo "Installing Arch dependencies via pacman..."
    sudo pacman -S --needed --noconfirm \
      python-gobject python-dbus-next python-atspi python-pillow \
      gtk3 gst-plugins-base gst-plugin-pipewire portaudio libei libxkbcommon
  else
    echo "Please install Python 3.12+, PyGObject, dbus-next, pyatspi, Pillow, GTK3, GStreamer PipeWire, PortAudio, libei, and libxkbcommon." >&2
  fi
else
  echo "[1/4] System dependencies OK."
fi

# 2. Install binary, launcher, backend, icon, and Super-key desktop entry
echo "[2/4] Copying Skydive 2.0 files to $HOME/.local ..."
mkdir -p "$BIN_DIR" "$DATA_DIR/backend" "$ICON_DIR" "$APP_DIR" "$CFG_DIR"
chmod 700 "$CFG_DIR"

install -m 755 "$SRC_DIR/skydive-bin" "$BIN_DIR/skydive-bin"
install -m 755 "$SRC_DIR/skydive-launch" "$BIN_DIR/skydive-launch"
install -m 644 "$SRC_DIR/ai.skydive.overlay.png" "$ICON_DIR/ai.skydive.overlay.png"

rm -rf "$DATA_DIR/backend"
mkdir -p "$DATA_DIR/backend"
cp -a "$SRC_DIR/backend/." "$DATA_DIR/backend/"
chmod 755 "$DATA_DIR/backend/run_backend.sh" "$DATA_DIR/backend/main.py"

cat > "$APP_DIR/ai.skydive.overlay.desktop" <<EOF
[Desktop Entry]
Name=Skydive 2.0
GenericName=AI Desktop Overlay
Comment=GPU-accelerated visual AI desktop co-pilot
TryExec=$BIN_DIR/skydive-launch
Exec=$BIN_DIR/skydive-launch
Icon=$ICON_DIR/ai.skydive.overlay.png
Terminal=false
Type=Application
Categories=Utility;
Keywords=skydive;overlay;ai;gemini;
StartupNotify=false
EOF

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APP_DIR" 2>/dev/null || true
fi

# 3. Configure friend's own Gemini API key (Google AI Studio)
echo
echo "[3/4] Gemini API Key Setup"
echo "  Get a FREE key in 30 seconds at: https://aistudio.google.com/apikey"

existing_key=""
if [[ -f "$ENV_FILE" ]]; then
  existing_key="$(grep -E '^GEMINI_API_KEY=' "$ENV_FILE" | head -n1 | cut -d= -f2- || true)"
fi

if [[ -n "${GEMINI_API_KEY:-}" ]]; then
  api_key="$GEMINI_API_KEY"
elif [[ -t 0 ]]; then
  if [[ -n "$existing_key" ]]; then
    read -r -p "  Enter your GEMINI_API_KEY (or press Enter to keep existing): " api_key || true
    api_key="${api_key:-$existing_key}"
  else
    read -r -p "  Paste your GEMINI_API_KEY from Google AI Studio (or press Enter to add later): " api_key || true
  fi
else
  api_key="$existing_key"
fi

if [[ -n "$api_key" ]]; then
  (
    umask 077
    printf 'GEMINI_API_KEY=%s\n' "$api_key" > "$ENV_FILE"
    chmod 600 "$ENV_FILE"
  )
  echo "  Saved key securely to $ENV_FILE (chmod 600)."
else
  echo "  Skipped for now. Later run:"
  echo "    mkdir -p ~/.config/skydive-2 && printf 'GEMINI_API_KEY=YOUR_KEY\n' > ~/.config/skydive-2/env && chmod 600 ~/.config/skydive-2/env"
fi

# 4. Set up Python environment & run self-check
echo
echo "[4/4] Setting up Python backend environment..."
VENV_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/skydive-v2/gemini-live-venv"
mkdir -p "$(dirname "$VENV_DIR")"
chmod 700 "$(dirname "$VENV_DIR")"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  python3 -m venv --system-site-packages "$VENV_DIR"
fi
"$VENV_DIR/bin/python" -m pip install --disable-pip-version-check --upgrade \
  "google-genai>=3.2.0" "websockets>=15.0" "sounddevice>=0.5.0" "numpy>=2.0" "dbus-next>=0.2.3"

echo
"$BIN_DIR/skydive-launch" --check || true

echo
echo "=========================================="
echo "  Skydive 2.0 Installed!"
echo "=========================================="
echo "  Launch via:  Super key -> search 'Skydive 2.0'"
echo "  Or terminal: $BIN_DIR/skydive-launch"
echo "  Note: First launch will ask for Wayland ScreenCast + RemoteDesktop permission."
echo "        Tick 'Remember' so you only approve it once."
echo
