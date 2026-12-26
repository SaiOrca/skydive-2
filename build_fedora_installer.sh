#!/usr/bin/env bash
set -euo pipefail

# Builds a single-file, zero-secret Fedora Linux installer for Skydive 2.0:
#   ~/Downloads/Skydive-2.0-Fedora-Installer.run
# Your friend simply runs:
#   bash Skydive-2.0-Fedora-Installer.run

VERSION="2.1.0"
HOME_BACKEND="${SKYDIVE_BACKEND_DIR:-$HOME/Projects/skydive-2/backend}"
OVERLAY_BIN="${SKYDIVE_OVERLAY_BIN:-$HOME/.local/bin/skydive-bin}"
ICON_SRC="${SKYDIVE_ICON_PATH:-$HOME/.local/share/icons/hicolor/256x256/apps/ai.skydive.overlay.png}"
OUT_DIR="${SKYDIVE_OUT_DIR:-$HOME/Downloads}"
OUT_FILE="$OUT_DIR/Skydive-${VERSION}-Fedora-Installer.run"

if [[ ! -x "$OVERLAY_BIN" ]]; then
  echo "[error] Overlay binary not found or not executable at: $OVERLAY_BIN" >&2
  exit 1
fi
if [[ ! -f "$HOME_BACKEND/main.py" || ! -f "$HOME_BACKEND/run_backend.sh" ]]; then
  echo "[error] Backend directory incomplete at: $HOME_BACKEND" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/payload/bin" "$STAGE/payload/backend" "$STAGE/payload/icons"

# 1. Copy compiled GPU overlay binary
cp -f "$OVERLAY_BIN" "$STAGE/payload/bin/skydive-bin"
chmod 755 "$STAGE/payload/bin/skydive-bin"

# 2. Copy icon if available
if [[ -f "$ICON_SRC" ]]; then
  cp -f "$ICON_SRC" "$STAGE/payload/icons/ai.skydive.overlay.png"
fi

# 3. Copy latest backend source cleanly (strictly excluding secrets, tokens, DBs, caches)
tar -C "$HOME_BACKEND" \
  --exclude='.env' \
  --exclude='chatgpt_auth.json' \
  --exclude='*.token' \
  --exclude='*.db' \
  --exclude='*.db-*' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache' \
  --exclude='.venv' \
  --exclude='.git' \
  -cf - . | tar -C "$STAGE/payload/backend" -xf -

chmod 755 "$STAGE/payload/backend/run_backend.sh" "$STAGE/payload/backend/main.py"

# 4. Write portable $HOME-based launcher (never hardcodes /home/sai)
cat > "$STAGE/payload/bin/skydive-launch" <<'LAUNCHER_EOF'
#!/usr/bin/env bash
set -euo pipefail

APP_BACKEND="${XDG_DATA_HOME:-$HOME/.local/share}/skydive-v2/app/backend"
DEV_BACKEND="$HOME/Projects/skydive-2/backend"

if [[ -f "$APP_BACKEND/run_backend.sh" ]]; then
  BACKEND_DIR="$APP_BACKEND"
elif [[ -f "$DEV_BACKEND/run_backend.sh" ]]; then
  BACKEND_DIR="$DEV_BACKEND"
else
  BACKEND_DIR=""
fi

for arg in "$@"; do
  case "$arg" in
    --check|--help|-h)
      if [[ -n "$BACKEND_DIR" ]]; then
        exec bash "$BACKEND_DIR/run_backend.sh" "$@"
      fi
      echo "[skydive] Backend not found in $APP_BACKEND" >&2
      exit 1
      ;;
  esac
done

OVERLAY_ONLY=0
BACKEND_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--overlay-only" ]]; then
    OVERLAY_ONLY=1
  else
    BACKEND_ARGS+=("$arg")
  fi
done

# Single-instance lock so duplicate overlays never spawn
exec 8>"${XDG_RUNTIME_DIR:-/tmp}/skydive-unified.lock"
if ! flock -n 8; then
  echo "[skydive] Skydive 2.0 is already running."
  exit 0
fi

export GDK_BACKEND="${GDK_BACKEND:-x11}"
export WEBKIT_DISABLE_COMPOSITING_MODE="${WEBKIT_DISABLE_COMPOSITING_MODE:-0}"

OVERLAY_BIN="$HOME/.local/bin/skydive-bin"
if [[ ! -x "$OVERLAY_BIN" ]]; then
  echo "[skydive] Overlay binary not found at $OVERLAY_BIN" >&2
  exit 1
fi

OVERLAY_PID=""
BACKEND_PID=""

cleanup() {
  if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill -TERM -- "-$BACKEND_PID" 2>/dev/null || kill -TERM "$BACKEND_PID" 2>/dev/null || true
    wait "$BACKEND_PID" 2>/dev/null || true
  fi
  if [[ -n "$OVERLAY_PID" ]] && kill -0 "$OVERLAY_PID" 2>/dev/null; then
    kill -TERM "$OVERLAY_PID" 2>/dev/null || true
    wait "$OVERLAY_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

"$OVERLAY_BIN" >/tmp/skydive-overlay.log 2>&1 &
OVERLAY_PID=$!

for _ in $(seq 1 40); do
  if ! kill -0 "$OVERLAY_PID" 2>/dev/null; then
    echo "[skydive] Overlay exited unexpectedly (see /tmp/skydive-overlay.log)" >&2
    exit 1
  fi
  if ss -tln 2>/dev/null | grep -q '127\.0\.0\.1:8765 '; then
    break
  fi
  sleep 0.15
done

if (( OVERLAY_ONLY == 0 )) && [[ -n "$BACKEND_DIR" ]]; then
  if (( ${#BACKEND_ARGS[@]} > 0 )); then
    setsid bash "$BACKEND_DIR/run_backend.sh" "${BACKEND_ARGS[@]}" >/tmp/skydive-backend.log 2>&1 &
  else
    setsid bash "$BACKEND_DIR/run_backend.sh" >/tmp/skydive-backend.log 2>&1 &
  fi
  BACKEND_PID=$!
fi

wait "$OVERLAY_PID"
LAUNCHER_EOF
chmod 755 "$STAGE/payload/bin/skydive-launch"

# 5. Pack compressed payload archive
tar -C "$STAGE/payload" -czf "$STAGE/payload.tar.gz" .

# 6. Write self-extracting Fedora installer header
cat > "$STAGE/installer_header.sh" <<'INSTALLER_EOF'
#!/usr/bin/env bash
set -euo pipefail

VERSION="2.1.0"

if (( EUID == 0 )); then
  echo "[skydive] Run this installer as your normal Fedora user (not root). It will ask for sudo only if Fedora packages need installing." >&2
  exit 1
fi

echo "============================================================"
echo "  Skydive ${VERSION} — Fedora Wayland Installer"
echo "============================================================"

# 1. Install missing Fedora runtime dependencies
REQUIRED_PKGS=(
  python3
  python3-gobject
  python3-dbus-next
  python3-pyatspi
  python3-pillow
  gtk3
  gtk4
  python3-cairo
  gstreamer1-plugins-base
  pipewire-gstreamer
  pipewire-utils
  portaudio
  libei
  libxkbcommon
  tesseract
  webkit2gtk4.1
)

if command -v rpm >/dev/null 2>&1 && command -v dnf >/dev/null 2>&1; then
  MISSING=()
  for pkg in "${REQUIRED_PKGS[@]}"; do
    if ! rpm -q "$pkg" >/dev/null 2>&1; then
      MISSING+=("$pkg")
    fi
  done
  if (( ${#MISSING[@]} > 0 )); then
    echo "[1/5] Installing missing Fedora dependencies: ${MISSING[*]}"
    sudo dnf install -y "${MISSING[@]}"
  else
    echo "[1/5] All Fedora system dependencies are already installed."
  fi
else
  echo "[1/5] Skipping dnf check (non-RPM system detected)."
fi

# 2. Extract Skydive 2.0 files into user space
echo "[2/5] Extracting Skydive ${VERSION}..."
TMP_EXTRACT="$(mktemp -d)"
trap 'rm -rf "$TMP_EXTRACT"' EXIT

PAYLOAD_LINE="$(awk '/^__SKYDIVE_PAYLOAD_BELOW__$/ {print NR + 1; exit 0;}' "$0")"
tail -n "+$PAYLOAD_LINE" "$0" | tar -xzf - -C "$TMP_EXTRACT"

BIN_DIR="$HOME/.local/bin"
DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/skydive-v2"
APP_BACKEND="$DATA_DIR/app/backend"
ICON_DIR="$HOME/.local/share/icons/hicolor/256x256/apps"
DESKTOP_DIR="$HOME/.local/share/applications"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/skydive-2"

mkdir -p "$BIN_DIR" "$APP_BACKEND" "$ICON_DIR" "$DESKTOP_DIR" "$CONFIG_DIR"
chmod 700 "$DATA_DIR" "$CONFIG_DIR"

# Stop any running Skydive instance cleanly so upgrading never hits "Text file busy"
pkill -f skydive-bin 2>/dev/null || true
sleep 0.2

cp -f "$TMP_EXTRACT/bin/skydive-bin" "$BIN_DIR/skydive-bin"
cp -f "$TMP_EXTRACT/bin/skydive-launch" "$BIN_DIR/skydive-launch"
chmod 755 "$BIN_DIR/skydive-bin" "$BIN_DIR/skydive-launch"

rm -rf "$APP_BACKEND"
mkdir -p "$APP_BACKEND"
cp -a "$TMP_EXTRACT/backend/." "$APP_BACKEND/"
chmod 755 "$APP_BACKEND/run_backend.sh" "$APP_BACKEND/main.py"

ICON_PATH="$ICON_DIR/ai.skydive.overlay.png"
if [[ -f "$TMP_EXTRACT/icons/ai.skydive.overlay.png" ]]; then
  cp -f "$TMP_EXTRACT/icons/ai.skydive.overlay.png" "$ICON_PATH"
fi

# 3. Install desktop launcher entry & uninstaller
echo "[3/5] Installing app launcher & GNOME Ctrl+Space shortcut..."
cat > "$DESKTOP_DIR/ai.skydive.overlay.desktop" <<EOF
[Desktop Entry]
Name=Skydive 2.0
GenericName=AI Desktop Overlay
Comment=GPU-accelerated transparent AI desktop overlay
TryExec=${BIN_DIR}/skydive-launch
Exec=${BIN_DIR}/skydive-launch
Icon=${ICON_PATH}
Terminal=false
Type=Application
Categories=Utility;
Keywords=skydive;overlay;ai;
StartupNotify=false
EOF

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$DESKTOP_DIR" >/dev/null 2>&1 || true
fi

# Register Ctrl+Space GNOME custom shortcut cleanly (preserving existing custom bindings)
if command -v gsettings >/dev/null 2>&1 && [[ "${XDG_CURRENT_DESKTOP:-}" == *GNOME* ]]; then
  python3 - "$BIN_DIR/skydive-launch" <<'PY' || true
import ast, subprocess, sys

cmd = sys.argv[1]
schema = "org.gnome.settings-daemon.plugins.media-keys"
key = "custom-keybindings"
slot = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/skydive-2/"
raw = subprocess.check_output(["gsettings", "get", schema, key], text=True).strip()
if raw.startswith("@as "):
    raw = raw[4:]
try:
    existing = list(ast.literal_eval(raw))
except Exception:
    existing = []
if slot not in existing:
    existing.append(slot)
    subprocess.check_call(["gsettings", "set", schema, key, repr(existing)])
sub = f"{schema}.custom-keybinding:{slot}"
subprocess.check_call(["gsettings", "set", sub, "name", "Skydive 2.0"])
subprocess.check_call(["gsettings", "set", sub, "command", cmd])
subprocess.check_call(["gsettings", "set", sub, "binding", "<Control>space"])
PY
fi

# Write clean uninstaller
cat > "$BIN_DIR/skydive-uninstall" <<'UNINST_EOF'
#!/usr/bin/env bash
set -euo pipefail
pkill -f skydive-bin 2>/dev/null || true
rm -f "$HOME/.local/bin/skydive-bin" "$HOME/.local/bin/skydive-launch" "$HOME/.local/bin/skydive-uninstall"
rm -f "$HOME/.local/share/applications/ai.skydive.overlay.desktop"
rm -f "$HOME/.local/share/icons/hicolor/256x256/apps/ai.skydive.overlay.png"
rm -rf "${XDG_DATA_HOME:-$HOME/.local/share}/skydive-v2/app" "${XDG_DATA_HOME:-$HOME/.local/share}/skydive-v2/gemini-live-venv"
echo "Skydive 2.0 uninstalled. (Your API keys in ~/.config/skydive-2/env were kept; delete that folder if desired.)"
UNINST_EOF
chmod 755 "$BIN_DIR/skydive-uninstall"

# 4. Set up Python venv & install dependencies
echo "[4/5] Setting up Python virtual environment..."
VENV_DIR="$DATA_DIR/gemini-live-venv"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  /usr/bin/python3 -m venv --system-site-packages "$VENV_DIR"
fi
PY="$VENV_DIR/bin/python"
mapfile -t DEPS < <(/usr/bin/python3 -c 'import sys, tomllib; print(*tomllib.load(open(sys.argv[1],"rb"))["project"]["dependencies"], sep="\n")' "$APP_BACKEND/pyproject.toml")
"$PY" -m pip install --disable-pip-version-check --upgrade "${DEPS[@]}"

# 5. Configure user API keys cleanly (never bundled from the builder)
ENV_FILE="$CONFIG_DIR/env"
echo "[5/5] Configuring API keys..."
if [[ ! -f "$ENV_FILE" ]]; then
  GEMINI_KEY=""
  GROQ_KEY=""
  OPENROUTER_KEY=""
  if [[ -t 0 ]]; then
    echo ""
    echo "Optional: press Enter to skip API keys and sign in directly with your ChatGPT account"
    echo "in the Skydive startup popup (GPT-6.1 Terra), or enter optional free keys below:"
    read -r -p "  GEMINI_API_KEY (required for voice & screen AI): " GEMINI_KEY || true
    read -r -p "  GROQ_API_KEY (optional free fast reflex brain):  " GROQ_KEY || true
    read -r -p "  OPENROUTER_API_KEY (optional free backup):       " OPENROUTER_KEY || true
  fi
  umask 077
  {
    echo "# Skydive 2.0 API Configuration (strictly private, chmod 600)"
    echo "GEMINI_API_KEY=\"${GEMINI_KEY}\""
    echo "GROQ_API_KEY=\"${GROQ_KEY}\""
    echo "GROQ_VISION_MODEL=\"qwen/qwen3.8-27b\""
    echo "OPENROUTER_API_KEY=\"${OPENROUTER_KEY}\""
    echo "OPENROUTER_MODEL=\"openrouter/free\""
  } > "$ENV_FILE"
  chmod 600 "$ENV_FILE"
else
  echo "  Keeping existing $ENV_FILE"
fi

echo ""
echo "Running self-check..."
"$BIN_DIR/skydive-launch" --check || true
echo ""
echo "============================================================"
echo "  Skydive ${VERSION} installed!"
echo "  Launch: Press Ctrl+Space, open 'Skydive 2.0' in Apps, or run:"
echo "          ~/.local/bin/skydive-launch"
echo "  Keys:   Edit ~/.config/skydive-2/env anytime"
echo "  Remove: ~/.local/bin/skydive-uninstall"
echo "============================================================"
exit 0
__SKYDIVE_PAYLOAD_BELOW__
INSTALLER_EOF

cat "$STAGE/installer_header.sh" "$STAGE/payload.tar.gz" > "$OUT_FILE"
chmod 755 "$OUT_FILE"

SIZE_HUMAN="$(du -h "$OUT_FILE" | cut -f1)"
echo "Built single-file Fedora installer:"
echo "  $OUT_FILE ($SIZE_HUMAN)"
echo ""
echo "Send that single file to your friend. On Fedora, they run:"
echo "  bash $(basename "$OUT_FILE")"
