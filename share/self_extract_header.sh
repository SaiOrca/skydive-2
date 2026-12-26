#!/usr/bin/env bash
set -euo pipefail

# Self-extracting Skydive 2.0 Linux Wayland Installer
# Usage: bash skydive-2-linux-installer.sh

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/skydive-install.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

ARCHIVE_LINE="$(awk '/^__SKYDIVE_ARCHIVE_BELOW__$/ {print NR + 1; exit 0;}' "$0")"
if [[ -z "$ARCHIVE_LINE" ]]; then
  echo "Corrupted installer archive." >&2
  exit 1
fi

echo "Extracting Skydive 2.0 package..."
tail -n +"$ARCHIVE_LINE" "$0" | tar -xz -C "$TMP_DIR"
bash "$TMP_DIR/skydive-2/install.sh" "$@"
exit 0

__SKYDIVE_ARCHIVE_BELOW__
