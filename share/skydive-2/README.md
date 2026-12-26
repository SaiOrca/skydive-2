# Skydive 2.0 (Linux Wayland Edition)

GPU-accelerated transparent AI desktop co-pilot powered by Gemini Live API (`gemini-4-live`) for Fedora / GNOME Wayland.

## Quick Install (1 Command)

If you received the single installer file:
```bash
bash skydive-2-linux-installer.sh
```

Or if you extracted `skydive-2-linux.tar.gz`:
```bash
cd skydive-2
bash install.sh
```

During install, paste your **free Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey). It is stored privately on your machine at `~/.config/skydive-2/env` (`chmod 600`).

## Launch

- Press **Super** and search **Skydive 2.0**, or run `~/.local/bin/skydive-launch`.
- On first launch, approve GNOME's screen share & remote control prompt (check **Remember** so it stays automatic).

## Controls & Pill Commands

- **Voice:** Just talk naturally — Skydive acts silently and shows status in the top pill or answers on screen.
- **`Ctrl+Space`:** Open the top command input capsule.
- **`Esc Esc` or `■` button:** Instant emergency stop.
- **`×` button:** Close Skydive.
- **Slash commands in the pill:** `/voice` (toggle mic), `/clear` (erase drawings/messages), `/think minimal|low|med|high` (adjust reasoning depth), `/lessons` (view saved lesson count), `/forget` (clear learned lessons).

## Uninstall

```bash
rm -rf ~/.local/bin/skydive-bin ~/.local/bin/skydive-launch \
  ~/.local/share/skydive-2 ~/.local/share/skydive-v2 \
  ~/.local/share/applications/ai.skydive.overlay.desktop \
  ~/.local/share/icons/hicolor/256x256/apps/ai.skydive.overlay.png \
  ~/.config/skydive-2
```
