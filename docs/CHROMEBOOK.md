# VoiceTrain on Chromebook (ChromeOS) & Windows

## Deliverables in `dist/`

| File | Target Platform | Description |
| --- | --- | --- |
| `dist/VoiceTrain.exe` | Windows 10 / 11 (x64) | Standalone single-file Windows executable with embedded icon |
| `dist/voicetrain_1.0.0_all.deb` | Chromebook (ChromeOS Linux, Intel/AMD & ARM64) | Native Debian installer with desktop icon & ChromeOS launcher integration |
| `dist/VoiceTrain-Chromebook.tar.gz` | Chromebook / Debian / Ubuntu Linux | Portable archive with `install-chromebook.sh` and `run-voicetrain.sh` |

---

## Installing & Running on a Chromebook

### 1. Enable Linux (Crostini) & Microphone Access
1. Open ChromeOS **Settings**.
2. Go to **Advanced → Developers** (or **About ChromeOS → Developers**).
3. Turn on **Linux development environment**.
4. In the same **Linux development environment** settings page, turn ON **Allow Linux to access your microphone**.

### 2. Install `voicetrain_1.0.0_all.deb` (Recommended)
1. Copy `dist/voicetrain_1.0.0_all.deb` to your Chromebook **My files / Downloads** folder.
2. Double-click `voicetrain_1.0.0_all.deb` in the ChromeOS **Files** app and click **Install with Linux**.
   - Alternatively, in the Chromebook Linux Terminal:
     ```bash
     sudo apt update
     sudo apt install ./voicetrain_1.0.0_all.deb
     ```
3. Open the ChromeOS App Launcher and click **VoiceTrain** (or run `voicetrain` in Terminal).

> **Note:** On first install, `voicetrain_1.0.0_all.deb` uses system Debian packages (`python3-pyqt5`, `python3-pyaudio`, `python3-numpy`, `python3-scipy`, `python3-matplotlib`, `python3-soundfile`) and installs `librosa` (plus `praat-parselmouth` when available for your CPU architecture) inside `/opt/voicetrain/venv`. Data and recordings are saved in `~/.local/share/VoiceTrain/audio/`.

### 3. Alternative: Portable `.tar.gz` Install
```bash
tar -xzf VoiceTrain-Chromebook.tar.gz
cd VoiceTrain-Chromebook
./install-chromebook.sh
```

### 4. Chromebook Audio & Display Tips
- **No microphone input detected**: Verify **Allow Linux to access your microphone** is enabled in ChromeOS Settings, then run:
  ```bash
  pulseaudio --start
  voicetrain --diagnostic-smoke ~/voicetrain-smoke.json
  ```
- **Selecting input/output levels**: Install `pavucontrol` (`sudo apt install pavucontrol`) to inspect PulseAudio levels in the Crostini container.
- **Display scaling**: VoiceTrain automatically selects `QT_QPA_PLATFORM=xcb` and Qt HiDPI scaling under ChromeOS Sommelier, and includes a `1366 × 768 (Chromebook / Laptop)` preset in **View → Window Resolution**.

---

## Building Standalone Native Linux ELF Binaries (Optional)
PyInstaller builds native executables only on the target OS. To produce a frozen single-file Linux ELF binary (`dist/VoiceTrain`), either:
- Run `./scripts/build_linux.sh` on a Debian/Ubuntu/Chromebook Linux machine,
- Build with Docker: `docker build -f Dockerfile.chromebook -t voicetrain-linux .`, or
- Run the GitHub Actions workflow in `.github/workflows/build-releases.yml`.
