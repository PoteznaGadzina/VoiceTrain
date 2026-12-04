"""Pure-Python builder and validator for Chromebook (.deb and .tar.gz) packages."""

import gzip
import hashlib
import io
import os
import stat
import sys
import tarfile
import time

PACKAGE_NAME = "voicetrain"
PACKAGE_VERSION = "1.0.0"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.join(ROOT_DIR, "app")
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
DIST_DIR = os.path.join(ROOT_DIR, "dist")

REQUIREMENTS_CHROMEBOOK = """# Core VoiceTrain dependencies on ChromeOS Crostini (Debian)
# PyQt5, PyAudio, NumPy, SciPy, Matplotlib, SoundFile, PyQtGraph come from apt packages.
librosa>=0.10.0
pyqtgraph>=0.13.0
praat-parselmouth>=0.4.3
"""

CONTROL_FILE = f"""Package: {PACKAGE_NAME}
Version: {PACKAGE_VERSION}
Section: sound
Priority: optional
Architecture: all
Maintainer: VoiceTrain Developers <voicetrain@localhost>
Depends: python3 (>= 3.9), python3-venv, python3-pip, python3-pyqt5, python3-pyqtgraph, python3-numpy, python3-scipy, python3-matplotlib, python3-pyaudio, python3-soundfile, libportaudio2, libsndfile1, libasound2-plugins, libgl1, libxkbcommon-x11-0, libxcb-xinerama0, ca-certificates
Recommends: pulseaudio-utils, pavucontrol
Description: Real-time acoustic voice training and feedback studio
 VoiceTrain provides real-time pitch, formant, brightness, and voice quality
 feedback with calibration, drills, recording library, and comparison tools.
 Packaged for ChromeOS Linux (Crostini) on Intel/AMD and ARM Chromebooks.
"""

POSTINST_SCRIPT = """#!/bin/sh
set -e

APP_ROOT="/opt/voicetrain"
VENV_DIR="$APP_ROOT/venv"
MARKER="$APP_ROOT/.needs_pip_setup"

if [ "$1" = "configure" ] || [ "$1" = "triggered" ]; then
    rm -f "$MARKER"
    if [ ! -d "$VENV_DIR" ]; then
        python3 -m venv --system-site-packages "$VENV_DIR"
    fi

    if ! "$VENV_DIR/bin/python" -c "import librosa, pyqtgraph" >/dev/null 2>&1; then
        echo "VoiceTrain: installing Python DSP & plotting packages (librosa, pyqtgraph)..."
        if ! "$VENV_DIR/bin/pip" install --no-cache-dir --disable-pip-version-check "librosa>=0.10.0" "pyqtgraph>=0.13.0"; then
            echo "VoiceTrain: could not install librosa/pyqtgraph during apt configure (offline?). Will retry on first launch."
            touch "$MARKER"
        fi
    fi

    if ! "$VENV_DIR/bin/python" -c "import parselmouth" >/dev/null 2>&1; then
        echo "VoiceTrain: installing optional formant backend (praat-parselmouth)..."
        "$VENV_DIR/bin/pip" install --no-cache-dir --disable-pip-version-check "praat-parselmouth>=0.4.3" >/dev/null 2>&1 || \
            echo "VoiceTrain: praat-parselmouth unavailable for this architecture/network; pitch/brightness remain active."
    fi

    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database -q /usr/share/applications || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
        gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
    fi
fi

exit 0
"""

POSTRM_SCRIPT = """#!/bin/sh
set -e

case "$1" in
    remove|purge)
        rm -rf /opt/voicetrain/venv /opt/voicetrain/.needs_pip_setup
        find /opt/voicetrain/app -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
        if command -v update-desktop-database >/dev/null 2>&1; then
            update-desktop-database -q /usr/share/applications || true
        fi
        ;;
esac

exit 0
"""

LAUNCHER_SCRIPT = """#!/bin/sh
set -e

APP_ROOT="/opt/voicetrain"
SYS_VENV="$APP_ROOT/venv"
USER_DATA="${XDG_DATA_HOME:-$HOME/.local/share}/VoiceTrain"
USER_VENV="$USER_DATA/venv"

if [ -n "${DISPLAY:-}" ] && [ -z "${QT_QPA_PLATFORM:-}" ]; then
    export QT_QPA_PLATFORM="xcb"
fi
if [ -z "${QT_AUTO_SCREEN_SCALE_FACTOR:-}" ]; then
    export QT_AUTO_SCREEN_SCALE_FACTOR="1"
fi

if command -v pulseaudio >/dev/null 2>&1; then
    pulseaudio --check >/dev/null 2>&1 || pulseaudio --start >/dev/null 2>&1 || true
fi

PYTHON_BIN=""
if [ -x "$SYS_VENV/bin/python" ] && "$SYS_VENV/bin/python" -c "import librosa, pyqtgraph" >/dev/null 2>&1; then
    PYTHON_BIN="$SYS_VENV/bin/python"
elif [ -x "$USER_VENV/bin/python" ] && "$USER_VENV/bin/python" -c "import librosa, pyqtgraph" >/dev/null 2>&1; then
    PYTHON_BIN="$USER_VENV/bin/python"
fi

if [ -z "$PYTHON_BIN" ]; then
    mkdir -p "$USER_DATA"
    echo "VoiceTrain: completing first-run Python DSP setup in $USER_VENV ..."
    if [ ! -x "$USER_VENV/bin/python" ]; then
        python3 -m venv --system-site-packages "$USER_VENV"
    fi
    "$USER_VENV/bin/pip" install --no-cache-dir --disable-pip-version-check "librosa>=0.10.0" "pyqtgraph>=0.13.0"
    "$USER_VENV/bin/pip" install --no-cache-dir --disable-pip-version-check "praat-parselmouth>=0.4.3" >/dev/null 2>&1 || true
    PYTHON_BIN="$USER_VENV/bin/python"
fi

exec "$PYTHON_BIN" "$APP_ROOT/app/main.py" "$@"
"""

DESKTOP_FILE = """[Desktop Entry]
Version=1.0
Type=Application
Name=VoiceTrain
GenericName=Voice Training Studio
Comment=Real-time acoustic voice training, pitch, resonance, and vocal weight feedback
Exec=/usr/bin/voicetrain
Icon=voicetrain
Terminal=false
Categories=AudioVideo;Audio;Education;
Keywords=voice;pitch;resonance;formant;chromebook;
StartupNotify=true
StartupWMClass=VoiceTrain
"""

TARBALL_INSTALL_SH = """#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "$0")" && pwd)"
INSTALL_DIR="${VOICETRAIN_INSTALL_DIR:-$HOME/.local/share/VoiceTrain/bundle}"
VENV_DIR="$INSTALL_DIR/venv"
BIN_DIR="$HOME/.local/bin"
APP_DIR="$HOME/.local/share/applications"
ICON_DIR="$HOME/.local/share/icons/hicolor/256x256/apps"
SVG_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"

echo "Installing VoiceTrain dependencies (requires sudo)..."
if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y \\
        python3 python3-venv python3-pip \\
        python3-pyqt5 python3-pyqtgraph python3-numpy python3-scipy python3-matplotlib \\
        python3-pyaudio python3-soundfile \\
        libportaudio2 libsndfile1 libasound2-plugins \\
        libgl1 libxkbcommon-x11-0 libxcb-xinerama0 pulseaudio-utils
fi

mkdir -p "$INSTALL_DIR" "$BIN_DIR" "$APP_DIR" "$ICON_DIR" "$SVG_DIR"
rm -rf "$INSTALL_DIR/app" "$INSTALL_DIR/assets"
cp -R "$BUNDLE_DIR/app" "$INSTALL_DIR/app"
cp -R "$BUNDLE_DIR/assets" "$INSTALL_DIR/assets"
cp "$BUNDLE_DIR/run-voicetrain.sh" "$INSTALL_DIR/run-voicetrain.sh"
chmod +x "$INSTALL_DIR/run-voicetrain.sh"

if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv --system-site-packages "$VENV_DIR"
fi
"$VENV_DIR/bin/pip" install --no-cache-dir --disable-pip-version-check "librosa>=0.10.0" "pyqtgraph>=0.13.0"
"$VENV_DIR/bin/pip" install --no-cache-dir --disable-pip-version-check "praat-parselmouth>=0.4.3" || true

ln -sf "$INSTALL_DIR/run-voicetrain.sh" "$BIN_DIR/voicetrain"
cp "$INSTALL_DIR/assets/voicetrain.png" "$ICON_DIR/voicetrain.png"
if [ -f "$INSTALL_DIR/assets/voicetrain.svg" ]; then
    cp "$INSTALL_DIR/assets/voicetrain.svg" "$SVG_DIR/voicetrain.svg"
fi

cat > "$APP_DIR/voicetrain.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=VoiceTrain
GenericName=Voice Training Studio
Comment=Real-time acoustic voice training and feedback
Exec=$INSTALL_DIR/run-voicetrain.sh
Icon=voicetrain
Terminal=false
Categories=AudioVideo;Audio;Education;
StartupNotify=true
StartupWMClass=VoiceTrain
EOF

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database -q "$APP_DIR" || true
fi

echo "VoiceTrain installed! Launch it from the Chromebook App Launcher or run: $BIN_DIR/voicetrain"
"""

TARBALL_RUN_SH = """#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${DISPLAY:-}" ] && [ -z "${QT_QPA_PLATFORM:-}" ]; then
    export QT_QPA_PLATFORM="xcb"
fi
export QT_AUTO_SCREEN_SCALE_FACTOR="${QT_AUTO_SCREEN_SCALE_FACTOR:-1}"

if command -v pulseaudio >/dev/null 2>&1; then
    pulseaudio --check >/dev/null 2>&1 || pulseaudio --start >/dev/null 2>&1 || true
fi

if [ -x "$HERE/venv/bin/python" ]; then
    exec "$HERE/venv/bin/python" "$HERE/app/main.py" "$@"
fi
exec python3 "$HERE/app/main.py" "$@"
"""

TARBALL_UNINSTALL_SH = """#!/usr/bin/env bash
set -euo pipefail

INSTALL_DIR="${VOICETRAIN_INSTALL_DIR:-$HOME/.local/share/VoiceTrain/bundle}"
rm -rf "$INSTALL_DIR"
rm -f "$HOME/.local/bin/voicetrain"
rm -f "$HOME/.local/share/applications/voicetrain.desktop"
rm -f "$HOME/.local/share/icons/hicolor/256x256/apps/voicetrain.png"
rm -f "$HOME/.local/share/icons/hicolor/scalable/apps/voicetrain.svg"
echo "VoiceTrain uninstalled. Your recordings in ~/.local/share/VoiceTrain/audio were kept."
"""

README_CHROMEBOOK = """# VoiceTrain for Chromebook (ChromeOS Linux)

## Quick Install (.deb)
1. Enable Linux on your Chromebook: **Settings > Developers > Turn on Linux development environment**.
2. Enable Microphone access for Linux: **Settings > Developers > Linux development environment > Allow Linux to access your microphone**.
3. Copy `voicetrain_1.0.0_all.deb` to your Chromebook **Files** app.
4. Double-click `voicetrain_1.0.0_all.deb` and select **Install with Linux** (or run `sudo apt install ./voicetrain_1.0.0_all.deb` in the Linux Terminal).
5. Launch **VoiceTrain** from your Chromebook App Launcher (or run `voicetrain` in Terminal).

## Portable Bundle (.tar.gz)
```bash
tar -xzf VoiceTrain-Chromebook.tar.gz
cd VoiceTrain-Chromebook
./install-chromebook.sh
```

## Verify Setup
Run `voicetrain --diagnostic-smoke ~/voicetrain-smoke.json` in the Chromebook Linux terminal.
"""


def _to_lf_bytes(text: str) -> bytes:
    return text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def _read_text_lf_bytes(path: str) -> bytes:
    with open(path, "r", encoding="utf-8") as f:
        return _to_lf_bytes(f.read())


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _add_tar_dirs(tar: tarfile.TarFile, seen_dirs: set, rel_path: str, mtime: int) -> None:
    parts = rel_path.strip("./").split("/")[:-1]
    cur = "."
    if cur not in seen_dirs:
        info = tarfile.TarInfo(name="./")
        info.type = tarfile.DIRTYPE
        info.mode = 0o755
        info.uid = 0
        info.gid = 0
        info.uname = "root"
        info.gname = "root"
        info.mtime = mtime
        tar.addfile(info)
        seen_dirs.add(cur)
    for part in parts:
        cur = f"{cur}/{part}"
        if cur not in seen_dirs:
            info = tarfile.TarInfo(name=f"{cur}/")
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            info.uid = 0
            info.gid = 0
            info.uname = "root"
            info.gname = "root"
            info.mtime = mtime
            tar.addfile(info)
            seen_dirs.add(cur)


def _build_tar_gz(entries, mtime: int) -> bytes:
    """Create a deterministic gzip-compressed POSIX tar archive in memory."""
    buf = io.BytesIO()
    seen_dirs = set()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=mtime) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for arc_path, payload, mode in entries:
                norm_path = arc_path if arc_path.startswith("./") else f"./{arc_path.lstrip('/')}"
                _add_tar_dirs(tar, seen_dirs, norm_path, mtime)
                info = tarfile.TarInfo(name=norm_path)
                info.size = len(payload)
                info.mode = mode
                info.uid = 0
                info.gid = 0
                info.uname = "root"
                info.gname = "root"
                info.mtime = mtime
                tar.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def _pack_ar_archive(members, mtime: int) -> bytes:
    """Create a POSIX ar archive (Debian .deb outer container)."""
    out = bytearray(b"!<arch>\n")
    for name, payload in members:
        header = (
            f"{name:<16}"
            f"{mtime:<12}"
            f"{0:<6}"
            f"{0:<6}"
            f"{'100644':<8}"
            f"{len(payload):<10}"
            f"`\n"
        ).encode("ascii")
        if len(header) != 60:
            raise ValueError(f"Invalid ar header length {len(header)} for {name}")
        out.extend(header)
        out.extend(payload)
        if len(payload) % 2 == 1:
            out.extend(b"\n")
    return bytes(out)


def _collect_app_py_files():
    files = []
    for fname in sorted(os.listdir(APP_DIR)):
        if fname.endswith(".py"):
            files.append((fname, os.path.join(APP_DIR, fname)))
    return files


def build_deb(output_path: str) -> str:
    """Build dist/voicetrain_<version>_all.deb and return its path."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    mtime = int(time.time())

    data_entries = []
    for fname, fpath in _collect_app_py_files():
        data_entries.append((f"./opt/voicetrain/app/{fname}", _read_text_lf_bytes(fpath), 0o644))

    png_256 = os.path.join(ASSETS_DIR, "voicetrain.png")
    png_128 = os.path.join(ASSETS_DIR, "voicetrain_128.png")
    svg_path = os.path.join(ASSETS_DIR, "voicetrain.svg")
    if not (os.path.isfile(png_256) and os.path.isfile(png_128) and os.path.isfile(svg_path)):
        raise FileNotFoundError("Icon assets missing; run scripts/generate_icons.py first.")

    png_256_bytes = _read_bytes(png_256)
    png_128_bytes = _read_bytes(png_128)
    svg_bytes = _read_text_lf_bytes(svg_path)

    data_entries.extend(
        [
            ("./opt/voicetrain/assets/voicetrain.png", png_256_bytes, 0o644),
            ("./opt/voicetrain/requirements-chromebook.txt", _to_lf_bytes(REQUIREMENTS_CHROMEBOOK), 0o644),
            ("./opt/voicetrain/README-CHROMEBOOK.md", _to_lf_bytes(README_CHROMEBOOK), 0o644),
            ("./usr/bin/voicetrain", _to_lf_bytes(LAUNCHER_SCRIPT), 0o755),
            ("./usr/share/applications/voicetrain.desktop", _to_lf_bytes(DESKTOP_FILE), 0o644),
            ("./usr/share/icons/hicolor/scalable/apps/voicetrain.svg", svg_bytes, 0o644),
            ("./usr/share/icons/hicolor/256x256/apps/voicetrain.png", png_256_bytes, 0o644),
            ("./usr/share/icons/hicolor/128x128/apps/voicetrain.png", png_128_bytes, 0o644),
        ]
    )

    md5_lines = []
    for arc_path, payload, _ in data_entries:
        digest = hashlib.md5(payload).hexdigest()
        rel = arc_path[2:] if arc_path.startswith("./") else arc_path
        md5_lines.append(f"{digest}  {rel}")
    md5sums_bytes = _to_lf_bytes("\n".join(md5_lines) + "\n")

    control_entries = [
        ("./control", _to_lf_bytes(CONTROL_FILE), 0o644),
        ("./postinst", _to_lf_bytes(POSTINST_SCRIPT), 0o755),
        ("./postrm", _to_lf_bytes(POSTRM_SCRIPT), 0o755),
        ("./md5sums", md5sums_bytes, 0o644),
    ]

    debian_binary = b"2.0\n"
    control_tar_gz = _build_tar_gz(control_entries, mtime)
    data_tar_gz = _build_tar_gz(data_entries, mtime)

    deb_bytes = _pack_ar_archive(
        [
            ("debian-binary", debian_binary),
            ("control.tar.gz", control_tar_gz),
            ("data.tar.gz", data_tar_gz),
        ],
        mtime,
    )
    with open(output_path, "wb") as f:
        f.write(deb_bytes)
    return output_path


def build_portable_tarball(output_path: str) -> str:
    """Build dist/VoiceTrain-Chromebook.tar.gz for terminal-based installs."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    mtime = int(time.time())
    prefix = "VoiceTrain-Chromebook"

    entries = []
    for fname, fpath in _collect_app_py_files():
        entries.append((f"{prefix}/app/{fname}", _read_text_lf_bytes(fpath), 0o644))

    for asset_name in ("voicetrain.png", "voicetrain_128.png", "voicetrain.svg"):
        apath = os.path.join(ASSETS_DIR, asset_name)
        if os.path.isfile(apath):
            payload = _read_text_lf_bytes(apath) if asset_name.endswith(".svg") else _read_bytes(apath)
            entries.append((f"{prefix}/assets/{asset_name}", payload, 0o644))

    entries.extend(
        [
            (f"{prefix}/requirements-chromebook.txt", _to_lf_bytes(REQUIREMENTS_CHROMEBOOK), 0o644),
            (f"{prefix}/README-CHROMEBOOK.md", _to_lf_bytes(README_CHROMEBOOK), 0o644),
            (f"{prefix}/install-chromebook.sh", _to_lf_bytes(TARBALL_INSTALL_SH), 0o755),
            (f"{prefix}/run-voicetrain.sh", _to_lf_bytes(TARBALL_RUN_SH), 0o755),
            (f"{prefix}/uninstall-chromebook.sh", _to_lf_bytes(TARBALL_UNINSTALL_SH), 0o755),
        ]
    )

    with gzip.GzipFile(output_path, mode="wb", mtime=mtime) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for arc_path, payload, mode in entries:
                info = tarfile.TarInfo(name=arc_path)
                info.size = len(payload)
                info.mode = mode
                info.uid = 0
                info.gid = 0
                info.uname = "root"
                info.gname = "root"
                info.mtime = mtime
                tar.addfile(info, io.BytesIO(payload))
    return output_path


def _parse_ar_archive(raw: bytes):
    if not raw.startswith(b"!<arch>\n"):
        raise ValueError("Missing Debian ar magic header.")
    pos = 8
    members = []
    while pos < len(raw):
        if pos + 60 > len(raw):
            raise ValueError("Truncated ar member header.")
        hdr = raw[pos : pos + 60]
        pos += 60
        if hdr[58:60] != b"`\n":
            raise ValueError("Invalid ar member header trailer.")
        name = hdr[:16].decode("ascii").strip().rstrip("/")
        size = int(hdr[48:58].decode("ascii").strip())
        if pos + size > len(raw):
            raise ValueError(f"Truncated ar member payload for {name}.")
        payload = raw[pos : pos + size]
        pos += size
        if size % 2 == 1:
            pos += 1
        members.append((name, payload))
    return members


def validate_deb(deb_path: str) -> dict:
    """Validate Debian .deb container structure, scripts, MD5 sums, and desktop payload."""
    with open(deb_path, "rb") as f:
        raw = f.read()

    members = _parse_ar_archive(raw)
    names = [m[0] for m in members]
    if names != ["debian-binary", "control.tar.gz", "data.tar.gz"]:
        raise ValueError(f"Unexpected .deb member order: {names}")

    if members[0][1] != b"2.0\n":
        raise ValueError(f"Unexpected debian-binary content: {members[0][1]!r}")

    control_files = {}
    with tarfile.open(fileobj=io.BytesIO(members[1][1]), mode="r:gz") as ctar:
        for member in ctar.getmembers():
            if member.isfile():
                control_files[member.name.lstrip("./")] = (
                    member.mode & 0o777,
                    ctar.extractfile(member).read(),
                )

    for required in ("control", "postinst", "postrm", "md5sums"):
        if required not in control_files:
            raise ValueError(f"Missing {required} in control.tar.gz")

    control_text = control_files["control"][1].decode("utf-8")
    for field in ("Package: voicetrain", "Version:", "Architecture: all", "Depends:"):
        if field not in control_text:
            raise ValueError(f"Missing control field '{field}'")

    for script_name in ("postinst", "postrm"):
        mode, content = control_files[script_name]
        if mode != 0o755:
            raise ValueError(f"{script_name} must be mode 0755, got {oct(mode)}")
        if b"\r\n" in content:
            raise ValueError(f"{script_name} contains CRLF line endings")

    data_files = {}
    with tarfile.open(fileobj=io.BytesIO(members[2][1]), mode="r:gz") as dtar:
        for member in dtar.getmembers():
            if member.isfile():
                data_files[member.name.lstrip("./")] = (
                    member.mode & 0o777,
                    dtar.extractfile(member).read(),
                )

    for required_data in (
        "usr/bin/voicetrain",
        "usr/share/applications/voicetrain.desktop",
        "usr/share/icons/hicolor/scalable/apps/voicetrain.svg",
        "usr/share/icons/hicolor/256x256/apps/voicetrain.png",
        "usr/share/icons/hicolor/128x128/apps/voicetrain.png",
        "opt/voicetrain/app/main.py",
        "opt/voicetrain/app/platform_support.py",
    ):
        if required_data not in data_files:
            raise ValueError(f"Missing data payload file: {required_data}")

    launcher_mode, launcher_bytes = data_files["usr/bin/voicetrain"]
    if launcher_mode != 0o755:
        raise ValueError(f"usr/bin/voicetrain must be 0755, got {oct(launcher_mode)}")
    if b"\r\n" in launcher_bytes:
        raise ValueError("usr/bin/voicetrain contains CRLF line endings")

    md5_lines = control_files["md5sums"][1].decode("utf-8").strip().splitlines()
    recorded_md5 = {}
    for line in md5_lines:
        digest, rel_path = line.split(None, 1)
        recorded_md5[rel_path] = digest
    if set(recorded_md5.keys()) != set(data_files.keys()):
        raise ValueError("md5sums file list does not match data.tar.gz regular files")
    for rel_path, (_, payload) in data_files.items():
        actual = hashlib.md5(payload).hexdigest()
        if actual != recorded_md5[rel_path]:
            raise ValueError(f"MD5 mismatch for {rel_path}")

    return {
        "deb_path": deb_path,
        "size_bytes": len(raw),
        "data_file_count": len(data_files),
        "control_file_count": len(control_files),
    }


def main():
    deb_path = os.path.join(DIST_DIR, f"{PACKAGE_NAME}_{PACKAGE_VERSION}_all.deb")
    tar_path = os.path.join(DIST_DIR, "VoiceTrain-Chromebook.tar.gz")
    build_deb(deb_path)
    info = validate_deb(deb_path)
    build_portable_tarball(tar_path)
    print(f"Built & validated {deb_path} ({info['size_bytes']} bytes, {info['data_file_count']} files)")
    print(f"Built {tar_path} ({os.path.getsize(tar_path)} bytes)")


if __name__ == "__main__":
    main()
