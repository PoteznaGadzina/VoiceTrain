# -*- mode: python ; coding: utf-8 -*-
import sys
from pathlib import Path


root = Path(SPECPATH)
hiddenimports = [
    "pyaudio",
    "matplotlib.backends.backend_qt5agg",
    "PyQt5.sip",
    "drills",
    "playback",
    "library",
    "baselines",
    "analytics",
    "practice",
    "backup",
    "platform_support",
]

datas = []
icon_png = root / "assets" / "voicetrain.png"
if icon_png.is_file():
    datas.append((str(icon_png), "assets"))

icon_ico = root / "assets" / "voicetrain.ico"
exe_icon = str(icon_ico) if (sys.platform == "win32" and icon_ico.is_file()) else None

a = Analysis(
    [str(root / "app" / "main.py")],
    pathex=[str(root / "app")],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "torchaudio", "tensorflow"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="VoiceTrain",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=(sys.platform == "win32"),
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=exe_icon,
)
