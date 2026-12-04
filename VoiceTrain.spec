# -*- mode: python ; coding: utf-8 -*-
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files


root = Path(SPECPATH)
hiddenimports = [
    "pyaudio",
    "matplotlib.backends.backend_qt5agg",
    "PyQt5.sip",
    "pyqtgraph",
    "pyqtgraph.colormap",
    "pyqtgraph.Qt",
    "pyqtgraph.Qt.PyQt5",
    "pyqtgraph.widgets.PlotWidget",
    "pyqtgraph.graphicsItems",
    "pyqtgraph.graphicsItems.ViewBox",
    "pyqtgraph.graphicsItems.PlotItem",
    "pyqtgraph.graphicsItems.PlotDataItem",
    "pyqtgraph.graphicsItems.ImageItem",
    "pyqtgraph.graphicsItems.ScatterPlotItem",
    "pyqtgraph.graphicsItems.LinearRegionItem",
    "pyqtgraph.graphicsItems.InfiniteLine",
    "pyqtgraph.graphicsItems.LegendItem",
    "pyqtgraph.graphicsItems.AxisItem",
    "pyqtgraph.graphicsItems.TextItem",
    "live_plots",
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
try:
    datas += collect_data_files("pyqtgraph", includes=["colors/maps/*"])
except Exception:
    pass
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
