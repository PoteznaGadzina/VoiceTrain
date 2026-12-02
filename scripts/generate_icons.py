"""Generate VoiceTrain SVG, PNG, and multi-size Windows ICO assets."""

import os
import struct
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt
from PyQt5.QtGui import (
    QColor,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PyQt5.QtWidgets import QApplication


SVG_TEMPLATE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#171c24"/>
      <stop offset="100%" stop-color="#202a38"/>
    </linearGradient>
    <linearGradient id="wave" x1="0%" y1="50%" x2="100%" y2="50%">
      <stop offset="0%" stop-color="#4cc9f0"/>
      <stop offset="55%" stop-color="#72efdd"/>
      <stop offset="100%" stop-color="#48bfe3"/>
    </linearGradient>
  </defs>
  <rect x="12" y="12" width="232" height="232" rx="48" fill="url(#bg)" stroke="#334155" stroke-width="6"/>
  <circle cx="128" cy="128" r="76" fill="none" stroke="#4cc9f0" stroke-opacity="0.24" stroke-width="6"/>
  <path d="M 52 138 C 72 138, 78 96, 94 96 C 110 96, 114 170, 128 170 C 142 170, 148 76, 164 76 C 178 76, 184 138, 204 138"
        fill="none" stroke="url(#wave)" stroke-width="14" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="164" cy="76" r="8" fill="#72efdd"/>
</svg>
"""


def render_icon_image(size: int) -> QImage:
    """Render a crisp VoiceTrain badge icon at the requested square pixel size."""
    image = QImage(size, size, QImage.Format_ARGB32)
    image.fill(Qt.transparent)

    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

    scale = size / 256.0
    painter.scale(scale, scale)

    bg_grad = QLinearGradient(12, 12, 244, 244)
    bg_grad.setColorAt(0.0, QColor("#171c24"))
    bg_grad.setColorAt(1.0, QColor("#202a38"))

    painter.setBrush(bg_grad)
    painter.setPen(QPen(QColor("#334155"), 6.0))
    painter.drawRoundedRect(QRectF(12, 12, 232, 232), 48.0, 48.0)

    ring_color = QColor("#4cc9f0")
    ring_color.setAlphaF(0.24)
    painter.setBrush(Qt.NoBrush)
    painter.setPen(QPen(ring_color, 6.0))
    painter.drawEllipse(QPointF(128.0, 128.0), 76.0, 76.0)

    wave_grad = QLinearGradient(52, 128, 204, 128)
    wave_grad.setColorAt(0.0, QColor("#4cc9f0"))
    wave_grad.setColorAt(0.55, QColor("#72efdd"))
    wave_grad.setColorAt(1.0, QColor("#48bfe3"))

    path = QPainterPath()
    path.moveTo(52, 138)
    path.cubicTo(72, 138, 78, 96, 94, 96)
    path.cubicTo(110, 96, 114, 170, 128, 170)
    path.cubicTo(142, 170, 148, 76, 164, 76)
    path.cubicTo(178, 76, 184, 138, 204, 138)

    wave_pen = QPen(wave_grad, 14.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    painter.setPen(wave_pen)
    painter.drawPath(path)

    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor("#72efdd"))
    painter.drawEllipse(QPointF(164.0, 76.0), 8.0, 8.0)

    painter.end()
    return image


def image_to_png_bytes(image: QImage) -> bytes:
    """Serialize a QImage as PNG bytes."""
    byte_array = QByteArray()
    buf = QBuffer(byte_array)
    buf.open(QIODevice.WriteOnly)
    if not image.save(buf, "PNG"):
        raise RuntimeError("Failed to encode QImage to PNG.")
    buf.close()
    return bytes(byte_array)


def write_ico(path: str, sizes=(16, 32, 48, 64, 128, 256)) -> None:
    """Write a multi-resolution PNG-encoded Windows .ico file."""
    frames = []
    for sz in sizes:
        png_bytes = image_to_png_bytes(render_icon_image(sz))
        frames.append((sz, png_bytes))

    header = struct.pack("<HHH", 0, 1, len(frames))
    offset = 6 + 16 * len(frames)
    entries = []
    payloads = []
    for sz, png_bytes in frames:
        dim_byte = 0 if sz >= 256 else sz
        entry = struct.pack(
            "<BBBBHHII",
            dim_byte,
            dim_byte,
            0,
            0,
            1,
            32,
            len(png_bytes),
            offset,
        )
        entries.append(entry)
        payloads.append(png_bytes)
        offset += len(png_bytes)

    with open(path, "wb") as f:
        f.write(header)
        for entry in entries:
            f.write(entry)
        for data in payloads:
            f.write(data)


def generate_all(assets_dir: str) -> None:
    os.makedirs(assets_dir, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    _ = app

    svg_path = os.path.join(assets_dir, "voicetrain.svg")
    with open(svg_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(SVG_TEMPLATE)

    png_256 = os.path.join(assets_dir, "voicetrain.png")
    render_icon_image(256).save(png_256, "PNG")

    png_128 = os.path.join(assets_dir, "voicetrain_128.png")
    render_icon_image(128).save(png_128, "PNG")

    ico_path = os.path.join(assets_dir, "voicetrain.ico")
    write_ico(ico_path)


if __name__ == "__main__":
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_dir = os.path.join(root_dir, "assets")
    generate_all(target_dir)
    print(f"Generated icons in {target_dir}")
