import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtGui import QColor, QBrush, QPalette, QPixmap
from PyQt5.QtWidgets import QApplication, QHBoxLayout, QWidget

from app.main import _configure_transparent_canvas
from app.meters import VowelSpacePlot


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("use_image_background", [False, True])
def test_diagram_opacity_blends_with_window_background(qt_app, use_image_background):
    background = QColor("#34a8d1")
    surface = QColor("#202833")
    parent = QWidget()
    if use_image_background:
        image = QPixmap(8, 8)
        image.fill(background)
        background_brush = QBrush(image)
    else:
        background_brush = QBrush(background)
    palette = parent.palette()
    palette.setBrush(QPalette.Window, background_brush)
    parent.setPalette(palette)
    parent.setAutoFillBackground(True)

    layout = QHBoxLayout(parent)
    figure = Figure(figsize=(3, 3), dpi=100)
    axis = figure.add_subplot(111)
    axis.set_axis_off()
    canvas = FigureCanvas(figure)
    _configure_transparent_canvas(canvas)
    vowel_plot = VowelSpacePlot()
    layout.addWidget(canvas)
    layout.addWidget(vowel_plot)
    parent.resize(640, 320)
    parent.show()
    qt_app.processEvents()

    for opacity in (0, 30, 100):
        alpha = opacity / 100.0
        rgba = (
            surface.redF(),
            surface.greenF(),
            surface.blueF(),
            alpha,
        )
        figure.set_facecolor(rgba)
        axis.set_facecolor(rgba)
        vowel_plot.set_theme(surface.name(), "#ffffff", "#4cc9f0", alpha)
        canvas.draw()
        qt_app.processEvents()

        image = parent.grab().toImage()
        canvas_pixel = image.pixelColor(
            canvas.x() + canvas.width() // 2,
            canvas.y() + canvas.height() // 2,
        )
        vowel_pixel = image.pixelColor(vowel_plot.x() + 20, vowel_plot.y() + 70)
        expected = QColor(
            round(surface.red() * alpha + background.red() * (1 - alpha)),
            round(surface.green() * alpha + background.green() * (1 - alpha)),
            round(surface.blue() * alpha + background.blue() * (1 - alpha)),
        )
        for pixel in (canvas_pixel, vowel_pixel):
            assert abs(pixel.red() - expected.red()) <= 3
            assert abs(pixel.green() - expected.green()) <= 3
            assert abs(pixel.blue() - expected.blue()) <= 3

    parent.close()
