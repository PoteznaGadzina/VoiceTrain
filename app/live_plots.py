import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QRectF, Qt
from PyQt5.QtGui import QBrush, QColor, QFont, QFontMetrics, QPen
from PyQt5.QtWidgets import (
    QGraphicsDropShadowEffect,
    QGraphicsRectItem,
    QHBoxLayout,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

if __package__:
    from .dsp import BRIGHTNESS_MODE_VOICED, DEFAULT_BRIGHTNESS_MAX_HZ, DEFAULT_BRIGHTNESS_MIN_HZ
else:
    from dsp import BRIGHTNESS_MODE_VOICED, DEFAULT_BRIGHTNESS_MAX_HZ, DEFAULT_BRIGHTNESS_MIN_HZ


# 16-stop magma RGB fallback so frozen builds never depend on external colormap files.
_MAGMA_STOPS = np.array(
    [
        [0, 0, 4],
        [10, 8, 34],
        [29, 17, 71],
        [56, 16, 108],
        [87, 21, 126],
        [118, 33, 129],
        [149, 44, 128],
        [182, 55, 121],
        [213, 68, 109],
        [237, 89, 97],
        [250, 120, 92],
        [254, 155, 106],
        [254, 191, 132],
        [253, 224, 161],
        [252, 253, 191],
    ],
    dtype=np.float32,
)

_NOTE_NAMES = ("C2", "G2", "C3", "G3", "C4", "G4", "C5", "G5")
_NOTE_FREQS = np.array(
    [65.40639, 97.99886, 130.81278, 195.99772, 261.62557, 391.99544, 523.25113, 783.99087],
    dtype=np.float64,
)


def build_magma_lut():
    """Return a (256, 3) uint8 magma lookup table with pure-NumPy fallback."""
    for kwargs in ({"source": "matplotlib"}, {}):
        try:
            cmap = pg.colormap.get("magma", **kwargs)
            if cmap is not None:
                lut = cmap.getLookupTable(0.0, 1.0, 256, alpha=False)
                if isinstance(lut, np.ndarray) and lut.shape == (256, 3):
                    return lut.astype(np.uint8, copy=False)
        except Exception:
            pass
    try:
        import matplotlib as mpl

        cmap = mpl.colormaps["magma"]
        samples = cmap(np.linspace(0.0, 1.0, 256))[:, :3]
        return np.clip(np.round(samples * 255.0), 0, 255).astype(np.uint8)
    except Exception:
        pass

    src_x = np.linspace(0.0, 1.0, len(_MAGMA_STOPS))
    dst_x = np.linspace(0.0, 1.0, 256)
    cols = [np.interp(dst_x, src_x, _MAGMA_STOPS[:, ch]) for ch in range(3)]
    return np.clip(np.round(np.column_stack(cols)), 0, 255).astype(np.uint8)


def _safe_log10(values):
    arr = np.asarray(values, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(arr) & (arr > 0.0)
    out[mask] = np.log10(arr[mask])
    return out


def _set_curve_data(curve, x, y):
    if np.any(np.isfinite(y)):
        curve.setData(x, y)
    else:
        curve.setData([], [])


CRISP_OUTLINE_OFFSETS = (
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),           (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
)
DEFAULT_DARK_OUTLINE = "#0b0d14"


def resolve_plot_outline_color(text_color, explicit_outline_color=None, has_wallpaper=False):
    """Return theme-aware outline QColor (dark halo for light text; optional light halo on wallpaper)."""
    if explicit_outline_color is not None:
        c = QColor(explicit_outline_color)
        return c if c.isValid() else None
    fg = QColor(text_color)
    if fg.isValid() and fg.lightness() >= 128:
        return QColor(DEFAULT_DARK_OUTLINE)
    if has_wallpaper:
        return QColor(255, 255, 255, 210)
    return None


def _make_tick_font(font_family="", font_size=10, font_bold=False):
    tick_pt = max(7, min(14, int(font_size) - 1))
    tick_font = QFont(font_family, tick_pt) if font_family else QFont()
    tick_font.setPointSize(tick_pt)
    tick_font.setBold(bool(font_bold))
    return tick_font


def _apply_halo_effect(graphics_item, outline_color):
    if graphics_item is None:
        return
    if outline_color is None:
        graphics_item.setGraphicsEffect(None)
        return
    effect = QGraphicsDropShadowEffect(graphics_item)
    effect.setBlurRadius(3.5)
    effect.setOffset(0.0, 0.0)
    effect.setColor(QColor(outline_color))
    graphics_item.setGraphicsEffect(effect)


class OutlinedAxisItem(pg.AxisItem):
    """AxisItem that caches 8-offset outlined tick strings inside self.picture (zero per-frame cost)."""

    def __init__(self, orientation, **kwargs):
        super().__init__(orientation=orientation, **kwargs)
        self._outline_color = None

    def set_outline_color(self, color):
        if color is None:
            new_color = None
        else:
            candidate = QColor(color)
            new_color = candidate if candidate.isValid() else None
        _apply_halo_effect(getattr(self, "label", None), new_color)
        if new_color != self._outline_color:
            self._outline_color = new_color
            self.picture = None
            self.update()

    def drawPicture(self, p, axisSpec, tickSpecs, textSpecs):
        p.setRenderHint(p.RenderHint.Antialiasing, False)
        p.setRenderHint(p.RenderHint.TextAntialiasing, True)

        pen, p1, p2 = axisSpec
        p.setPen(pen)
        p.drawLine(p1, p2)

        for pen, p1, p2 in tickSpecs:
            p.setPen(pen)
            p.drawLine(p1, p2)

        if self.style["tickFont"] is not None:
            p.setFont(self.style["tickFont"])
        bounding = self.boundingRect().toAlignedRect().adjusted(-1, -1, 1, 1)
        p.setClipRect(bounding)

        if self._outline_color is not None and textSpecs:
            p.setPen(self._outline_color)
            for rect, flags, text in textSpecs:
                fl = int(flags)
                for dx, dy in CRISP_OUTLINE_OFFSETS:
                    p.drawText(rect.translated(dx, dy), fl, text)

        p.setPen(self.textPen())
        for rect, flags, text in textSpecs:
            p.drawText(rect, int(flags), text)


def _style_plot_widget(
    pw,
    surface_color,
    border_color,
    text_color,
    outline_color,
    opacity,
    font_family="",
    font_size=10,
    font_bold=False,
):
    """Apply full-card translucent PlotWidget background, transparent ViewBox, outlined axes, and title halo."""
    surf = QColor(surface_color)
    alpha_255 = int(round(float(np.clip(opacity, 0.0, 1.0)) * 255))
    card_bg = QColor(surf.red(), surf.green(), surf.blue(), alpha_255) if alpha_255 > 0 else None

    pw.setAttribute(Qt.WA_TranslucentBackground, True)
    pw.viewport().setAutoFillBackground(False)
    pw.setStyleSheet("background: transparent; border: none;")
    pw.setBackground(card_bg)

    pi = pw.getPlotItem()
    vb = pi.getViewBox()
    vb.setBackgroundColor(None)

    border_pen = pg.mkPen(border_color, width=1)
    text_pen = pg.mkPen(text_color)
    tick_font = _make_tick_font(font_family, font_size, font_bold)

    for axis_name in ("bottom", "left", "top", "right"):
        ax = pi.getAxis(axis_name)
        ax.setPen(border_pen)
        ax.setTextPen(text_pen)
        ax.setStyle(tickFont=tick_font)
        if getattr(ax, "label", None) is not None:
            ax.label.setFont(tick_font)
            ax.label.setDefaultTextColor(QColor(text_color))
        if isinstance(ax, OutlinedAxisItem):
            ax.set_outline_color(outline_color)

    _apply_halo_effect(getattr(pi, "titleLabel", None), outline_color)
    return tick_font


def _clear_layout(layout):
    while layout.count():
        item = layout.takeAt(0)
        sub = item.layout()
        if sub is not None:
            _clear_layout(sub)
            sub.deleteLater()
        widget = item.widget()
        if widget is not None:
            widget.setParent(None)


def _make_base_plot(y_grid=False, x_grid=False):
    axis_items = {pos: OutlinedAxisItem(orientation=pos) for pos in ("bottom", "left", "top", "right")}
    pw = pg.PlotWidget(axisItems=axis_items)
    pw.setMenuEnabled(False)
    pw.setMouseEnabled(x=False, y=False)
    pw.hideButtons()
    pi = pw.getPlotItem()
    pi.setClipToView(False)
    pi.showAxis("top", True)
    pi.showAxis("right", True)
    pi.getAxis("top").setStyle(showValues=False, tickLength=0)
    pi.getAxis("right").setStyle(showValues=False, tickLength=0)
    pi.showGrid(x=x_grid, y=y_grid, alpha=0.35)
    return pw


class LivePlotsWidget(QWidget):
    """Persistent PyQtGraph 4-panel Live Practice visualization updated in-place."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(180, 120)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAutoFillBackground(False)

        self.background_opacity = 0.30
        self.text_color = QColor("#ffffff")
        self.text_outline_color = None
        self.surface_color = QColor("#202833")
        self.border_color = QColor("#353949")
        self.background_color = QColor("#171c24")
        self._font_family = ""
        self._font_size = 10
        self._font_bold = False
        self._display_seconds = 3.0
        self._max_freq = 4000.0
        self._has_targets_2d = False
        self.active_plots = []

        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(2, 2, 2, 2)
        self._root_layout.setSpacing(6)

        # 1. Spectrogram + Formants
        self.spec_plot = _make_base_plot(y_grid=False, x_grid=False)
        self._spec_pi = self.spec_plot.getPlotItem()
        self.spec_img = pg.ImageItem(axisOrder="row-major")
        self.spec_img.setLookupTable(build_magma_lut())
        self.spec_img.setZValue(0)
        self._spec_pi.addItem(self.spec_img)

        self.spec_legend = self._spec_pi.addLegend(offset=(-8, 8))
        self.spec_legend.setColumnCount(3)
        self.f1_curve = self._spec_pi.plot(
            [], [],
            pen=pg.mkPen("#00f5d4", width=2.0),
            symbol="o",
            symbolSize=4,
            symbolPen=None,
            symbolBrush="#00f5d4",
            connect="finite",
            name="F1",
        )
        self.f2_curve = self._spec_pi.plot(
            [], [],
            pen=pg.mkPen("#9ef01a", width=2.0),
            symbol="o",
            symbolSize=4,
            symbolPen=None,
            symbolBrush="#9ef01a",
            connect="finite",
            name="F2",
        )
        self.f3_curve = self._spec_pi.plot(
            [], [],
            pen=pg.mkPen(QColor(255, 255, 255, 215), width=1.8),
            symbol="o",
            symbolSize=4,
            symbolPen=None,
            symbolBrush=QColor(255, 255, 255, 215),
            connect="finite",
            name="F3",
        )
        for curve in (self.f1_curve, self.f2_curve, self.f3_curve):
            curve.setZValue(10)

        # 2. Pitch Contour (explicit log10 Y coordinates)
        self.pitch_plot = _make_base_plot(y_grid=True, x_grid=False)
        self._pitch_pi = self.pitch_plot.getPlotItem()
        self.pitch_target_region = pg.LinearRegionItem(
            values=(np.log10(165.0), np.log10(255.0)),
            orientation="horizontal",
            movable=False,
            brush=QBrush(QColor(6, 214, 160, 42)),
            pen=pg.mkPen("#06d6a0", width=1.0, style=Qt.DashLine),
        )
        self.pitch_target_region.setZValue(1)
        self._pitch_pi.addItem(self.pitch_target_region)
        self.pitch_curve = self._pitch_pi.plot(
            [], [],
            pen=pg.mkPen("#00b4d8", width=2.4),
            symbol="o",
            symbolSize=4,
            symbolPen=None,
            symbolBrush="#00b4d8",
            connect="finite",
        )
        self.pitch_curve.setZValue(5)

        # 3. Resonance / Brightness Trace
        self.brightness_plot = _make_base_plot(y_grid=True, x_grid=False)
        self._brightness_pi = self.brightness_plot.getPlotItem()
        self.brightness_target_region = pg.LinearRegionItem(
            values=(5.0, 20.0),
            orientation="horizontal",
            movable=False,
            brush=QBrush(QColor(6, 214, 160, 42)),
            pen=pg.mkPen("#06d6a0", width=1.0, style=Qt.DashLine),
        )
        self.brightness_target_region.setZValue(1)
        self._brightness_pi.addItem(self.brightness_target_region)
        self.brightness_ref_line = pg.InfiniteLine(
            pos=0.0,
            angle=0,
            pen=pg.mkPen(QColor(136, 136, 136, 190), width=1.2, style=Qt.DashLine),
        )
        self.brightness_ref_line.setZValue(2)
        self._brightness_pi.addItem(self.brightness_ref_line)
        self.brightness_legend = self._brightness_pi.addLegend(offset=(-8, 8))
        self.brightness_legend.setColumnCount(2)
        self.brightness_raw_curve = self._brightness_pi.plot(
            [], [],
            pen=pg.mkPen(QColor(76, 201, 240, 120), width=1.2),
            connect="finite",
            name="Raw",
        )
        self.brightness_smooth_curve = self._brightness_pi.plot(
            [], [],
            pen=pg.mkPen(QColor(255, 159, 28, 242), width=2.3),
            symbol="o",
            symbolSize=4,
            symbolPen=None,
            symbolBrush=QColor(255, 159, 28, 242),
            connect="finite",
            name="Smoothed",
        )
        self.brightness_raw_curve.setZValue(3)
        self.brightness_smooth_curve.setZValue(5)

        # 4. 2D Pitch vs. Brightness (explicit log10 Y coordinates)
        self.plot_2d = _make_base_plot(y_grid=True, x_grid=True)
        self._2d_pi = self.plot_2d.getPlotItem()
        self.target_2d_rect = QGraphicsRectItem(5.0, np.log10(165.0), 15.0, np.log10(255.0) - np.log10(165.0))
        self.target_2d_rect.setBrush(QBrush(QColor(6, 214, 160, 46)))
        rect_pen = pg.mkPen("#06d6a0", width=1.5, style=Qt.DashLine)
        rect_pen.setCosmetic(True)
        self.target_2d_rect.setPen(rect_pen)
        self.target_2d_rect.setZValue(2)
        self._2d_pi.addItem(self.target_2d_rect)

        self.base_2d_vline = pg.InfiniteLine(
            pos=0.0,
            angle=90,
            pen=pg.mkPen(QColor(136, 136, 136, 180), width=1.2, style=Qt.DashLine),
        )
        self.base_2d_hline = pg.InfiniteLine(
            pos=np.log10(150.0),
            angle=0,
            pen=pg.mkPen(QColor(136, 136, 136, 180), width=1.2, style=Qt.DashLine),
        )
        self._2d_pi.addItem(self.base_2d_vline)
        self._2d_pi.addItem(self.base_2d_hline)

        self.baseline_marker = pg.ScatterPlotItem(
            symbol="x",
            size=12,
            pen=pg.mkPen("#ffffff", width=1.0),
            brush=pg.mkBrush("#555555"),
        )
        self.baseline_marker.setZValue(4)
        self._2d_pi.addItem(self.baseline_marker)

        self.trail_scatter = pg.ScatterPlotItem(size=7, pen=None)
        self.trail_scatter.setZValue(3)
        self._2d_pi.addItem(self.trail_scatter)

        self.current_dot = pg.ScatterPlotItem(
            size=13,
            pen=pg.mkPen("#171c24", width=1.5),
            brush=pg.mkBrush("#ff9f1c"),
        )
        self.current_dot.setZValue(6)
        self._2d_pi.addItem(self.current_dot)

        for pw in (self.spec_plot, self.pitch_plot, self.brightness_plot, self.plot_2d):
            pw.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            pw.setMinimumSize(100, 75)

        self._plots_by_key = {
            "spec": self.spec_plot,
            "pitch": self.pitch_plot,
            "brightness": self.brightness_plot,
        }

    def draw_idle(self):
        """Compatibility shim for callers expecting Matplotlib's draw_idle()."""
        pass

    def clear_spectrogram(self, display_seconds, max_freq, floor_db=-80.0):
        n_cols = max(2, int(round(display_seconds * 44100 / 512)))
        empty = np.full((64, n_cols), float(floor_db), dtype=np.float32)
        self.update_spectrogram(empty, display_seconds, max_freq)

    def configure_layout(
        self,
        settings,
        theme_colors,
        display_seconds,
        max_freq,
        has_parselmouth,
        show_pitch_targets,
        show_res_targets,
        metric_mode,
        base_pitch_hz,
        outline_spec,
        font_spec,
        opacity,
        has_wallpaper=False,
    ):
        self._display_seconds = float(display_seconds)
        self._max_freq = float(max_freq)
        self.background_opacity = float(np.clip(opacity, 0.0, 1.0))
        self.surface_color = QColor(theme_colors["surface"])
        self.border_color = QColor(theme_colors["border"])
        self.background_color = QColor(theme_colors["background"])
        _, fill_hex, explicit_outline_hex = outline_spec
        self.text_color = QColor(fill_hex)
        effective_outline = resolve_plot_outline_color(
            fill_hex, explicit_outline_hex, has_wallpaper=has_wallpaper
        )
        self.text_outline_color = QColor(effective_outline) if effective_outline is not None else None
        outline_arg = effective_outline
        self._font_family = font_spec.get("family", "")
        self._font_size = int(font_spec.get("size", 10))
        self._font_bold = bool(font_spec.get("bold", False))

        show_spec = bool(settings.get("show_spectrogram", True))
        show_formants = bool(settings.get("show_formants", True)) and bool(has_parselmouth)
        show_pitch = bool(settings.get("show_pitch", True))
        show_brightness = bool(settings.get("show_brightness_graph", True))
        show_2d = bool(settings.get("show_2d", True))
        side_2d = str(settings.get("layout_2d_side", "Right"))
        stack_order = str(settings.get("layout_stack_order", "Spectrogram Top"))

        main_modules = []
        if stack_order == "Spectrogram Top":
            if show_spec:
                main_modules.append("spec")
            if show_pitch:
                main_modules.append("pitch")
        else:
            if show_pitch:
                main_modules.append("pitch")
            if show_spec:
                main_modules.append("spec")
        if show_brightness:
            main_modules.append("brightness")

        # Detach plots safely without deleting them
        _clear_layout(self._root_layout)
        for pw in (self.spec_plot, self.pitch_plot, self.brightness_plot, self.plot_2d):
            pw.setVisible(False)

        self.active_plots = []

        def _row_ratios(modules):
            if len(modules) == 3:
                return [18 if m == "spec" else 10 if m == "pitch" else 11 for m in modules]
            if len(modules) == 2:
                return [20 if m == "spec" else 11 for m in modules]
            return [10]

        if main_modules and show_2d:
            if side_2d in ("Right", "Left"):
                h_box = QHBoxLayout()
                h_box.setContentsMargins(0, 0, 0, 0)
                h_box.setSpacing(6)
                stack_box = QVBoxLayout()
                stack_box.setContentsMargins(0, 0, 0, 0)
                stack_box.setSpacing(6)
                for mod, ratio in zip(main_modules, _row_ratios(main_modules)):
                    pw = self._plots_by_key[mod]
                    pw.setVisible(True)
                    stack_box.addWidget(pw, stretch=ratio)
                    self.active_plots.append(pw)
                self.plot_2d.setVisible(True)
                self.active_plots.append(self.plot_2d)
                if side_2d == "Right":
                    h_box.addLayout(stack_box, stretch=16)
                    h_box.addWidget(self.plot_2d, stretch=10)
                else:
                    h_box.addWidget(self.plot_2d, stretch=10)
                    h_box.addLayout(stack_box, stretch=16)
                self._root_layout.addLayout(h_box, stretch=1)
            else:
                for mod in main_modules:
                    pw = self._plots_by_key[mod]
                    pw.setVisible(True)
                    self._root_layout.addWidget(pw, stretch=13)
                    self.active_plots.append(pw)
                self.plot_2d.setVisible(True)
                self._root_layout.addWidget(self.plot_2d, stretch=12)
                self.active_plots.append(self.plot_2d)
        elif main_modules:
            for mod, ratio in zip(main_modules, _row_ratios(main_modules)):
                pw = self._plots_by_key[mod]
                pw.setVisible(True)
                self._root_layout.addWidget(pw, stretch=ratio)
                self.active_plots.append(pw)
        elif show_2d:
            self.plot_2d.setVisible(True)
            self._root_layout.addWidget(self.plot_2d, stretch=1)
            self.active_plots.append(self.plot_2d)

        # Configure axes, ticks, titles, and themes on each plot
        title_pt = max(8, min(14, self._font_size))
        title_css = f"{title_pt}pt"
        p_min = float(settings.get("pitch_min", 65))
        p_max = float(settings.get("pitch_max", 450))
        vis_notes = [
            (n, float(f))
            for n, f in zip(_NOTE_NAMES, _NOTE_FREQS)
            if p_min <= f <= p_max
        ]
        log_ticks_full = [
            (float(np.log10(f)), f"{n} ({int(round(f))} Hz)") for n, f in vis_notes
        ]
        log_ticks_short = [(float(np.log10(f)), n) for n, f in vis_notes]

        # Spectrogram
        self._spec_pi.setTitle(
            f"Spectrogram{' + Formants' if show_formants else ''} ({int(round(self._display_seconds))}s)",
            color=fill_hex,
            size=title_css,
            bold=self._font_bold,
        )
        self._spec_pi.setXRange(0.0, self._display_seconds, padding=0)
        self._spec_pi.setYRange(0.0, self._max_freq, padding=0)
        self._spec_pi.setLabel("left", "Frequency (Hz)", color=fill_hex)
        show_spec_xlabel = bool(main_modules and main_modules[-1] == "spec")
        self._spec_pi.setLabel("bottom", "Time (s)" if show_spec_xlabel else "", color=fill_hex)
        self._spec_pi.getAxis("bottom").setStyle(showValues=show_spec_xlabel)
        self.spec_img.setRect(QRectF(0.0, 0.0, self._display_seconds, self._max_freq))
        for curve in (self.f1_curve, self.f2_curve, self.f3_curve):
            curve.setVisible(show_formants)
        self.spec_legend.setVisible(show_formants)

        # Pitch Contour
        self._pitch_pi.setTitle(
            f"Pitch Contour ({int(round(self._display_seconds))}s)",
            color=fill_hex,
            size=title_css,
            bold=self._font_bold,
        )
        self._pitch_pi.setXRange(0.0, self._display_seconds, padding=0)
        self._pitch_pi.setYRange(np.log10(max(20.0, p_min)), np.log10(max(p_min + 10.0, p_max)), padding=0)
        self._pitch_pi.getAxis("left").setTicks([log_ticks_full, []])
        self._pitch_pi.setLabel("left", "Pitch", color=fill_hex)
        show_pitch_xlabel = bool(main_modules and main_modules[-1] == "pitch")
        self._pitch_pi.setLabel("bottom", "Time (s)" if show_pitch_xlabel else "", color=fill_hex)
        self._pitch_pi.getAxis("bottom").setStyle(showValues=show_pitch_xlabel)
        if show_pitch_targets:
            tp_min = max(20.0, float(settings.get("target_pitch_min", 165)))
            tp_max = max(tp_min + 1.0, float(settings.get("target_pitch_max", 255)))
            self.pitch_target_region.setRegion((float(np.log10(tp_min)), float(np.log10(tp_max))))
            self.pitch_target_region.setVisible(True)
        else:
            self.pitch_target_region.setVisible(False)

        # Brightness / Resonance Trace
        b_mode = str(settings.get("brightness_mode", BRIGHTNESS_MODE_VOICED))
        b_mode_title = "Voiced" if b_mode == BRIGHTNESS_MODE_VOICED else "Whole Speech"
        b_scale = str(settings.get("brightness_graph_scale", "relative"))
        metric_title = "Resonance ΔF" if metric_mode == "delta_f" else f"Brightness — {b_mode_title}"
        self._brightness_pi.setTitle(
            f"{metric_title} ({int(round(self._display_seconds))}s)",
            color=fill_hex,
            size=title_css,
            bold=self._font_bold,
        )
        self._brightness_pi.setXRange(0.0, self._display_seconds, padding=0)
        show_bright_xlabel = bool(main_modules and main_modules[-1] == "brightness")
        self._brightness_pi.setLabel("bottom", "Time (s)" if show_bright_xlabel else "", color=fill_hex)
        self._brightness_pi.getAxis("bottom").setStyle(showValues=show_bright_xlabel)
        if b_scale == "relative":
            r_max = float(settings.get("resonance_range", 30))
            self._brightness_pi.setYRange(-r_max, r_max, padding=0)
            self._brightness_pi.setLabel("left", "Brightness (%)", color=fill_hex)
            if show_res_targets:
                tr_min = float(settings.get("target_res_min", 5))
                tr_max = float(settings.get("target_res_max", 20))
                self.brightness_target_region.setRegion((tr_min, tr_max))
                self.brightness_target_region.setVisible(True)
            else:
                self.brightness_target_region.setVisible(False)
            self.brightness_ref_line.setValue(0.0)
            self.brightness_ref_line.setVisible(True)
        else:
            fmin_b = float(settings.get("brightness_min_hz", DEFAULT_BRIGHTNESS_MIN_HZ))
            fmax_b = float(settings.get("brightness_max_hz", DEFAULT_BRIGHTNESS_MAX_HZ))
            self.brightness_target_region.setVisible(False)
            self.brightness_ref_line.setVisible(False)
            if metric_mode == "delta_f":
                self._brightness_pi.setYRange(700.0, 1700.0, padding=0)
                self._brightness_pi.setLabel("left", "Resonance ΔF (Hz)", color=fill_hex)
            else:
                self._brightness_pi.setYRange(fmin_b, min(fmax_b, 3500.0), padding=0)
                self._brightness_pi.setLabel("left", "Centroid (Hz)", color=fill_hex)

        # 2D Pitch vs. Brightness
        r_max = float(settings.get("resonance_range", 30))
        r_mid = r_max / 2.0
        self._2d_pi.setTitle(
            f"Pitch vs. Brightness ({settings.get('trail_seconds', 2.5)}s trail)",
            color=fill_hex,
            size=title_css,
            bold=self._font_bold,
        )
        self._2d_pi.setXRange(-r_max, r_max, padding=0)
        self._2d_pi.setYRange(np.log10(max(20.0, p_min)), np.log10(max(p_min + 10.0, p_max)), padding=0)
        x_ticks_2d = [
            (-r_max, f"-{int(round(r_max))}%\nDarker"),
            (-r_mid, f"-{int(round(r_mid))}%"),
            (0.0, "0%\nBase"),
            (r_mid, f"+{int(round(r_mid))}%"),
            (r_max, f"+{int(round(r_max))}%\nBrighter"),
        ]
        self._2d_pi.getAxis("bottom").setTicks([x_ticks_2d, []])
        self._2d_pi.getAxis("left").setTicks([log_ticks_short, []])
        self._2d_pi.setLabel("bottom", "Brightness Shift (%)", color=fill_hex)
        self._2d_pi.setLabel("left", "Pitch", color=fill_hex)

        self._has_targets_2d = bool(show_pitch_targets and show_res_targets)
        if self._has_targets_2d:
            tr_min = float(settings.get("target_res_min", 5))
            tr_max = float(settings.get("target_res_max", 20))
            tp_min = max(20.0, float(settings.get("target_pitch_min", 165)))
            tp_max = max(tp_min + 1.0, float(settings.get("target_pitch_max", 255)))
            y0 = float(np.log10(tp_min))
            y1 = float(np.log10(tp_max))
            self.target_2d_rect.setRect(tr_min, y0, max(0.1, tr_max - tr_min), max(0.01, y1 - y0))
            self.target_2d_rect.setVisible(True)
        else:
            self.target_2d_rect.setVisible(False)

        self.update_baseline_pitch(base_pitch_hz)
        self.current_dot.setPen(pg.mkPen(theme_colors["background"], width=1.5))

        # Apply shared theme/opacity/font/outline styling & aligned left-axis widths
        legend_bg = QColor(self.surface_color.red(), self.surface_color.green(), self.surface_color.blue(), 150)
        for leg in (self.spec_legend, self.brightness_legend):
            leg.setBrush(legend_bg)
            leg.setPen(pg.mkPen(theme_colors["border"], width=1))
            leg.setLabelTextColor(fill_hex)
            for _sample, lbl in getattr(leg, "items", ()):
                _apply_halo_effect(lbl, outline_arg)

        tick_font = _make_tick_font(self._font_family, self._font_size, self._font_bold)
        fm = QFontMetrics(tick_font)
        candidate_left_ticks = [lbl for _, lbl in log_ticks_full] + [
            "G5 (784 Hz)",
            "C4 (262 Hz)",
            "4000",
            "-30",
        ]
        max_tick_w = max(fm.horizontalAdvance(txt) for txt in candidate_left_ticks)
        label_h = max(18, fm.height() + 8)
        stacked_left_width = max(92, int(max_tick_w + label_h + 18))
        max_2d_w = max((fm.horizontalAdvance(lbl) for _, lbl in log_ticks_short), default=24)
        plot_2d_left_width = max(58, int(max_2d_w + label_h + 14))

        for pw in (self.spec_plot, self.pitch_plot, self.brightness_plot, self.plot_2d):
            _style_plot_widget(
                pw,
                theme_colors["surface"],
                theme_colors["border"],
                fill_hex,
                outline_arg,
                self.background_opacity,
                font_family=self._font_family,
                font_size=self._font_size,
                font_bold=self._font_bold,
            )

        for stacked_pi in (self._spec_pi, self._pitch_pi, self._brightness_pi):
            stacked_pi.getAxis("left").setWidth(stacked_left_width)
        self._2d_pi.getAxis("left").setWidth(plot_2d_left_width)

    def update_spectrogram(self, spec_db, display_seconds, max_freq):
        if spec_db is None or not self.spec_plot.isVisible():
            return
        self.spec_img.setImage(spec_db, autoLevels=False, levels=(-80.0, 0.0))
        self.spec_img.setRect(QRectF(0.0, 0.0, float(display_seconds), float(max_freq)))

    def update_formants(self, times, f1, f2, f3):
        if not self.spec_plot.isVisible() or not self.f1_curve.isVisible():
            return
        x = np.asarray(times, dtype=np.float64)
        _set_curve_data(self.f1_curve, x, np.asarray(f1, dtype=np.float64))
        _set_curve_data(self.f2_curve, x, np.asarray(f2, dtype=np.float64))
        _set_curve_data(self.f3_curve, x, np.asarray(f3, dtype=np.float64))

    def update_pitch(self, times, pitch_hz):
        if not self.pitch_plot.isVisible():
            return
        x = np.asarray(times, dtype=np.float64)
        y = _safe_log10(pitch_hz)
        _set_curve_data(self.pitch_curve, x, y)

    def update_brightness(
        self,
        times,
        raw_vals,
        smooth_vals,
        scale,
        ref_hz=None,
        fmin_b=300.0,
        fmax_b=4000.0,
    ):
        if not self.brightness_plot.isVisible():
            return
        x = np.asarray(times, dtype=np.float64)
        raw_arr = np.asarray(raw_vals, dtype=np.float64)
        smooth_arr = np.asarray(smooth_vals, dtype=np.float64)
        _set_curve_data(self.brightness_raw_curve, x, raw_arr)
        _set_curve_data(self.brightness_smooth_curve, x, smooth_arr)

        if scale == "relative":
            self.brightness_ref_line.setValue(0.0)
            self.brightness_ref_line.setVisible(True)
        else:
            if ref_hz is not None and np.isfinite(ref_hz):
                self.brightness_ref_line.setValue(float(ref_hz))
                self.brightness_ref_line.setVisible(True)
            else:
                self.brightness_ref_line.setVisible(False)
            finite = np.concatenate(
                [raw_arr[np.isfinite(raw_arr)], smooth_arr[np.isfinite(smooth_arr)]]
            )
            if ref_hz is not None and np.isfinite(ref_hz):
                finite = np.append(finite, float(ref_hz))
            if finite.size:
                lo = max(float(fmin_b) * 0.9, float(np.min(finite)) - 250.0)
                hi = min(float(fmax_b) * 1.05, float(np.max(finite)) + 250.0)
                if hi - lo < 400.0:
                    mid = 0.5 * (hi + lo)
                    lo, hi = max(0.0, mid - 250.0), mid + 250.0
                cur_lo, cur_hi = self._brightness_pi.getViewBox().viewRange()[1]
                if (
                    float(np.min(finite)) < cur_lo + 40.0
                    or float(np.max(finite)) > cur_hi - 40.0
                    or (cur_hi - cur_lo) > max(400.0, (hi - lo) * 1.8)
                ):
                    self._brightness_pi.setYRange(lo, hi, padding=0)

    def update_baseline_pitch(self, base_p):
        if base_p is not None and np.isfinite(base_p) and float(base_p) > 0.0:
            y_log = float(np.log10(float(base_p)))
            self.base_2d_hline.setValue(y_log)
            self.base_2d_hline.setVisible(True)
            self.baseline_marker.setData(x=[0.0], y=[y_log])
        else:
            self.base_2d_hline.setVisible(False)
            self.baseline_marker.setData(x=[], y=[])

    def update_2d(self, scatter_points, is_in_target_fn):
        if not scatter_points:
            self.trail_scatter.setData(x=[], y=[])
            self.current_dot.setData(x=[], y=[])
            return

        pts = np.asarray(scatter_points, dtype=np.float64)
        valid = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1]) & (pts[:, 1] > 0.0)
        pts = pts[valid]
        if pts.shape[0] == 0:
            self.trail_scatter.setData(x=[], y=[])
            self.current_dot.setData(x=[], y=[])
            return

        n = pts.shape[0]
        xs = pts[:, 0]
        ys_log = np.log10(pts[:, 1])
        alphas = np.linspace(38, 192, n).astype(np.int32)
        brushes = []
        for idx, (shift_pct, pitch_hz) in enumerate(pts):
            a = int(alphas[idx])
            if is_in_target_fn(float(shift_pct), float(pitch_hz)):
                brushes.append(QBrush(QColor(6, 214, 160, a)))
            elif shift_pct >= 0.0:
                brushes.append(QBrush(QColor(255, 159, 28, a)))
            else:
                brushes.append(QBrush(QColor(76, 201, 240, a)))

        self.trail_scatter.setData(x=xs, y=ys_log, brush=brushes, pen=None, size=7)

        last_x = float(xs[-1])
        last_p = float(pts[-1, 1])
        last_y_log = float(ys_log[-1])
        if is_in_target_fn(last_x, last_p):
            dot_color = "#06d6a0"
        elif last_x >= 0.0:
            dot_color = "#ff9f1c"
        else:
            dot_color = "#4cc9f0"
        self.current_dot.setData(
            x=[last_x],
            y=[last_y_log],
            brush=QBrush(QColor(dot_color)),
            pen=pg.mkPen(self.background_color, width=1.5),
            size=13,
        )


class PyQtGraphVowelSpacePlot(QWidget):
    """PyQtGraph-backed Vowel Space (F1 vs. F2) plot with inverted axes and calibrated triangle."""

    VOWELS = (
        ("vowel_i", "/i/"),
        ("vowel_a", "/a/"),
        ("vowel_u", "/u/"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(140, 140)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAutoFillBackground(False)

        self.baselines = {}
        self.live_formants = None
        self.formants_available = True
        self.background_color = QColor("#202833")
        self.text_color = QColor("#cfd2dc")
        self.text_outline_color = None
        self.grid_color = QColor("#353949")
        self.accent_color = QColor("#4cc9f0")
        self.background_opacity = 1.0
        self._font_family = ""
        self._font_size = 10
        self._font_bold = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plot_widget = _make_base_plot(y_grid=True, x_grid=True)
        self.plot_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.plot_widget)

        pi = self.plot_widget.getPlotItem()
        self._pi = pi
        pi.invertX(True)
        pi.invertY(True)
        pi.setXRange(500.0, 3200.0, padding=0)
        pi.setYRange(150.0, 1200.0, padding=0)
        pi.getAxis("bottom").setTicks([[(2525.0, "2525"), (1850.0, "1850"), (1175.0, "1175")], []])
        pi.getAxis("left").setTicks([[(412.0, "412"), (675.0, "675"), (938.0, "938")], []])
        pi.setTitle("Vowel Space (F1 vs. F2)", color="#cfd2dc", size="10pt")
        pi.setLabel("bottom", "F2 (Hz)  Front \u2192 Back", color="#cfd2dc")
        pi.setLabel("left", "F1 (Hz)", color="#cfd2dc")

        self.triangle_curve = pi.plot([], [], pen=pg.mkPen(self.accent_color, width=2.0))
        self.triangle_curve.setZValue(3)
        self.vertex_scatter = pg.ScatterPlotItem(
            size=10,
            pen=pg.mkPen(self.text_color, width=1.0),
            brush=QBrush(self.accent_color),
        )
        self.vertex_scatter.setZValue(4)
        pi.addItem(self.vertex_scatter)

        self.vowel_labels = {}
        for key, label in self.VOWELS:
            ti = pg.TextItem(label, color="#cfd2dc", anchor=(0.0, 1.0))
            ti.setZValue(5)
            ti.setVisible(False)
            pi.addItem(ti)
            self.vowel_labels[key] = ti

        self.live_scatter = pg.ScatterPlotItem(
            size=14,
            pen=pg.mkPen(self.text_color, width=2.0),
            brush=QBrush(QColor("#ff9f1c")),
        )
        self.live_scatter.setZValue(6)
        pi.addItem(self.live_scatter)

        self.status_label = pg.TextItem("", color="#cfd2dc", anchor=(0.0, 1.0))
        self.status_label.setPos(3150.0, 1180.0)
        self.status_label.setZValue(7)
        pi.addItem(self.status_label)

        self._refresh_static_items()

    def set_theme(
        self,
        surface_color,
        text_color,
        accent_color,
        opacity=1.0,
        text_outline_color=None,
        font_family="",
        font_size=10,
        font_bold=False,
        has_wallpaper=False,
    ):
        surface = QColor(surface_color)
        self.background_opacity = float(np.clip(opacity, 0.0, 1.0))
        self.background_color = QColor(surface)
        self.background_color.setAlphaF(self.background_opacity)
        self.text_color = QColor(text_color)
        effective_outline = resolve_plot_outline_color(
            self.text_color, text_outline_color, has_wallpaper=has_wallpaper
        )
        self.text_outline_color = (
            QColor(effective_outline) if effective_outline is not None else None
        )
        self.accent_color = QColor(accent_color)
        self.grid_color = (
            surface.darker(125) if surface.lightness() > 127 else surface.lighter(145)
        )
        self._font_family = str(font_family or "")
        self._font_size = int(font_size)
        self._font_bold = bool(font_bold)

        text_hex = self.text_color.name()
        self._pi.setTitle(
            "Vowel Space (F1 vs. F2)",
            color=text_hex,
            size=f"{max(8, min(14, self._font_size))}pt",
            bold=self._font_bold,
        )
        self._pi.setLabel("bottom", "F2 (Hz)  Front \u2192 Back", color=text_hex)
        self._pi.setLabel("left", "F1 (Hz)", color=text_hex)
        tick_font = _style_plot_widget(
            self.plot_widget,
            surface.name(),
            self.grid_color.name(),
            text_hex,
            effective_outline,
            self.background_opacity,
            font_family=self._font_family,
            font_size=self._font_size,
            font_bold=self._font_bold,
        )
        fm = QFontMetrics(tick_font)
        label_h = max(18, fm.height() + 8)
        self._pi.getAxis("left").setWidth(max(64, int(fm.horizontalAdvance("1200") + label_h + 14)))

        self.triangle_curve.setPen(pg.mkPen(self.accent_color, width=2.0))
        self.vertex_scatter.setPen(pg.mkPen(self.text_color, width=1.0))
        self.vertex_scatter.setBrush(QBrush(self.accent_color))
        self.live_scatter.setPen(pg.mkPen(self.text_color, width=2.0))
        for ti in self.vowel_labels.values():
            ti.setColor(self.text_color)
            _apply_halo_effect(getattr(ti, "textItem", None), effective_outline)
        self.status_label.setColor(self.text_color)
        _apply_halo_effect(getattr(self.status_label, "textItem", None), effective_outline)
        self._refresh_static_items()

    def set_formants_available(self, available):
        self.formants_available = bool(available)
        self._refresh_static_items()

    def set_baselines(self, baselines):
        self.baselines = {}
        for key, _ in self.VOWELS:
            entry = (baselines or {}).get(key)
            if not isinstance(entry, dict):
                continue
            f1, f2 = entry.get("f1"), entry.get("f2")
            try:
                f1, f2 = float(f1), float(f2)
            except (TypeError, ValueError):
                continue
            if np.isfinite(f1) and np.isfinite(f2) and f1 > 0.0 and f2 > 0.0:
                self.baselines[key] = (f1, f2)
        self._refresh_static_items()

    def set_live_formants(self, f1, f2):
        if (
            f1 is None
            or f2 is None
            or not np.isfinite(f1)
            or not np.isfinite(f2)
            or f1 <= 0.0
            or f2 <= 0.0
        ):
            if self.live_formants is None:
                return
            self.live_formants = None
            self.live_scatter.setData(x=[], y=[])
            return

        new_val = (float(f1), float(f2))
        if (
            self.live_formants is not None
            and abs(self.live_formants[0] - new_val[0]) < 0.05
            and abs(self.live_formants[1] - new_val[1]) < 0.05
        ):
            return
        self.live_formants = new_val
        self.live_scatter.setData(x=[new_val[1]], y=[new_val[0]])

    def _refresh_static_items(self):
        calibrated = [key for key, _ in self.VOWELS if key in self.baselines]
        if len(calibrated) == len(self.VOWELS):
            xs = [self.baselines[key][1] for key, _ in self.VOWELS] + [self.baselines[self.VOWELS[0][0]][1]]
            ys = [self.baselines[key][0] for key, _ in self.VOWELS] + [self.baselines[self.VOWELS[0][0]][0]]
            self.triangle_curve.setData(xs, ys)
        else:
            self.triangle_curve.setData([], [])

        vx = []
        vy = []
        for key, _ in self.VOWELS:
            ti = self.vowel_labels[key]
            if key in self.baselines:
                f1, f2 = self.baselines[key]
                vx.append(f2)
                vy.append(f1)
                ti.setPos(f2 - 35.0, f1 - 15.0)
                ti.setVisible(True)
            else:
                ti.setVisible(False)
        self.vertex_scatter.setData(x=vx, y=vy)

        if not self.formants_available:
            self.status_label.setText("Install praat-parselmouth for live formants")
            self.status_label.setVisible(True)
        elif len(calibrated) < len(self.VOWELS):
            self.status_label.setText("Calibrate /a/, /i/, and /u/ to draw the triangle")
            self.status_label.setVisible(True)
        else:
            self.status_label.setVisible(False)
