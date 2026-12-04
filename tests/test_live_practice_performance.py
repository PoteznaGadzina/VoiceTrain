import os
import time
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtCore import QPoint
from PyQt5.QtGui import QBrush, QColor, QImage, QPainter, QPalette, QPixmap
from PyQt5.QtWidgets import QApplication, QHBoxLayout, QMessageBox, QWidget

from app.dialogs import DEFAULT_SETTINGS, THEME_PRESETS
from app.live_plots import (
    DEFAULT_DARK_OUTLINE,
    LivePlotsWidget,
    OutlinedAxisItem,
    PyQtGraphVowelSpacePlot,
)
from app.main import LiveDspWorker, VoiceTrainApp
from app.meters import (
    BreathinessMeter,
    InputLevelMeter,
    LinearMeter,
    RelativeMeter,
)


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


def _create_isolated_window(qt_app, tmp_path):
    with patch.dict(os.environ, {"VOICETRAIN_DATA_DIR": str(tmp_path / "audio")}), patch.object(
        QMessageBox, "warning"
    ), patch.object(VoiceTrainApp, "_save_settings"), patch.object(
        VoiceTrainApp, "_get_audio_devices", return_value=[]
    ):
        win = VoiceTrainApp()
        win.resize(1280, 720)
        win.show()
        qt_app.processEvents()
        return win


def _synth_voiced_pcm(f0=160.0, sr=44100, duration_s=0.35):
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 18):
        if k * f0 >= sr / 2.0 - 100.0:
            break
        sig += (0.78 ** (k - 1)) * np.sin(2.0 * np.pi * k * f0 * t)
    sig *= 0.25 / max(1e-6, float(np.max(np.abs(sig))))
    return np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)


def test_pyqtgraph_live_plots_and_vowel_space_opacity_blending(qt_app):
    background = QColor("#34a8d1")
    surface = QColor("#202833")
    parent = QWidget()
    pal = parent.palette()
    pal.setBrush(QPalette.Window, QBrush(background))
    parent.setPalette(pal)
    parent.setAutoFillBackground(True)

    live_plots = LivePlotsWidget()
    vowel_space = PyQtGraphVowelSpacePlot()
    layout = QHBoxLayout(parent)
    layout.addWidget(live_plots, stretch=3)
    layout.addWidget(vowel_space, stretch=1)
    parent.resize(900, 460)
    parent.show()

    theme = dict(THEME_PRESETS["Dark"], surface=surface.name(), border="#353949")
    for opacity in (0, 30, 100):
        alpha = opacity / 100.0
        live_plots.configure_layout(
            settings=dict(DEFAULT_SETTINGS),
            theme_colors=theme,
            display_seconds=3,
            max_freq=4000,
            has_parselmouth=True,
            show_pitch_targets=True,
            show_res_targets=True,
            metric_mode="delta_f",
            base_pitch_hz=150.0,
            outline_spec=(False, "#ffffff", None),
            font_spec={"family": "", "size": 10, "bold": False},
            opacity=alpha,
        )
        vowel_space.set_theme(surface.name(), "#ffffff", "#4cc9f0", opacity=alpha)
        qt_app.processEvents()

        img = parent.grab().toImage()
        expected = QColor(
            round(surface.red() * alpha + background.red() * (1 - alpha)),
            round(surface.green() * alpha + background.green() * (1 - alpha)),
            round(surface.blue() * alpha + background.blue() * (1 - alpha)),
        )
        for widget in (live_plots.spec_plot, vowel_space.plot_widget):
            for sample_pt in (QPoint(12, 10), widget.rect().center()):
                pt = widget.mapTo(parent, sample_pt)
                c = img.pixelColor(pt)
                assert abs(c.red() - expected.red()) <= 3
                assert abs(c.green() - expected.green()) <= 3
                assert abs(c.blue() - expected.blue()) <= 3
    parent.close()


def test_live_practice_layouts_themes_opacity_and_visibility_smoke(qt_app, tmp_path):
    win = _create_isolated_window(qt_app, tmp_path)
    try:
        for side_2d in ("Right", "Left", "Bottom"):
            for stack_order in ("Spectrogram Top", "Pitch Top"):
                win.settings["layout_2d_side"] = side_2d
                win.settings["layout_stack_order"] = stack_order
                win._rebuild_plots()
                qt_app.processEvents()
                assert win.live_plots.plot_2d.isVisible()

        for theme_mode in ("Dark", "White", "Pink", "Custom"):
            win.settings["theme_mode"] = theme_mode
            for opacity in (0, 35, 100):
                win.settings["diagram_background_opacity"] = opacity
                win._normalize_diagram_opacity()
                win._apply_theme()
                win._rebuild_plots()
                qt_app.processEvents()
                assert win.live_plots.background_opacity == pytest.approx(opacity / 100.0, abs=1e-6)

        # Toggle individual modules off and back on, including all-off
        visibility_keys = (
            "show_spectrogram",
            "show_formants",
            "show_pitch",
            "show_brightness_graph",
            "show_2d",
            "show_vowel_space",
        )
        for key in visibility_keys:
            win.settings[key] = False
        win._rebuild_plots()
        qt_app.processEvents()
        assert win.live_plots.active_plots == []
        assert not win.vowel_space_plot.isVisibleTo(win)

        for key in visibility_keys:
            win.settings[key] = True
        win._rebuild_plots()
        qt_app.processEvents()
        assert len(win.live_plots.active_plots) == 4
        assert win.vowel_space_plot.isVisibleTo(win)
    finally:
        win.close()
        if win.p is not None:
            win.p.terminate()


def test_wallpaper_scaling_is_cached_between_repaints(qt_app, tmp_path):
    win = _create_isolated_window(qt_app, tmp_path)
    try:
        scale_calls = []
        orig_pixmap = QPixmap(640, 480)
        orig_pixmap.fill(QColor("#336699"))

        class TrackingPixmap(QPixmap):
            def scaled(self, *args, **kwargs):
                scale_calls.append((args[0].width(), args[0].height()))
                return super().scaled(*args, **kwargs)

        win.background_pixmap = TrackingPixmap(orig_pixmap)
        win._cached_bg_key = None
        win._update_background_palette()
        assert len(scale_calls) == 1

        # Repeated updates at identical size/theme/image must hit cache
        for _ in range(5):
            win._update_background_palette()
        assert len(scale_calls) == 1

        # Resizing window triggers a single rescale for the new size
        win.resize(win.width() + 40, win.height() + 20)
        qt_app.processEvents()
        assert len(scale_calls) == 2

        # Replacing wallpaper invalidates cache and triggers rescale
        new_pixmap = QPixmap(800, 600)
        new_pixmap.fill(QColor("#4477aa"))
        win.background_pixmap = TrackingPixmap(new_pixmap)
        win._update_background_palette()
        assert len(scale_calls) == 3
    finally:
        win.close()
        if win.p is not None:
            win.p.terminate()


def test_meter_epsilon_gating_skips_redundant_repaints(qt_app):
    rel = RelativeMeter()
    with patch.object(rel, "update") as mock_upd:
        rel.set_value(0.0, active=False)
        assert mock_upd.call_count == 0
        rel.set_value(10.0, active=True)
        assert mock_upd.call_count == 1
        rel.set_value(10.02, active=True)
        assert mock_upd.call_count == 1
        rel.set_value(10.5, active=True)
        assert mock_upd.call_count == 2

    lin = LinearMeter()
    with patch.object(lin, "update") as mock_upd:
        lin.set_value(0.0, active=False)
        assert mock_upd.call_count == 0
        lin.set_value(2.0, active=True)
        assert mock_upd.call_count == 1
        lin.set_value(2.01, active=True)
        assert mock_upd.call_count == 1
        lin.set_value(2.5, active=True)
        assert mock_upd.call_count == 2

    breath = BreathinessMeter()
    with patch.object(breath.hnr_label, "setText") as mock_hnr_txt:
        breath.set_metrics(None, None, active=False)
        assert mock_hnr_txt.call_count == 0
        breath.set_metrics(18.0, -22.0, active=True)
        assert mock_hnr_txt.call_count == 1
        breath.set_metrics(18.02, -22.01, active=True)
        assert mock_hnr_txt.call_count == 1
        breath.set_metrics(19.0, -21.0, active=True)
        assert mock_hnr_txt.call_count == 2

    lvl = InputLevelMeter()
    with patch.object(lvl, "update") as mock_upd:
        lvl.reset()
        assert mock_upd.call_count == 0
        lvl.update_level(0.05, 0.10, active=True, now=1.0)
        assert mock_upd.call_count == 1
        lvl.update_level(0.05001, 0.10001, active=True, now=1.0)
        assert mock_upd.call_count == 1
        lvl.update_level(0.15, 0.25, active=True, now=1.1)
        assert mock_upd.call_count == 2


def test_recording_worker_lifecycle_backpressure_and_ordered_vad(qt_app, tmp_path):
    win = _create_isolated_window(qt_app, tmp_path)
    fake_stream = MagicMock()
    delivered_vad_chunks = []

    def _capture_vad(chunks):
        delivered_vad_chunks.extend(chunks)

    try:
        with patch("app.main.open_input_stream_with_fallback", return_value=(fake_stream, 44100, 1)), patch.object(
            win, "_configure_input_sample_rate", return_value=True
        ), patch.object(win, "_process_vad_chunks", side_effect=_capture_vad):
            assert win.start_recording() is True
            win.recording = True
            worker = win.live_dsp_worker
            assert isinstance(worker, LiveDspWorker)
            assert worker.isRunning()

            voiced_pcm = _synth_voiced_pcm(f0=160.0, sr=44100, duration_s=0.35)
            # Tag first sample of each chunk with sequential index to verify ordered VAD delivery
            expected_tags = []
            for idx in range(1, 13):
                chunk = voiced_pcm[(idx - 1) * 1024 : idx * 1024].copy()
                chunk[0] = idx
                expected_tags.append(idx)
                win._audio_callback(chunk.tobytes(), len(chunk), None, 0)
                win.update_audio_and_ui()

            # Wait up to 2s for worker to emit at least one live frame
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not any(
                np.isfinite(p) for p in win.pitch_history
            ):
                qt_app.processEvents()
                time.sleep(0.01)

            assert [int(c[0]) for c in delivered_vad_chunks] == expected_tags
            assert any(np.isfinite(p) for p in win.pitch_history)

            win.recording = False
            win.stop_recording()
            assert win.live_dsp_worker is None
            assert not worker.isRunning()
    finally:
        win.close()
        if win.p is not None:
            win.p.terminate()


def test_outlined_axes_titles_legends_vowels_and_left_axis_alignment(qt_app, tmp_path):
    wallpaper_path = tmp_path / "wallpaper.png"
    bg_img = QPixmap(320, 240)
    bg_img.fill(QColor("#e8eef5"))
    assert bg_img.save(str(wallpaper_path))

    win = _create_isolated_window(qt_app, tmp_path)
    try:
        win.baselines = {
            "vowel_a": {"f1": 720.0, "f2": 1180.0, "f3": 2500.0, "delta_f": 1150.0, "centroid": 950.0},
            "vowel_i": {"f1": 280.0, "f2": 2250.0, "f3": 3000.0, "delta_f": 1300.0, "centroid": 1350.0},
            "vowel_u": {"f1": 330.0, "f2": 850.0, "f3": 2250.0, "delta_f": 920.0, "centroid": 650.0},
            "speaking": {"f1": 500.0, "f2": 1500.0, "f3": 2500.0, "delta_f": 1050.0, "centroid": 1000.0},
        }
        win.vowel_space_plot.set_baselines(win.baselines)

        # Every axis across all 5 Live Practice plots must be OutlinedAxisItem
        all_plot_widgets = (
            win.live_plots.spec_plot,
            win.live_plots.pitch_plot,
            win.live_plots.brightness_plot,
            win.live_plots.plot_2d,
            win.vowel_space_plot.plot_widget,
        )
        for pw in all_plot_widgets:
            pi = pw.getPlotItem()
            for axis_name in ("left", "bottom", "top", "right"):
                assert isinstance(pi.getAxis(axis_name), OutlinedAxisItem)

        # Theme-aware outlines across Dark, Pink, White, Custom with and without wallpaper
        for theme_mode in ("Dark", "Pink", "White", "Custom"):
            for use_wallpaper in (False, True):
                win.settings["theme_mode"] = theme_mode
                win.settings["diagram_background_opacity"] = 30
                win.settings["background_image_path"] = str(wallpaper_path) if use_wallpaper else ""
                win._normalize_diagram_opacity()
                win._apply_theme()
                win._apply_background_image()
                qt_app.processEvents()
                win.grab()

                is_light_text = QColor(win.theme_colors["text"]).lightness() >= 128
                if is_light_text:
                    expected_plot_outline = QColor(DEFAULT_DARK_OUTLINE)
                elif use_wallpaper:
                    expected_plot_outline = QColor(255, 255, 255, 210)
                else:
                    expected_plot_outline = None

                assert win.live_plots.text_outline_color == expected_plot_outline
                assert win.vowel_space_plot.text_outline_color == expected_plot_outline

                for pw in all_plot_widgets:
                    pi = pw.getPlotItem()
                    left_ax = pi.getAxis("left")
                    assert left_ax._outline_color == expected_plot_outline
                    if expected_plot_outline is not None:
                        assert pi.titleLabel.graphicsEffect() is not None
                        assert left_ax.label.graphicsEffect() is not None
                    else:
                        assert pi.titleLabel.graphicsEffect() is None
                        assert left_ax.label.graphicsEffect() is None

                for leg in (win.live_plots.spec_legend, win.live_plots.brightness_legend):
                    assert len(leg.items) >= 2
                    for _sample, lbl in leg.items:
                        assert (lbl.graphicsEffect() is not None) == (expected_plot_outline is not None)

                for ti in win.vowel_space_plot.vowel_labels.values():
                    assert (ti.textItem.graphicsEffect() is not None) == (expected_plot_outline is not None)

                # Bottom-bar labels and breathiness meter keep crisp dark outlines over dark backdrop
                assert win.pitch_display.text_outline_color == QColor(DEFAULT_DARK_OUTLINE)
                assert win.noise_gate_value_label.text_outline_color == QColor(DEFAULT_DARK_OUTLINE)
                assert win.breathiness_meter.hnr_label.text_outline_color == QColor(DEFAULT_DARK_OUTLINE)
                if is_light_text:
                    assert win.resonance_meter.text_outline_color == QColor(DEFAULT_DARK_OUTLINE)
                else:
                    assert win.resonance_meter.text_outline_color is None

        # Verify stacked left-axis widths align vertically and pitch ticks are unclipped
        w_spec = win.live_plots.spec_plot.getPlotItem().getAxis("left").width()
        w_pitch = win.live_plots.pitch_plot.getPlotItem().getAxis("left").width()
        w_bright = win.live_plots.brightness_plot.getPlotItem().getAxis("left").width()
        assert w_spec == w_pitch == w_bright
        assert w_pitch >= 92

        probe_img = QImage(16, 16, QImage.Format_ARGB32)
        painter = QPainter(probe_img)
        try:
            pitch_ax = win.live_plots.pitch_plot.getPlotItem().getAxis("left")
            specs = pitch_ax.generateDrawSpecs(painter)
            text_specs = specs[2] if specs else []
            tick_texts = [txt for _, _, txt in text_specs]
            assert any("Hz" in txt for txt in tick_texts)
            assert all(rect.left() >= 0 for rect, _, _ in text_specs)
        finally:
            painter.end()

        # Verify no FPS regression on live plot updates (30 frames comfortably < 15 ms median)
        spec_buf = np.full((187, 258), -50.0, dtype=np.float32)
        times = win.pitch_times
        f_arr = np.full(len(times), 160.0, dtype=np.float64)
        f1_arr = np.full(len(times), 520.0, dtype=np.float64)
        f2_arr = np.full(len(times), 1520.0, dtype=np.float64)
        f3_arr = np.full(len(times), 2520.0, dtype=np.float64)
        b_arr = np.linspace(-10.0, 12.0, len(times))
        pts = [(float(i - 15), 160.0 + i) for i in range(30)]

        frame_ms = []
        for idx in range(30):
            t0 = time.perf_counter()
            win.live_plots.update_spectrogram(spec_buf, win.display_seconds, win.max_freq)
            win.live_plots.update_formants(times, f1_arr, f2_arr, f3_arr)
            win.live_plots.update_pitch(times, f_arr)
            win.live_plots.update_brightness(times, b_arr, b_arr, "relative")
            win.live_plots.update_2d(pts, win._is_in_2d_target)
            win.vowel_space_plot.set_live_formants(520.0 + idx, 1520.0 + idx)
            frame_ms.append((time.perf_counter() - t0) * 1000.0)
        assert float(np.median(frame_ms)) < 15.0
    finally:
        win.close()
        if win.p is not None:
            win.p.terminate()
