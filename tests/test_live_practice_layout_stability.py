import os
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtCore import QPoint, QRect, Qt
from PyQt5.QtWidgets import QApplication, QMessageBox, QSizePolicy

from app import dsp
from app.main import VoiceTrainApp


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


def _mock_screen(width=2560, height=1440):
    screen = MagicMock()
    screen.availableGeometry.return_value = QRect(0, 0, width, height)
    return screen


def _synth_voiced_pcm(f0=160.0, sr=44100, duration_s=0.35):
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 20):
        if k * f0 >= sr / 2.0 - 100.0:
            break
        sig += (0.8 ** (k - 1)) * np.sin(2.0 * np.pi * k * f0 * t)
    sig *= 0.25 / max(1e-6, float(np.max(np.abs(sig))))
    return np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)


def _create_window(qt_app, width=1380, height=880):
    with patch.object(QMessageBox, "warning"), patch.object(
        VoiceTrainApp, "_save_settings"
    ), patch.object(VoiceTrainApp, "_get_audio_devices", return_value=[]), patch.object(
        qt_app, "primaryScreen", return_value=_mock_screen(2560, 1440)
    ):
        win = VoiceTrainApp()
        win._set_window_resolution(width, height, mode="normal")
        win.show()
        qt_app.processEvents()
        return win


@pytest.mark.parametrize("diag_enabled", [False, True])
@pytest.mark.parametrize("size", [(1380, 880), (1280, 720)])
def test_live_practice_geometry_invariant_across_short_and_long_readouts(
    qt_app, size, diag_enabled
):
    win = _create_window(qt_app, *size)
    try:
        win.brightness_diagnostics_checkbox.setChecked(diag_enabled)
        qt_app.processEvents()

        # Feed very short strings
        win.resonance_display.setText("--")
        win.brightness_quality_label.setText("--")
        win.brightness_diagnostics_label.setText("--")
        win.brightness_subtitle_label.setText("--")
        win.weight_display.setText("--")
        win.melody_display.setText("--")
        win.pitch_display.setText("--")
        win.formant_display.setText("--")
        win.confidence_display.setText("--")
        qt_app.processEvents()
        win.grab()

        short_meter_rect = QRect(win.meter_widget.geometry())
        short_res_size = win.resonance_display.size()
        short_diag_h = win.brightness_diagnostics_label.height()
        short_backdrop_rect = QRect(win.bottom_backdrop_frame.geometry())
        short_canvas_rect = QRect(win.canvas.geometry())
        short_splitter_sizes = list(win.practice_main_splitter.sizes())

        # Feed very long multi-line/overflowing strings (200+ chars with newlines)
        very_long = (
            "Line 1 +24.8% (Brighter, vs spk (fallback) with extra verbose text) "
            "and way more words beyond 200 characters to test horizontal overflow.\n"
            "Line 2 ΔF 1420 Hz | Valid: 98% | Raw 1450 Hz | Med 1420 Hz | Quality: Good\n"
            "Line 3 extra line that must never expand the widget vertically"
        )
        very_long_single = (
            "Very long single-line diagnostic readout: " + " | ".join(["Metric=1234.5 Hz"] * 15)
        )
        win.resonance_display.setText(very_long)
        win.brightness_quality_label.setText(very_long_single)
        win.brightness_diagnostics_label.setText(very_long_single)
        win.brightness_subtitle_label.setText(very_long_single)
        win.weight_display.setText(very_long_single)
        win.melody_display.setText(very_long_single)
        win.pitch_display.setText(very_long_single)
        win.formant_display.setText(very_long_single)
        win.confidence_display.setText(very_long_single)
        qt_app.processEvents()
        win.grab()

        assert win.meter_widget.height() == short_meter_rect.height()
        assert win.meter_widget.geometry() == short_meter_rect
        assert win.resonance_display.size() == short_res_size
        assert win.brightness_diagnostics_label.height() == short_diag_h
        assert win.bottom_backdrop_frame.geometry() == short_backdrop_rect
        assert win.canvas.geometry() == short_canvas_rect
        assert win.practice_main_splitter.sizes() == short_splitter_sizes
    finally:
        win.close()
        if win.p is not None:
            win.p.terminate()


@pytest.mark.parametrize("metric", ["delta_f", "centroid"])
def test_live_speech_updates_never_shift_plot_or_brightness_container(qt_app, metric):
    win = _create_window(qt_app, 1380, 880)
    try:
        win.sample_rate = 44100
        win.settings["resonance_metric"] = metric
        idx = win.resonance_metric_combo.findData(metric)
        win.resonance_metric_combo.setCurrentIndex(max(0, idx))
        win.brightness_diagnostics_checkbox.setChecked(True)
        win.baselines = {
            "vowel_a": {
                "f1": 730.0,
                "f2": 1090.0,
                "f3": 2440.0,
                "pitch": 160.0,
                "centroid": 1050.0,
                "brightness_voiced_median_hz": 1050.0,
                "delta_f_hz": 1150.0,
                "weight": -4.0,
                "h1_h2_star": 2.5,
            },
            "speaking": {
                "pitch": 160.0,
                "centroid": 950.0,
                "brightness_voiced_median_hz": 950.0,
                "delta_f_hz": 1100.0,
                "weight": -4.0,
                "h1_h2_star": 2.5,
            },
        }
        qt_app.processEvents()

        idle_meter_h = win.meter_widget.height()
        idle_canvas_geom = QRect(win.canvas.geometry())
        idle_splitter = list(win.practice_main_splitter.sizes())

        voiced_pcm = _synth_voiced_pcm(f0=160.0, sr=44100, duration_s=0.35)
        for _ in range(3):
            win.update_pitch_resonance_weight(voiced_pcm)
            qt_app.processEvents()
            assert win.meter_widget.height() == idle_meter_h
            assert win.canvas.geometry() == idle_canvas_geom
            assert win.practice_main_splitter.sizes() == idle_splitter

        assert len(win.resonance_display.text().splitlines()) <= 2
        if win.resonance_meter.active:
            assert (
                "Valid:" in win.resonance_display.toolTip()
                or "Valid:" in win.brightness_diagnostics_label.text()
            )

        # Transition to silence ticks beyond hold threshold
        silence_pcm = np.zeros(int(44100 * 0.1), dtype=np.int16)
        for _ in range(win._live_display_hold_max_ticks + 3):
            win.update_pitch_resonance_weight(silence_pcm)
            qt_app.processEvents()
            assert win.meter_widget.height() == idle_meter_h
            assert win.canvas.geometry() == idle_canvas_geom
            assert win.practice_main_splitter.sizes() == idle_splitter
    finally:
        win.close()
        if win.p is not None:
            win.p.terminate()


def test_live_practice_policies_word_wrap_and_all_meters_visible(qt_app):
    win = _create_window(qt_app, 1380, 880)
    try:
        meter_rows = (
            win.noise_gate_widget,
            win.meter_widget,
            win.weight_meter_widget,
            win.breathiness_meter_widget,
            win.melody_meter_widget,
        )
        control_rows = (
            win.control_buttons_row_1_widget,
            win.control_buttons_row_2_widget,
            win.mic_profile_status_row_widget,
            win.control_readouts_row_widget,
        )
        for row in meter_rows + control_rows:
            sp = row.sizePolicy()
            assert sp.horizontalPolicy() == QSizePolicy.Expanding
            assert sp.verticalPolicy() == QSizePolicy.Fixed

        canvas_sp = win.canvas.sizePolicy()
        assert canvas_sp.horizontalPolicy() == QSizePolicy.Expanding
        assert canvas_sp.verticalPolicy() == QSizePolicy.Expanding

        for lbl in (
            win.resonance_display,
            win.weight_display,
            win.melody_display,
            win.brightness_subtitle_label,
            win.brightness_quality_label,
            win.brightness_diagnostics_label,
            win.brightness_warning_label,
            win.pitch_display,
            win.formant_display,
            win.confidence_display,
            win.baseline_profile_mismatch_label,
        ):
            assert lbl.wordWrap() is False

        assert win.brightness_diagnostics_label.sizePolicy().horizontalPolicy() == QSizePolicy.Ignored
        assert win.brightness_subtitle_label.sizePolicy().horizontalPolicy() == QSizePolicy.Ignored

        # Verify all enabled meter bars fit inside the bottom scroll viewport without clipping
        vp_rect = win.practice_bottom_scroll.viewport().rect()
        for row in meter_rows:
            if row.isVisibleTo(win):
                top_left = row.mapTo(win.practice_bottom_scroll.viewport(), QPoint(0, 0))
                bottom_right = row.mapTo(
                    win.practice_bottom_scroll.viewport(),
                    QPoint(row.width() - 1, row.height() - 1),
                )
                assert top_left.y() >= vp_rect.top()
                assert bottom_right.y() <= vp_rect.bottom()

        assert win.canvas.height() > win.meter_widget.height()
    finally:
        win.close()
        if win.p is not None:
            win.p.terminate()
