import os
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtCore import QRect, QSize, Qt
from PyQt5.QtWidgets import QApplication, QDialog, QMessageBox, QPushButton

from app.dialogs import (
    CalibrationWizard,
    DEFAULT_SETTINGS,
    MAX_WINDOW_HEIGHT,
    MAX_WINDOW_WIDTH,
    MIN_WINDOW_HEIGHT,
    MIN_WINDOW_WIDTH,
    SettingsDialog,
    TargetProfilesDialog,
)
from app.main import VoiceTrainApp


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


def _mock_screen(width=2560, height=1440):
    screen = MagicMock()
    screen.availableGeometry.return_value = QRect(0, 0, width, height)
    return screen


def test_main_window_can_resize_to_compact_and_preset_resolutions(qt_app):
    with patch.object(QMessageBox, "warning"), patch.object(
        VoiceTrainApp, "_save_settings"
    ), patch.object(VoiceTrainApp, "_get_audio_devices", return_value=[]):
        win = VoiceTrainApp()
        try:
            assert win.minimumSize() == QSize(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)
            assert win.minimumSizeHint().width() <= MIN_WINDOW_WIDTH
            assert win.minimumSizeHint().height() <= MIN_WINDOW_HEIGHT

            with patch.object(qt_app, "primaryScreen", return_value=_mock_screen(2560, 1440)):
                win._set_window_resolution(800, 600, mode="normal")
                assert win.size() == QSize(800, 600)
                assert win.settings["window_mode"] == "normal"
                assert win.resolution_actions["800x600"].isChecked()

                win._set_window_resolution(1280, 720, mode="normal")
                assert win.size() == QSize(1280, 720)
                assert win.settings["window_width"] == 1280
                assert win.settings["window_height"] == 720
                assert win.resolution_actions["1280x720"].isChecked()

                win._set_window_resolution(1920, 1080, mode="normal")
                assert win.size() == QSize(1920, 1080)
                assert win.resolution_actions["1920x1080"].isChecked()

                win._set_window_resolution(mode="maximized")
                assert bool(win.windowState() & Qt.WindowMaximized)
                assert win.settings["window_mode"] == "maximized"
                assert win.resolution_actions["maximized"].isChecked()

                win._set_window_resolution(mode="fullscreen")
                assert bool(win.windowState() & Qt.WindowFullScreen)
                assert win.settings["window_mode"] == "fullscreen"
                assert win.resolution_actions["fullscreen"].isChecked()

                win._set_window_resolution(1100, 700, mode="normal")
                assert win.size() == QSize(1100, 700)
                assert not (win.windowState() & (Qt.WindowMaximized | Qt.WindowFullScreen))
                assert not any(a.isChecked() for a in win.resolution_actions.values())

                # Verify shrinking down to minimum size works without clipping
                win.resize(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)
                qt_app.processEvents()
                assert win.size() == QSize(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)
        finally:
            win.close()
            win.p.terminate()


def test_view_menu_resolution_actions_and_splitters(qt_app):
    with patch.object(QMessageBox, "warning"), patch.object(
        VoiceTrainApp, "_save_settings"
    ), patch.object(VoiceTrainApp, "_get_audio_devices", return_value=[]):
        win = VoiceTrainApp()
        try:
            assert hasattr(win, "view_menu")
            assert hasattr(win, "resolution_menu")
            assert hasattr(win, "settings_action")
            assert win.settings_action in win.menuBar().actions()
            assert win.settings_action not in win.view_menu.actions()
            assert win.settings_action.menu() is None
            assert win.settings_action.text() == "Settings"
            assert [a.text() for a in win.menuBar().actions()] == ["View", "Settings"]
            assert not hasattr(win, "settings_button")
            assert not any(
                btn.text() == "Settings" for btn in win.findChildren(QPushButton)
            )
            with patch.object(
                SettingsDialog, "exec_", return_value=QDialog.Rejected
            ) as mock_exec:
                win.settings_action.trigger()
                mock_exec.assert_called_once()
            assert "1280x720" in win.resolution_actions
            assert "1920x1080" in win.resolution_actions
            assert "maximized" in win.resolution_actions
            assert "fullscreen" in win.resolution_actions

            with patch.object(qt_app, "primaryScreen", return_value=_mock_screen(2560, 1440)):
                win.resolution_actions["1600x900"].trigger()
                assert win.size() == QSize(1600, 900)
                assert win.settings["window_width"] == 1600
                assert win.settings["window_height"] == 900

            for attr in (
                "practice_plot_splitter",
                "practice_main_splitter",
                "recordings_splitter",
                "comparison_splitter",
            ):
                splitter = getattr(win, attr)
                assert splitter.count() >= 2
                assert not splitter.childrenCollapsible()

            win._reset_panel_sizes()
            win._open_brightness_comparison_tab()
            assert win.tabs.currentWidget() is win.advanced_tab_widget
            assert win.advanced_sections.currentWidget() is win.brightness_comparison_tab
        finally:
            win.close()
            win.p.terminate()


def test_all_dialogs_are_resizable_with_compact_minimum_sizes(qt_app):
    with patch.object(QMessageBox, "warning"), patch.object(
        VoiceTrainApp, "_save_settings"
    ), patch.object(VoiceTrainApp, "_get_audio_devices", return_value=[]):
        win = VoiceTrainApp()
        try:
            saved_settings = dict(DEFAULT_SETTINGS)
            saved_settings.update({
                "settings_dialog_width": 620,
                "settings_dialog_height": 540,
                "target_profiles_dialog_width": 660,
                "target_profiles_dialog_height": 460,
                "calibration_wizard_width": 520,
                "calibration_wizard_height": 440,
            })

            with patch.object(qt_app, "primaryScreen", return_value=_mock_screen(2560, 1440)):
                settings_dlg = SettingsDialog(saved_settings, win, audio_devices=[])
                profiles_dlg = TargetProfilesDialog([], "Default", saved_settings, win)
                wizard_dlg = CalibrationWizard(
                    win.p, win.sample_rate, win.chunk_size, saved_settings, win.baselines, win
                )
            try:
                assert settings_dlg.size() == QSize(620, 540)
                assert profiles_dlg.size() == QSize(660, 460)
                assert wizard_dlg.size() == QSize(520, 440)

                for dlg in (settings_dlg, profiles_dlg, wizard_dlg):
                    assert dlg.isSizeGripEnabled()
                    assert bool(dlg.windowFlags() & Qt.WindowMaximizeButtonHint)
                    assert dlg.minimumSizeHint().width() <= 520

                    min_size = dlg.minimumSize()
                    dlg.resize(min_size)
                    qt_app.processEvents()
                    assert dlg.size() == min_size

                    dlg.resize(min_size.width() + 200, min_size.height() + 180)
                    qt_app.processEvents()
                    assert dlg.width() == min_size.width() + 200
                    assert dlg.height() == min_size.height() + 180
            finally:
                settings_dlg.close()
                profiles_dlg.close()
                wizard_dlg.close()
        finally:
            win.close()
            win.p.terminate()


def test_settings_dialog_resolution_picker_sync_and_defaults(qt_app):
    with patch.object(QMessageBox, "warning"), patch.object(
        VoiceTrainApp, "_save_settings"
    ), patch.object(VoiceTrainApp, "_get_audio_devices", return_value=[]):
        win = VoiceTrainApp()
        try:
            win.resize(760, 540)
            dlg = SettingsDialog(dict(DEFAULT_SETTINGS), win, audio_devices=[], initial_tab=1)
            try:
                assert dlg.tabs.currentIndex() == 1
                assert dlg.window_width_spin.minimum() == MIN_WINDOW_WIDTH
                assert dlg.window_width_spin.maximum() == MAX_WINDOW_WIDTH
                assert dlg.window_height_spin.minimum() == MIN_WINDOW_HEIGHT
                assert dlg.window_height_spin.maximum() == MAX_WINDOW_HEIGHT

                # Preset selection updates dimensions
                idx_fhd = dlg.window_resolution_combo.findData("1920x1080")
                dlg.window_resolution_combo.setCurrentIndex(idx_fhd)
                assert dlg.window_width_spin.value() == 1920
                assert dlg.window_height_spin.value() == 1080
                assert dlg.window_width_spin.isEnabled()

                # Editing dimensions switches preset to custom
                dlg.window_width_spin.setValue(1150)
                assert dlg.window_resolution_combo.currentData() == "custom"
                assert dlg.get_settings()["window_mode"] == "normal"
                assert dlg.get_settings()["window_width"] == 1150

                # Maximized/fullscreen disable spinboxes and emit matching window_mode
                idx_max = dlg.window_resolution_combo.findData("maximized")
                dlg.window_resolution_combo.setCurrentIndex(idx_max)
                assert not dlg.window_width_spin.isEnabled()
                assert not dlg.window_height_spin.isEnabled()
                assert dlg.get_settings()["window_mode"] == "maximized"

                # Use Current Window Size pulls parent's size
                dlg._use_current_window_size()
                assert dlg.window_width_spin.value() == 760
                assert dlg.window_height_spin.value() == 540
                assert dlg.window_resolution_combo.currentData() == "custom"

                # Restore defaults resets to 1380x880 normal
                dlg._restore_defaults()
                restored = dlg.get_settings()
                assert restored["window_width"] == DEFAULT_SETTINGS["window_width"]
                assert restored["window_height"] == DEFAULT_SETTINGS["window_height"]
                assert restored["window_mode"] == DEFAULT_SETTINGS["window_mode"]
                assert dlg.window_resolution_combo.currentData() == "1380x880"
            finally:
                dlg.close()

            # Check open_settings(initial_tab=1) opens Appearance and persists dialog size
            with patch.object(SettingsDialog, "exec_", return_value=QDialog.Rejected):
                win.open_settings(initial_tab=1)
            assert "settings_dialog_width" in win.settings
            assert "settings_dialog_height" in win.settings
        finally:
            win.close()
            win.p.terminate()
