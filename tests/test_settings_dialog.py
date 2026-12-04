import os
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtGui import QColor, QFont, QFontDatabase
from PyQt5.QtWidgets import (
    QApplication,
    QColorDialog,
    QDialog,
    QInputDialog,
    QMessageBox,
    QScrollArea,
)

from app.dialogs import DEFAULT_SETTINGS, SettingsDialog
from app.dsp import default_target_profile
from app.main import THEME_PRESETS, VoiceTrainApp


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


def test_settings_dialog_accepts_float_target_profile_values(qt_app):
    settings = dict(DEFAULT_SETTINGS)
    profile = default_target_profile(settings)
    settings["target_pitch_min"], settings["target_pitch_max"] = profile["pitch"]
    settings["target_res_min"], settings["target_res_max"] = profile["resonance"]
    settings["target_weight_min"], settings["target_weight_max"] = profile["weight"]

    dlg = SettingsDialog(settings)
    try:
        assert dlg.t_pitch_min.value() == 165
        assert dlg.t_pitch_max.value() == 255
        assert dlg.t_res_min.value() == 5
        assert dlg.t_res_max.value() == 20
        assert dlg.t_weight_min.value() == -8
        assert dlg.t_weight_max.value() == -1
        result = dlg.get_settings()
        assert result["target_pitch_min"] == 165
        assert result["target_pitch_max"] == 255
    finally:
        dlg.close()


def test_settings_dialog_rounds_floats_and_falls_back_on_invalid_values(qt_app):
    settings = dict(DEFAULT_SETTINGS)
    settings.update({
        "target_pitch_min": 165.6,
        "target_weight_min": -7.4,
        "pitch_min": 65.0,
        "diagram_background_opacity": 74.2,
        "resonance_range": "bad",
        "pitch_max": float("nan"),
        "display_seconds": None,
    })

    dlg = SettingsDialog(settings)
    try:
        assert dlg.t_pitch_min.value() == 166
        assert dlg.t_weight_min.value() == -7
        assert dlg.pitch_min_spin.value() == 65
        assert dlg.diagram_opacity_slider.value() == 74
        assert dlg.res_range_spin.value() == DEFAULT_SETTINGS["resonance_range"]
        assert dlg.pitch_max_spin.value() == DEFAULT_SETTINGS["pitch_max"]
        assert dlg.display_sec_spin.value() == DEFAULT_SETTINGS["display_seconds"]
    finally:
        dlg.close()


def test_open_settings_roundtrip_on_voice_train_app(qt_app):
    with patch.object(QMessageBox, "warning"), patch.object(
        VoiceTrainApp, "_save_settings"
    ), patch.object(VoiceTrainApp, "_get_audio_devices", return_value=[]):
        win = VoiceTrainApp()
        try:
            assert isinstance(win.settings["target_pitch_min"], float)
            with patch.object(SettingsDialog, "exec_", return_value=QDialog.Accepted):
                win.open_settings()
                win.open_settings()
            assert win.settings["target_pitch_min"] == 165.0
            assert win.settings["target_pitch_max"] == 255.0
        finally:
            win.close()
            win.p.terminate()


def test_settings_dialog_tabs_are_scrollable(qt_app):
    dlg = SettingsDialog(dict(DEFAULT_SETTINGS))
    try:
        dlg.resize(460, 420)
        qt_app.processEvents()
        for tab_idx in range(4):
            tab_widget = dlg.tabs.widget(tab_idx)
            assert isinstance(tab_widget, QScrollArea)
            assert tab_widget.widgetResizable()
        assert dlg.height() <= 450
        assert dlg.get_settings()["brightness_max_hz"] == DEFAULT_SETTINGS["brightness_max_hz"]
    finally:
        dlg.close()


def test_font_customization_contrast_modes_and_theme_letter_colors(qt_app):
    # Theme presets: Dark has white letters; White (Light) and Pink have dark letters
    assert QColor(THEME_PRESETS["Dark"]["text"]).lightness() >= 250
    assert QColor(THEME_PRESETS["White"]["text"]).lightness() < 50
    assert QColor(THEME_PRESETS["Pink"]["text"]).lightness() < 50

    settings = dict(DEFAULT_SETTINGS)
    settings.update({
        "font_family": "Consolas",
        "font_size": 13,
        "font_bold": True,
        "font_contrast_mode": "white_on_black",
    })
    dlg = SettingsDialog(settings)
    try:
        out = dlg.get_settings()
        assert out["font_family"]
        assert out["font_size"] == 13
        assert out["font_bold"] is True
        assert out["font_contrast_mode"] == "white_on_black"

        dlg.font_contrast_combo.setCurrentIndex(
            dlg.font_contrast_combo.findData("black_on_white")
        )
        assert dlg.get_settings()["font_contrast_mode"] == "black_on_white"

        dlg._restore_defaults()
        restored = dlg.get_settings()
        assert dlg.font_custom_checkbox.isChecked() is False
        assert dlg.font_family_combo.isEnabled() is False
        assert restored["font_family"] == ""
        assert restored["font_size"] == 10
        assert restored["font_bold"] is False
        assert restored["font_contrast_mode"] == "default"
    finally:
        dlg.close()

    with patch.object(QMessageBox, "warning"), patch.object(
        VoiceTrainApp, "_save_settings"
    ):
        win = VoiceTrainApp()
        try:
            win.settings["theme_mode"] = "Dark"
            win.settings["font_contrast_mode"] = "default"
            win._apply_theme()
            assert win.theme_colors["text"] == "#ffffff"

            win.settings["theme_mode"] = "White"
            win._apply_theme()
            assert QColor(win.theme_colors["text"]).lightness() < 50

            win.settings["theme_mode"] = "Pink"
            win._apply_theme()
            assert QColor(win.theme_colors["text"]).lightness() < 50

            # Outline mode strokes glyphs directly (no solid box background around labels)
            # and leaves the theme's background/surface untouched.
            win.settings["theme_mode"] = "Pink"
            win.settings["font_contrast_mode"] = "white_on_black"
            win.settings["font_size"] = 12
            win.settings["font_bold"] = True
            win.settings["font_family"] = "Arial"
            win._apply_theme()
            win._rebuild_plots()
            assert win.theme_colors["background"] == THEME_PRESETS["Pink"]["background"]
            assert win.theme_colors["surface"] == THEME_PRESETS["Pink"]["surface"]
            assert qt_app.font().pointSize() == 12
            assert qt_app.font().bold() is True
            assert "QLabel, QCheckBox { color: #ffffff; background-color: #000000;" not in qt_app.styleSheet()
            style = getattr(qt_app, "_voicetrain_outlined_style", None)
            assert style is not None
            assert style.outline_enabled is True
            assert style.fill_color == QColor("#ffffff")
            assert style.outline_color == QColor("#000000")
            assert win.resonance_meter.text_color == QColor("#ffffff")
            assert win.resonance_meter.text_outline_color == QColor("#000000")
            assert win.vowel_space_plot.text_color == QColor("#ffffff")
            assert win.vowel_space_plot.text_outline_color == QColor("#000000")
            assert win.live_plots.text_color == QColor("#ffffff")
            assert win.live_plots.text_outline_color == QColor("#000000")
            assert win.live_plots.spec_plot.getPlotItem().titleLabel.graphicsEffect() is not None
            assert win.rec_figure.axes and len(win.rec_figure.axes[0].title.get_path_effects()) > 0

            win.settings["theme_mode"] = "Dark"
            win.settings["font_contrast_mode"] = "black_on_white"
            win._apply_theme()
            win._rebuild_plots()
            assert win.theme_colors["background"] == THEME_PRESETS["Dark"]["background"]
            assert "QLabel, QCheckBox { color: #000000; background-color: #ffffff;" not in qt_app.styleSheet()
            assert style.outline_enabled is True
            assert style.fill_color == QColor("#000000")
            assert style.outline_color == QColor("#ffffff")
            assert win.resonance_meter.text_color == QColor("#000000")
            assert win.resonance_meter.text_outline_color == QColor("#ffffff")
            assert win.live_plots.text_color == QColor("#000000")
            assert win.live_plots.text_outline_color == QColor("#ffffff")
            assert win.live_plots.spec_plot.getPlotItem().titleLabel.graphicsEffect() is not None
            assert win.rec_figure.axes and len(win.rec_figure.axes[0].title.get_path_effects()) > 0

            # Restoring defaults restores the OS default font family, size, weight, and disables
            # global contrast outlines while keeping theme-aware dark outlines on dark-theme plots/meters
            win.settings["font_family"] = ""
            win.settings["font_size"] = 10
            win.settings["font_bold"] = False
            win.settings["font_contrast_mode"] = "default"
            win._apply_theme()
            win._rebuild_plots()
            assert style.outline_enabled is False
            assert win.rec_figure.axes and len(win.rec_figure.axes[0].title.get_path_effects()) == 0
            assert win.resonance_meter.text_outline_color == QColor("#0b0d14")
            assert win.vowel_space_plot.text_outline_color == QColor("#0b0d14")
            assert win.live_plots.text_outline_color == QColor("#0b0d14")
            assert win.live_plots.spec_plot.getPlotItem().titleLabel.graphicsEffect() is not None

            # White theme with dark text and no wallpaper has no plot/meter outline under default contrast
            win.settings["theme_mode"] = "White"
            win.settings["background_image_path"] = ""
            win._apply_theme()
            win._apply_background_image()
            win._rebuild_plots()
            assert win.resonance_meter.text_outline_color is None
            assert win.vowel_space_plot.text_outline_color is None
            assert win.live_plots.text_outline_color is None
            assert win.live_plots.spec_plot.getPlotItem().titleLabel.graphicsEffect() is None
            assert (
                qt_app.font().family()
                == QFontDatabase.systemFont(QFontDatabase.GeneralFont).family()
            )
            assert qt_app.font().pointSize() == 10
            assert qt_app.font().bold() is False
        finally:
            win.close()
            win.p.terminate()


def test_custom_appearance_presets_save_select_overwrite_and_delete(qt_app, tmp_path):
    bg_image_1 = str(tmp_path / "bg1.png")
    bg_image_2 = str(tmp_path / "bg2.png")

    dlg = SettingsDialog(dict(DEFAULT_SETTINGS))
    try:
        assert [dlg.theme_mode_combo.itemText(i) for i in range(dlg.theme_mode_combo.count())] == [
            "Dark",
            "White",
            "Pink",
            "Custom",
        ]
        assert not dlg.delete_appearance_preset_button.isEnabled()

        # Configure custom colors, font, outline, diagram opacity, and background image
        dlg.theme_mode_combo.setCurrentText("Custom")
        dlg.theme_color_values["background"] = "#102030"
        dlg.theme_color_values["surface"] = "#182838"
        dlg.theme_color_values["text"] = "#f0f8ff"
        dlg.theme_color_values["accent"] = "#ff55aa"
        for key in ("background", "surface", "text", "accent"):
            dlg._update_theme_color_button(key)
        dlg.font_custom_checkbox.setChecked(True)
        dlg.font_family_combo.setCurrentFont(QFont("Consolas"))
        expected_font_family = dlg.font_family_combo.currentFont().family()
        dlg.font_size_spin.setValue(14)
        dlg.font_bold_checkbox.setChecked(True)
        dlg.font_contrast_combo.setCurrentIndex(
            dlg.font_contrast_combo.findData("white_on_black")
        )
        dlg.diagram_opacity_slider.setValue(42)
        dlg.background_image_path_edit.setText(bg_image_1)

        with patch.object(
            QInputDialog, "getText", return_value=("Ocean Neon", True)
        ):
            dlg._save_appearance_preset()

        combo_items = [
            dlg.theme_mode_combo.itemText(i)
            for i in range(dlg.theme_mode_combo.count())
        ]
        assert combo_items == ["Dark", "White", "Pink", "Ocean Neon", "Custom"]
        assert dlg.theme_mode_combo.currentText() == "Ocean Neon"
        assert dlg.delete_appearance_preset_button.isEnabled()

        # Switching away and back restores all saved preset fields
        dlg.theme_mode_combo.setCurrentText("Dark")
        assert not dlg.delete_appearance_preset_button.isEnabled()
        dlg.diagram_opacity_slider.setValue(90)
        dlg.font_size_spin.setValue(9)
        dlg.font_bold_checkbox.setChecked(False)
        dlg.font_custom_checkbox.setChecked(False)
        dlg.font_contrast_combo.setCurrentIndex(
            dlg.font_contrast_combo.findData("default")
        )
        dlg.background_image_path_edit.clear()

        dlg.theme_mode_combo.setCurrentText("Ocean Neon")
        assert dlg.theme_color_values == {
            "background": "#102030",
            "surface": "#182838",
            "text": "#f0f8ff",
            "accent": "#ff55aa",
        }
        assert dlg.font_custom_checkbox.isChecked() is True
        assert dlg.font_family_combo.currentFont().family() == expected_font_family
        assert dlg.font_size_spin.value() == 14
        assert dlg.font_bold_checkbox.isChecked() is True
        assert dlg.font_contrast_combo.currentData() == "white_on_black"
        assert dlg.diagram_opacity_slider.value() == 42
        assert dlg.background_image_path_edit.text() == bg_image_1

        # Editing a color while a saved preset is active switches combo to Custom
        with patch.object(QColorDialog, "getColor", return_value=QColor("#224466")):
            dlg._choose_theme_color("background", "Background")
        assert dlg.theme_mode_combo.currentText() == "Custom"
        assert dlg.theme_color_values["background"] == "#224466"
        assert dlg.theme_color_values["accent"] == "#ff55aa"

        # Validation: empty and reserved names warn and do not add presets
        for bad_name in ("   ", "Dark", "white", "Custom"):
            with patch.object(
                QInputDialog, "getText", return_value=(bad_name, True)
            ), patch.object(QMessageBox, "warning") as mock_warn:
                dlg._save_appearance_preset()
                mock_warn.assert_called_once()
        assert len(dlg.appearance_presets) == 1

        # Saving while a built-in theme (Pink) is selected captures Pink's colors
        dlg.theme_mode_combo.setCurrentText("Pink")
        dlg.diagram_opacity_slider.setValue(18)
        dlg.background_image_path_edit.setText(bg_image_2)
        with patch.object(
            QInputDialog, "getText", return_value=("Glass Pink", True)
        ):
            dlg._save_appearance_preset()
        assert dlg.theme_mode_combo.currentText() == "Glass Pink"
        assert dlg.theme_color_values == THEME_PRESETS["Pink"]
        assert dlg.diagram_opacity_slider.value() == 18
        assert dlg.background_image_path_edit.text() == bg_image_2

        # Duplicate name (case-insensitive) prompts overwrite and updates in-place
        dlg.diagram_opacity_slider.setValue(55)
        with patch.object(
            QInputDialog, "getText", return_value=("glass pink", True)
        ), patch.object(
            QMessageBox, "question", return_value=QMessageBox.Yes
        ) as mock_q:
            dlg._save_appearance_preset()
            mock_q.assert_called_once()
        assert len(dlg.appearance_presets) == 2
        assert dlg.appearance_presets[1]["diagram_background_opacity"] == 55

        out = dlg.get_settings()
        assert [p["name"] for p in out["appearance_presets"]] == [
            "Ocean Neon",
            "glass pink",
        ]
        assert out["theme_mode"] == "glass pink"

        # Deleting the active preset removes it from combo and switches to Custom
        with patch.object(
            QMessageBox, "question", return_value=QMessageBox.Yes
        ) as mock_del_q:
            dlg._delete_appearance_preset()
            mock_del_q.assert_called_once()
        assert dlg.theme_mode_combo.currentText() == "Custom"
        assert [
            dlg.theme_mode_combo.itemText(i)
            for i in range(dlg.theme_mode_combo.count())
        ] == ["Dark", "White", "Pink", "Ocean Neon", "Custom"]

        # Restore defaults keeps saved presets while resetting active settings to Dark
        dlg._restore_defaults()
        restored = dlg.get_settings()
        assert restored["theme_mode"] == "Dark"
        assert restored["diagram_background_opacity"] == DEFAULT_SETTINGS["diagram_background_opacity"]
        assert [p["name"] for p in restored["appearance_presets"]] == ["Ocean Neon"]
    finally:
        dlg.close()


def test_voice_train_app_applies_and_persists_saved_appearance_preset(qt_app):
    preset = {
        "name": "Midnight Glass",
        "background": "#121622",
        "surface": "#1c2233",
        "text": "#eef4ff",
        "accent": "#7c5cff",
        "font_family": "Arial",
        "font_size": 11,
        "font_bold": True,
        "font_contrast_mode": "white_on_black",
        "diagram_background_opacity": 22,
        "background_image_path": "",
    }
    with patch.object(QMessageBox, "warning") as mock_warn, patch.object(
        VoiceTrainApp, "_save_settings"
    ), patch.object(VoiceTrainApp, "_get_audio_devices", return_value=[]):
        win = VoiceTrainApp()
        try:
            win.settings["appearance_presets"] = [dict(preset)]
            win.settings["theme_mode"] = "Midnight Glass"
            win.settings["font_family"] = preset["font_family"]
            win.settings["font_size"] = preset["font_size"]
            win.settings["font_bold"] = preset["font_bold"]
            win.settings["font_contrast_mode"] = preset["font_contrast_mode"]
            win.settings["diagram_background_opacity"] = preset["diagram_background_opacity"]
            win._normalize_diagram_opacity()
            win._apply_theme()
            win._rebuild_plots()
            mock_warn.assert_not_called()

            assert win.theme_colors["background"] == "#121622"
            assert win.theme_colors["surface"] == "#1c2233"
            assert win.theme_colors["text"] == "#eef4ff"
            assert win.theme_colors["accent"] == "#7c5cff"
            assert qt_app.font().pointSize() == 11
            assert qt_app.font().bold() is True
            assert win.live_plots.background_opacity == pytest.approx(0.22, abs=0.02)
            assert win.rec_figure.get_facecolor()[3] == pytest.approx(0.22, abs=0.02)

            with patch.object(SettingsDialog, "exec_", return_value=QDialog.Accepted):
                win.open_settings()
            assert win.settings["theme_mode"] == "Midnight Glass"
            assert [p["name"] for p in win.settings["appearance_presets"]] == [
                "Midnight Glass"
            ]
        finally:
            win.close()
            win.p.terminate()
