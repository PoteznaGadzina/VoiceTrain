from collections import deque
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
import os
import platform
import threading
import zipfile

import librosa
import numpy as np
import pyaudio
import soundfile as sf
from PyQt5.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QFontDatabase, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QApplication,
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFontComboBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

if __package__:
    from .dsp import (
        BRIGHTNESS_METHODOLOGY_VERSION,
        BRIGHTNESS_MODE_VOICED,
        BRIGHTNESS_MODE_WHOLE_SPEECH,
        DEFAULT_BRIGHTNESS_MAX_HZ,
        DEFAULT_BRIGHTNESS_MIN_HZ,
        HAS_PARSELMOUTH,
        PITCH_PIPE_NOTE_NAMES,
        check_pitch_comparability,
        compute_breathiness_metrics,
        compute_corrected_h1_h2,
        compute_formant_profile,
        compute_frame_brightness,
        compute_relative_brightness,
        compute_voice_metrics,
        default_target_profile,
        estimate_pitch_yin,
        extract_calibration_brightness_baseline,
        formant_reliability,
        hz_to_midi,
        hz_to_note_name,
        load_target_profiles,
        midi_to_hz,
        periodicity_from_hnr,
        pitch_reliability,
        recommended_formant_ceiling,
        recommended_pitch_window_length,
        refine_pitch_candidate,
        save_target_profiles,
        validate_target_profile,
        validate_vowel_triangle,
    )
    from .backup import export_backup, restore_backup, validate_backup
    from .platform_support import (
        chromebook_microphone_help,
        detect_runtime_environment,
        open_input_stream_with_fallback,
    )
else:
    from dsp import (
        BRIGHTNESS_METHODOLOGY_VERSION,
        BRIGHTNESS_MODE_VOICED,
        BRIGHTNESS_MODE_WHOLE_SPEECH,
        DEFAULT_BRIGHTNESS_MAX_HZ,
        DEFAULT_BRIGHTNESS_MIN_HZ,
        HAS_PARSELMOUTH,
        PITCH_PIPE_NOTE_NAMES,
        check_pitch_comparability,
        compute_breathiness_metrics,
        compute_corrected_h1_h2,
        compute_formant_profile,
        compute_frame_brightness,
        compute_relative_brightness,
        compute_voice_metrics,
        default_target_profile,
        estimate_pitch_yin,
        extract_calibration_brightness_baseline,
        formant_reliability,
        hz_to_midi,
        hz_to_note_name,
        load_target_profiles,
        midi_to_hz,
        periodicity_from_hnr,
        pitch_reliability,
        recommended_formant_ceiling,
        recommended_pitch_window_length,
        refine_pitch_candidate,
        save_target_profiles,
        validate_target_profile,
        validate_vowel_triangle,
    )
    from backup import export_backup, restore_backup, validate_backup
    from platform_support import (
        chromebook_microphone_help,
        detect_runtime_environment,
        open_input_stream_with_fallback,
    )


MIN_WINDOW_WIDTH = 640
MIN_WINDOW_HEIGHT = 480
MAX_WINDOW_WIDTH = 7680
MAX_WINDOW_HEIGHT = 4320

WINDOW_RESOLUTION_PRESETS = (
    ("800x600", "800 × 600 (Compact)", 800, 600),
    ("1024x640", "1024 × 640", 1024, 640),
    ("1280x720", "1280 × 720 (HD)", 1280, 720),
    ("1366x768", "1366 × 768 (Chromebook / Laptop)", 1366, 768),
    ("1380x880", "1380 × 880 (Default)", 1380, 880),
    ("1600x900", "1600 × 900 (HD+)", 1600, 900),
    ("1920x1080", "1920 × 1080 (Full HD)", 1920, 1080),
    ("2560x1440", "2560 × 1440 (QHD)", 2560, 1440),
    ("maximized", "Maximized", None, None),
    ("fullscreen", "Full Screen", None, None),
    ("custom", "Custom", None, None),
)


def make_dialog_resizable(dialog, min_width, min_height, width, height):
    """Enable resize grip, maximize button, compact minimum size, and clamped initial size."""
    dialog.setWindowFlags(dialog.windowFlags() | Qt.WindowMaximizeButtonHint)
    dialog.setSizeGripEnabled(True)
    min_w = int(min_width)
    min_h = int(min_height)
    dialog.setMinimumSize(min_w, min_h)
    target_w = max(min_w, int(round(float(width))))
    target_h = max(min_h, int(round(float(height))))
    app = QApplication.instance()
    screen = app.primaryScreen() if app is not None else None
    if screen is not None:
        avail = screen.availableGeometry()
        if avail.width() >= min_w:
            target_w = min(target_w, avail.width())
        if avail.height() >= min_h:
            target_h = min(target_h, avail.height())
    dialog.resize(target_w, target_h)


THEME_PRESETS = {
    "Dark": {
        "background": "#171c24",
        "surface": "#202833",
        "text": "#ffffff",
        "accent": "#4cc9f0",
    },
    "White": {
        "background": "#f3f5f8",
        "surface": "#ffffff",
        "text": "#111111",
        "accent": "#2563a6",
    },
    "Pink": {
        "background": "#fff0f6",
        "surface": "#ffe0ed",
        "text": "#1a1015",
        "accent": "#d63384",
    },
}
BUILTIN_THEME_NAMES = ("Dark", "White", "Pink")
RESERVED_THEME_NAMES = frozenset({"dark", "white", "pink", "custom", "light"})


DEFAULT_SETTINGS = {
    "pitch_min": 65,
    "pitch_max": 450,
    "resonance_range": 30,
    "resonance_smoothing": 6,
    "resonance_metric": "delta_f",
    "brightness_mode": BRIGHTNESS_MODE_VOICED,
    "brightness_min_hz": int(DEFAULT_BRIGHTNESS_MIN_HZ),
    "brightness_max_hz": int(DEFAULT_BRIGHTNESS_MAX_HZ),
    "brightness_smoothing": 7,
    "brightness_graph_scale": "relative",
    "brightness_ref_mode": "Ref: Speaking",
    "show_brightness_graph": True,
    "show_brightness_diagnostics": False,
    "weight_range": 10,
    "melody_max": 6.0,
    "formant_ceiling": 5500,
    "display_seconds": 3,
    "trail_seconds": 2.5,
    "show_spectrogram": True,
    "show_formants": True,
    "show_pitch": True,
    "show_2d": True,
    "show_vowel_space": True,
    "show_meter": True,
    "show_weight_meter": True,
    "show_melody_meter": True,
    "layout_2d_side": "Right",  # "Right", "Left", "Bottom"
    "layout_stack_order": "Spectrogram Top",  # "Spectrogram Top", "Pitch Top"
    "reading_prompt_position": "Top",
    "background_image_path": "",
    "theme_mode": "Dark",
    "custom_theme_background": "#171c24",
    "custom_theme_surface": "#202833",
    "custom_theme_text": "#ffffff",
    "custom_theme_accent": "#4cc9f0",
    "font_family": "",
    "font_size": 10,
    "font_bold": False,
    "font_contrast_mode": "default",
    "diagram_background_opacity": 30,
    "appearance_presets": [],
    "show_target_zones": True,
    "target_pitch_min": 165,
    "target_pitch_max": 255,
    "target_res_min": 5,
    "target_res_max": 20,
    "target_weight_min": -8,
    "target_weight_max": -1,
    "target_melody_min": 1.8,
    "target_melody_max": 4.0,
    "input_device_index": None,
    "output_device_index": None,
    "noise_gate_threshold": 0.012,
    "consistency_window_s": 3,
    "minimum_pitch_reliability": 0.35,
    "minimum_formant_reliability": 0.35,
    "show_advanced_analysis": True,
    "formant_smoothing_frames": 3,
    "reject_invalid_frames": True,
    "analysis_frame_ms": 46,
    "analysis_hop_ms": 12,
    "formant_time_step_ms": 20,
    "formant_window_ms": 25,
    "formant_pre_emphasis_hz": 50,
    "formant_count": 5,
    "target_profiles": [],
    "active_target_profile": "Default",
    "auto_switch_calibration_profile": True,
    "window_width": 1380,
    "window_height": 880,
    "window_mode": "normal",
    "settings_dialog_width": 600,
    "settings_dialog_height": 680,
    "target_profiles_dialog_width": 780,
    "target_profiles_dialog_height": 500,
    "calibration_wizard_width": 580,
    "calibration_wizard_height": 480,
    "echo_practice_enabled": False,
    "pitch_pipe_mode": "pulse",
    "pitch_pipe_timbre": "sine",
    "pitch_pipe_glide": False,
    "pitch_pipe_hz": None,
    "rest_cue_enabled": True,
    "rest_cue_interval_min": 15,
    "capture_mode": "vad",
    "manual_record_max_seconds": 60,
}


def _safe_clamped_int(value, default, low, high):
    try:
        parsed = int(round(float(value)))
    except (TypeError, ValueError, OverflowError):
        parsed = int(default)
    return max(low, min(high, parsed))


def normalize_appearance_presets(raw_presets):
    """Return a clean, deduplicated list of custom appearance preset dicts."""
    if not isinstance(raw_presets, (list, tuple)):
        return []
    normalized = []
    seen_names = set()
    for item in raw_presets:
        if not isinstance(item, dict):
            continue
        raw_name = item.get("name")
        if not isinstance(raw_name, str):
            continue
        name = raw_name.strip()
        if not name:
            continue
        lowered = name.lower()
        if lowered in RESERVED_THEME_NAMES or lowered in seen_names:
            continue
        seen_names.add(lowered)

        preset = {"name": name}
        for color_key in ("background", "surface", "text", "accent"):
            color = QColor(str(item.get(color_key, "")))
            if not color.isValid():
                color = QColor(THEME_PRESETS["Dark"][color_key])
            preset[color_key] = color.name()

        preset["font_family"] = str(item.get("font_family") or "").strip()
        preset["font_size"] = _safe_clamped_int(
            item.get("font_size"), DEFAULT_SETTINGS["font_size"], 8, 20
        )
        preset["font_bold"] = bool(item.get("font_bold", DEFAULT_SETTINGS["font_bold"]))
        contrast_mode = str(
            item.get("font_contrast_mode", DEFAULT_SETTINGS["font_contrast_mode"])
        )
        if contrast_mode not in ("default", "white_on_black", "black_on_white"):
            contrast_mode = DEFAULT_SETTINGS["font_contrast_mode"]
        preset["font_contrast_mode"] = contrast_mode
        preset["diagram_background_opacity"] = _safe_clamped_int(
            item.get("diagram_background_opacity"),
            DEFAULT_SETTINGS["diagram_background_opacity"],
            0,
            100,
        )
        preset["background_image_path"] = str(
            item.get("background_image_path") or ""
        ).strip()
        normalized.append(preset)
    return normalized


def find_appearance_preset(presets, name):
    """Find a saved appearance preset by exact name."""
    if not isinstance(name, str) or not name.strip() or not isinstance(presets, (list, tuple)):
        return None
    for preset in presets:
        if isinstance(preset, dict) and preset.get("name") == name:
            return preset
    return None


CALIBRATION_STEPS = [
    {
        "key": "vowel_a",
        "tag": "/a/",
        "title": "Step 1 of 4 — Vowel /a/ (\"ah\")",
        "purpose": "Open vowel reference",
        "instruction": (
            "Hold a clear, wide-open, unrounded 'ah' (as in 'mama' or wide-open 'ah', "
            "not rounded toward 'oh') in your comfortable baseline voice."
        ),
        "duration_s": 2.5,
        "capture_formants": True,
    },
    {
        "key": "vowel_i",
        "tag": "/i/",
        "title": "Step 2 of 4 — Vowel /i/ (\"ee\")",
        "purpose": "High-front vowel reference",
        "instruction": "Hold a relaxed, steady 'ee' (as in 'see') in your comfortable baseline voice.",
        "duration_s": 2.5,
        "capture_formants": True,
    },
    {
        "key": "vowel_u",
        "tag": "/u/",
        "title": "Step 3 of 4 — Vowel /u/ (\"oo\")",
        "purpose": "High-back rounded vowel reference",
        "instruction": "Hold a relaxed, steady 'oo' (as in 'boot') in your comfortable baseline voice.",
        "duration_s": 2.5,
        "capture_formants": True,
    },
    {
        "key": "speaking",
        "tag": "spk",
        "title": "Step 4 of 4 — Comfortable Speech",
        "purpose": "Natural speaking reference",
        "instruction": (
            "Speak naturally in your baseline voice for 5 seconds.\n"
            "Example: \"The sun rises in the east and sets in the west every single day.\""
        ),
        "duration_s": 5.0,
        "capture_formants": False,
    },
]

# ================= Multi-Vowel Calibration Wizard =================


class CalibrationWizard(QDialog):
    def __init__(
        self,
        p_audio,
        sample_rate,
        chunk_size,
        settings,
        existing_baselines,
        parent=None,
        device_info=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Multi-Vowel Baseline Calibration Wizard")

        self.p = p_audio
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.settings = settings
        try:
            saved_w = int(round(float(self.settings.get("calibration_wizard_width", DEFAULT_SETTINGS["calibration_wizard_width"]))))
        except (TypeError, ValueError):
            saved_w = DEFAULT_SETTINGS["calibration_wizard_width"]
        try:
            saved_h = int(round(float(self.settings.get("calibration_wizard_height", DEFAULT_SETTINGS["calibration_wizard_height"]))))
        except (TypeError, ValueError):
            saved_h = DEFAULT_SETTINGS["calibration_wizard_height"]
        make_dialog_resizable(self, 400, 320, saved_w, saved_h)
        self.device_info = dict(device_info or {})
        self.device_info.setdefault("sample_rate", int(sample_rate))
        self.baselines = {k: dict(v) for k, v in existing_baselines.items() if isinstance(v, dict)}

        self.step_idx = 0
        self.recording = False
        self.stream = None
        self.audio_lock = threading.Lock()
        self.audio_chunks = deque()
        self.recorded_step_chunks = []
        self.tick_ms = 100
        self.ticks_total = 25
        self.ticks_done = 0

        self.samples_pitch = []
        self.samples_centroid = []
        self.samples_weight = []
        self.samples_h1_h2_star = []
        self.samples_f1 = []
        self.samples_f2 = []

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)

        self._build_ui()
        self._load_step(0)

    def _build_ui(self):
        layout = QVBoxLayout(self)

        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)
        content_layout.setContentsMargins(0, 0, 0, 0)

        self.title_label = QLabel()
        self.title_label.setWordWrap(True)
        self.title_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.purpose_label = QLabel()
        self.purpose_label.setWordWrap(True)
        self.purpose_label.setStyleSheet("font-style: italic;")

        self.instruction_label = QLabel()
        self.instruction_label.setWordWrap(True)
        self.instruction_label.setStyleSheet("font-size: 13px; padding: 6px 0px;")

        ceiling_row = QHBoxLayout()
        ceiling_label = QLabel("Formant Ceiling:")
        self.formant_ceiling_combo = QComboBox()
        self.formant_ceiling_combo.addItem(
            "Auto (Pitch-Aware: 5000 Hz < 165 Hz, else 5500 Hz)", None
        )
        self.formant_ceiling_combo.addItem("4500 Hz (Very deep voice)", 4500)
        self.formant_ceiling_combo.addItem("5000 Hz (Deeper / longer vocal tract)", 5000)
        self.formant_ceiling_combo.addItem("5500 Hz (Higher / shorter vocal tract)", 5500)
        self.formant_ceiling_combo.addItem("6000 Hz (Very high voice)", 6000)
        self.formant_ceiling_combo.setToolTip(
            "Upper Praat Burg frequency limit during vowel calibration. "
            "Auto picks 5000 Hz when median pitch < 165 Hz and 5500 Hz otherwise."
        )
        ceiling_row.addWidget(ceiling_label)
        ceiling_row.addWidget(self.formant_ceiling_combo, stretch=1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        self.live_label = QLabel("Ready to record this step.")
        self.live_label.setWordWrap(True)
        self.live_label.setAlignment(Qt.AlignCenter)

        self.result_group = QGroupBox("Captured Baseline for This Step")
        res_layout = QVBoxLayout(self.result_group)
        self.result_label = QLabel("Not recorded yet.")
        self.result_label.setWordWrap(True)
        res_layout.addWidget(self.result_label)

        self.record_btn = QPushButton("Record Step")
        self.record_btn.setMinimumHeight(36)
        self.record_btn.clicked.connect(self._toggle_step_recording)

        content_layout.addWidget(self.title_label)
        content_layout.addWidget(self.purpose_label)
        content_layout.addWidget(self.instruction_label)
        content_layout.addLayout(ceiling_row)
        content_layout.addWidget(self.progress_bar)
        content_layout.addWidget(self.live_label)
        content_layout.addWidget(self.record_btn)
        content_layout.addWidget(self.result_group)
        content_layout.addStretch()

        nav_layout = QHBoxLayout()
        self.back_btn = QPushButton("Back")
        self.next_btn = QPushButton("Next")
        self.finish_btn = QPushButton("Save && Finish")
        self.cancel_btn = QPushButton("Cancel")

        self.back_btn.clicked.connect(self._go_back)
        self.next_btn.clicked.connect(self._go_next)
        self.finish_btn.clicked.connect(self._finish_wizard)
        self.cancel_btn.clicked.connect(self.reject)

        nav_layout.addWidget(self.back_btn)
        nav_layout.addWidget(self.next_btn)
        nav_layout.addStretch()
        nav_layout.addWidget(self.finish_btn)
        nav_layout.addWidget(self.cancel_btn)

        layout.addWidget(SettingsDialog._wrap_scrollable(content_widget), stretch=1)
        layout.addLayout(nav_layout)

    def _selected_formant_ceiling(self):
        if not hasattr(self, "formant_ceiling_combo"):
            return None
        return self.formant_ceiling_combo.currentData()

    def get_effective_formant_ceiling(self):
        explicit = self._selected_formant_ceiling()
        if explicit is not None:
            return float(explicit)
        ceilings = [
            float(entry["formant_ceiling_hz"])
            for key in ("vowel_a", "vowel_i", "vowel_u")
            for entry in [self.baselines.get(key)]
            if isinstance(entry, dict) and entry.get("formant_ceiling_hz") is not None
        ]
        if ceilings:
            return float(np.median(ceilings))
        return None

    def _format_step_summary(self, key, capture_formants):
        data = self.baselines.get(key)
        if not data:
            return "Not recorded yet."
        parts = []
        if data.get("pitch") is not None:
            parts.append(f"Pitch: {data['pitch']:.1f} Hz")
        med_b = data.get("brightness_voiced_median_hz", data.get("centroid"))
        if med_b is not None:
            mad_b = data.get("brightness_voiced_mad_hz")
            mad_str = f" (±{mad_b:.0f} Hz)" if mad_b is not None else ""
            parts.append(f"Brightness (Voiced): {med_b:.0f} Hz{mad_str}")
        whole_b = data.get("brightness_whole_speech_median_hz")
        if whole_b is not None:
            parts.append(f"Whole-Speech: {whole_b:.0f} Hz")
        if data.get("valid_frame_percentage") is not None:
            parts.append(f"Valid: {data['valid_frame_percentage']:.0f}%")
        if data.get("weight") is not None:
            parts.append(f"Weight: {data['weight']:+.1f} dB")
        if data.get("h1_h2_star") is not None:
            parts.append(f"H1*-H2*: {data['h1_h2_star']:+.1f} dB")
        if capture_formants:
            f1 = f"{data['f1']:.0f} Hz" if data.get("f1") is not None else "--"
            f2 = f"{data['f2']:.0f} Hz" if data.get("f2") is not None else "--"
            parts.append(f"F1: {f1}")
            parts.append(f"F2: {f2}")
            if data.get("f3") is not None:
                parts.append(f"F3: {data['f3']:.0f} Hz")
            if data.get("formant_ceiling_hz") is not None:
                parts.append(f"Ceiling: {data['formant_ceiling_hz']:.0f} Hz")
        if data.get("delta_f") is not None:
            parts.append(f"ΔF: {data['delta_f']:.0f} Hz")
        summary = "  |  ".join(parts) if parts else "Not recorded yet."
        sig_q = data.get("signal_quality") if isinstance(data.get("signal_quality"), dict) else {}
        status = sig_q.get("status")
        warnings = list(sig_q.get("warnings") or [])
        if key in ("vowel_a", "vowel_i", "vowel_u"):
            tri = validate_vowel_triangle(self.baselines)
            for w in tri.get("warnings", []):
                if w not in warnings:
                    warnings.append(w)
        if status:
            summary += f"\nQuality: {status}"
            if warnings:
                summary += " — " + "; ".join(warnings)
        elif warnings:
            summary += "\nWarning: " + "; ".join(warnings)
        return summary

    def _load_step(self, idx):
        self._stop_stream()
        self.step_idx = idx
        step = CALIBRATION_STEPS[idx]

        self.title_label.setText(step["title"])
        self.purpose_label.setText(f"Purpose: {step['purpose']}")
        self.instruction_label.setText(step["instruction"])
        self.progress_bar.setValue(0)
        self.live_label.setText(
            f"Click 'Record Step' and hold/speak for {step['duration_s']:.1f}s."
        )
        self.result_label.setText(
            self._format_step_summary(step["key"], step["capture_formants"])
        )

        has_existing = step["key"] in self.baselines
        self.record_btn.setText("Re-record Step" if has_existing else "Record Step")
        self.back_btn.setEnabled(idx > 0)
        self.next_btn.setEnabled(idx < len(CALIBRATION_STEPS) - 1)
        self.finish_btn.setEnabled(len(self.baselines) > 0)

    def _audio_callback(self, in_data, frame_count, time_info, status):
        chunk = np.frombuffer(in_data, dtype=np.int16).copy()
        with self.audio_lock:
            self.audio_chunks.append(chunk)
            self.recorded_step_chunks.append(chunk)
            while len(self.audio_chunks) > 20:
                self.audio_chunks.popleft()
        return (None, pyaudio.paContinue)

    def _toggle_step_recording(self):
        if self.recording:
            self._stop_stream()
            self.live_label.setText("Recording cancelled. Click 'Record Step' to try again.")
            self.progress_bar.setValue(0)
            return

        step = CALIBRATION_STEPS[self.step_idx]
        with self.audio_lock:
            self.audio_chunks.clear()
            self.recorded_step_chunks.clear()

        self.samples_pitch.clear()
        self.samples_centroid.clear()
        self.samples_weight.clear()
        self.samples_h1_h2_star.clear()
        self.samples_f1.clear()
        self.samples_f2.clear()

        self.ticks_total = max(5, int(round(step["duration_s"] * 1000 / self.tick_ms)))
        self.ticks_done = 0
        self.progress_bar.setValue(0)

        if self.p is None:
            QMessageBox.information(
                self, "Audio Unavailable", "Microphone capture is not initialized."
            )
            return

        try:
            self.stream, actual_rate, _ = open_input_stream_with_fallback(
                self.p,
                self.sample_rate,
                self.chunk_size,
                self._audio_callback,
                device_index=self.settings.get("input_device_index"),
                pyaudio_module=pyaudio,
            )
            self.sample_rate = int(actual_rate)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Microphone Error",
                chromebook_microphone_help(f"Could not open input device:\n{exc}"),
            )
            self.stream = None
            return

        self.recording = True
        self.record_btn.setText("Stop Recording")
        self.back_btn.setEnabled(False)
        self.next_btn.setEnabled(False)
        self.finish_btn.setEnabled(False)
        self.timer.start(self.tick_ms)

    def _stop_stream(self):
        self.timer.stop()
        if self.stream is not None:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        self.recording = False
        step = CALIBRATION_STEPS[self.step_idx]
        self.record_btn.setText(
            "Re-record Step" if step["key"] in self.baselines else "Record Step"
        )
        self.back_btn.setEnabled(self.step_idx > 0)
        self.next_btn.setEnabled(self.step_idx < len(CALIBRATION_STEPS) - 1)
        self.finish_btn.setEnabled(len(self.baselines) > 0)

    def _on_tick(self):
        with self.audio_lock:
            chunks = list(self.audio_chunks)

        if chunks:
            audio = np.concatenate(chunks)
            frame_len = max(
                512,
                int(round(self.sample_rate * float(self.settings.get("analysis_frame_ms", 46)) / 1000.0)),
            )
            if len(audio) >= frame_len:
                window = audio[-frame_len:].astype(np.float32) / 32768.0
                fmin_hz = float(self.settings.get("brightness_min_hz", DEFAULT_BRIGHTNESS_MIN_HZ))
                fmax_hz = float(self.settings.get("brightness_max_hz", DEFAULT_BRIGHTNESS_MAX_HZ))
                noise_gate = float(self.settings.get("noise_gate_threshold", 0.012))
                b_res = compute_frame_brightness(
                    window,
                    self.sample_rate,
                    fmin_hz=fmin_hz,
                    fmax_hz=fmax_hz,
                    noise_gate_rms=noise_gate,
                    mode=BRIGHTNESS_MODE_VOICED,
                )
                if b_res["clipped"]:
                    self.live_label.setText("Warning: Audio clipping detected — step back slightly!")
                elif b_res["valid"]:
                    centroid = b_res["centroid_hz"]
                    pitch_txt = "--"
                    pitch_win_len = recommended_pitch_window_length(
                        self.sample_rate, self.settings["pitch_min"]
                    )
                    if len(audio) >= 2048:
                        yin_len = min(len(audio), max(frame_len, pitch_win_len))
                        yin_win = audio[-yin_len:].astype(np.float32) / 32768.0
                        raw_pitch = estimate_pitch_yin(
                            yin_win,
                            self.sample_rate,
                            self.settings["pitch_min"],
                            self.settings["pitch_max"],
                        )
                        pitch, _ = refine_pitch_candidate(
                            yin_win,
                            raw_pitch,
                            self.sample_rate,
                            (self.settings["pitch_min"], self.settings["pitch_max"]),
                        )
                        if pitch is not None:
                            pitch_txt = f"{pitch:.0f} Hz"
                    self.live_label.setText(
                        f"Detecting voice — Pitch: {pitch_txt}  |  "
                        f"Brightness: {centroid:.0f} Hz ({b_res['quality_label']})"
                    )
                else:
                    self.live_label.setText(
                        f"Listening... ({b_res['rejection_reason'] or 'waiting for voice'})"
                    )

        self.ticks_done += 1
        pct = int(min(100, round((self.ticks_done / self.ticks_total) * 100)))
        self.progress_bar.setValue(pct)

        if self.ticks_done >= self.ticks_total:
            self._finish_step_capture()

    def _finish_step_capture(self):
        step = CALIBRATION_STEPS[self.step_idx]
        self._stop_stream()

        with self.audio_lock:
            recorded = list(self.recorded_step_chunks)
        if not recorded:
            self.live_label.setText("No audio captured — please try recording again.")
            QMessageBox.information(
                self,
                "Step Needs Retry",
                "No audio was captured from the microphone. Please check your device and try again.",
            )
            return

        full_audio = np.concatenate(recorded)
        result = extract_calibration_brightness_baseline(
            full_audio,
            self.sample_rate,
            step["key"],
            self.settings,
            device_info=self.device_info,
            formant_ceiling_override=self._selected_formant_ceiling(),
        )

        if not result.get("valid") or result.get("centroid") is None:
            warn_text = "\n".join(f"- {w}" for w in result.get("warnings", []))
            self.live_label.setText("Not enough clear voice detected — please re-record this step.")
            QMessageBox.information(
                self,
                "Step Needs Retry",
                "Calibration quality check failed:\n"
                + (warn_text or "- Not enough clear voiced audio was captured.")
                + "\n\nPlease re-record this step in a quiet spot without clipping.",
            )
            return

        quality_status = result.get("quality_status", "good")
        warnings = result.get("warnings") or []
        if quality_status == "retry_recommended":
            warn_text = "\n".join(f"- {w}" for w in warnings)
            answer = QMessageBox.question(
                self,
                "Calibration Quality Warning",
                "Quality issues were detected during this step:\n"
                f"{warn_text}\n\n"
                "Re-recording is recommended for a reliable baseline. Repeat this step now?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if answer == QMessageBox.Yes:
                self.live_label.setText("Please re-record this step for a cleaner baseline.")
                return

        entry = {
            key: value
            for key, value in result.items()
            if key not in ("valid", "quality_status", "warnings")
        }
        if not step["capture_formants"]:
            entry.pop("f1", None)
            entry.pop("f2", None)
            entry.pop("f3", None)

        preview_baselines = dict(self.baselines)
        preview_baselines[step["key"]] = entry
        tri = validate_vowel_triangle(preview_baselines)
        tri_warnings = list(tri.get("warnings") or [])
        if step["key"] == "vowel_a" and tri.get("a_f1_too_low"):
            warn_text = "\n".join(f"- {w}" for w in tri_warnings)
            answer = QMessageBox.question(
                self,
                "Low /a/ F1 Detected",
                f"{warn_text}\n\nRe-record /a/ now?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if answer == QMessageBox.Yes:
                self.live_label.setText(
                    "Please re-record /a/ with a wider, unrounded 'ah' (or lower Formant Ceiling)."
                )
                return
        elif step["key"] == "vowel_i" and tri.get("i_invalid"):
            warn_text = "\n".join(f"- {w}" for w in tri_warnings)
            answer = QMessageBox.question(
                self,
                "Check /i/ Calibration",
                f"{warn_text}\n\nRe-record /i/ now?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if answer == QMessageBox.Yes:
                self.live_label.setText(
                    "Please re-record /i/ with a tighter, brighter 'ee' (not 'eh')."
                )
                return
        elif step["key"] == "vowel_u" and tri.get("u_invalid"):
            warn_text = "\n".join(f"- {w}" for w in tri_warnings)
            answer = QMessageBox.question(
                self,
                "Check /u/ Calibration",
                f"{warn_text}\n\nRe-record /u/ now?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if answer == QMessageBox.Yes:
                self.live_label.setText(
                    "Please re-record /u/ with a rounded, back 'oo' (as in 'boot')."
                )
                return
        elif step["key"] in ("vowel_a", "vowel_u") and (
            tri.get("au_too_close") or tri.get("collapsed")
        ):
            warn_text = "\n".join(f"- {w}" for w in tri_warnings)
            answer = QMessageBox.question(
                self,
                "Collapsed Vowel Triangle Warning",
                f"{warn_text}\n\nRe-record {step['tag']} now?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if answer == QMessageBox.Yes:
                self.live_label.setText(
                    "Please re-record this vowel (or lower Formant Ceiling) to separate /a/ and /u/."
                )
                return

        self.baselines[step["key"]] = entry
        self.result_label.setText(
            self._format_step_summary(step["key"], step["capture_formants"])
        )
        if warnings or (step["key"] in ("vowel_a", "vowel_i", "vowel_u") and tri_warnings):
            self.live_label.setText(
                "Captured with warnings — click Re-record to improve or Next to continue."
            )
        elif self.step_idx == len(CALIBRATION_STEPS) - 1:
            self.live_label.setText("All steps complete! Click 'Save & Finish' to apply.")
        else:
            self.live_label.setText("Captured! Click Next to continue or Re-record to redo.")
        self.record_btn.setText("Re-record Step")
        self.finish_btn.setEnabled(True)

    def _go_back(self):
        if self.step_idx > 0:
            self._load_step(self.step_idx - 1)

    def _go_next(self):
        if self.step_idx < len(CALIBRATION_STEPS) - 1:
            self._load_step(self.step_idx + 1)

    def _finish_wizard(self):
        self._stop_stream()
        if not self.baselines:
            QMessageBox.warning(self, "No Data", "Please record at least one baseline step.")
            return
        tri = validate_vowel_triangle(self.baselines)
        if not tri.get("valid", True):
            warn_text = "\n".join(f"- {w}" for w in tri.get("warnings", []))
            answer = QMessageBox.question(
                self,
                "Vowel Triangle Warning",
                "Your calibrated vowel triangle has potential tracking issues:\n"
                f"{warn_text}\n\nSave calibration anyway?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        self.accept()

    def get_baselines(self):
        return self.baselines

    def reject(self):
        self._stop_stream()
        super().reject()

    def closeEvent(self, event):
        self._stop_stream()
        event.accept()


# ================= Target Profile Management =================


class TargetProfilesDialog(QDialog):
    PROFILE_FIELDS = (
        ("pitch", "Pitch (Hz)", 0, 1500),
        ("resonance", "Resonance shift (%)", -100, 100),
        ("weight", "Vocal-weight proxy (dB)", -100, 100),
        ("hnr", "HNR (dB)", -30, 60),
        ("cpp", "CPP (dB)", 0, 40),
        ("consistency", "Consistency variation (%)", 0, 100),
        ("target_percentage", "Time in target (%)", 0, 100),
    )

    def __init__(self, profiles, active_name, settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Target Profiles")
        self.settings = dict(settings) if isinstance(settings, dict) else {}
        try:
            saved_w = int(round(float(self.settings.get("target_profiles_dialog_width", DEFAULT_SETTINGS["target_profiles_dialog_width"]))))
        except (TypeError, ValueError):
            saved_w = DEFAULT_SETTINGS["target_profiles_dialog_width"]
        try:
            saved_h = int(round(float(self.settings.get("target_profiles_dialog_height", DEFAULT_SETTINGS["target_profiles_dialog_height"]))))
        except (TypeError, ValueError):
            saved_h = DEFAULT_SETTINGS["target_profiles_dialog_height"]
        make_dialog_resizable(self, 440, 360, saved_w, saved_h)
        self.profiles = [dict(profile) for profile in profiles if isinstance(profile, dict)]
        if not self.profiles:
            self.profiles = [default_target_profile(settings)]
        self._selected_index = -1

        root = QVBoxLayout(self)
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.profile_list = QListWidget()
        self.profile_list.setMinimumWidth(130)
        self.splitter.addWidget(self.profile_list)

        editor = QWidget()
        form = QFormLayout(editor)
        self.name_edit = QLineEdit()
        form.addRow("Profile name:", self.name_edit)
        self.range_controls = {}
        for key, label, minimum, maximum in self.PROFILE_FIELDS:
            row = QHBoxLayout()
            enabled = QCheckBox("Enabled")
            lower = QDoubleSpinBox()
            upper = QDoubleSpinBox()
            for spin in (lower, upper):
                spin.setRange(minimum, maximum)
                spin.setDecimals(1)
                spin.setSingleStep(1.0)
            row.addWidget(enabled)
            row.addWidget(QLabel("Min"))
            row.addWidget(lower)
            row.addWidget(QLabel("Max"))
            row.addWidget(upper)
            form.addRow(label + ":", row)
            self.range_controls[key] = (enabled, lower, upper)
        self.splitter.addWidget(SettingsDialog._wrap_scrollable(editor))
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 3)
        root.addWidget(self.splitter, stretch=1)

        active_row = QHBoxLayout()
        active_row.addWidget(QLabel("Active profile:"))
        self.active_combo = QComboBox()
        active_row.addWidget(self.active_combo, 1)
        root.addLayout(active_row)

        actions = QGridLayout()
        action_specs = (
            ("New", self._new_profile),
            ("Duplicate", self._duplicate_profile),
            ("Save Changes", self._save_current),
            ("Delete", self._delete_profile),
            ("Restore Defaults", self._restore_defaults),
            ("Import JSON", self._import_profiles),
            ("Export JSON", self._export_profiles),
        )
        for idx, (title, callback) in enumerate(action_specs):
            button = QPushButton(title)
            button.clicked.connect(callback)
            actions.addWidget(button, idx // 2, idx % 2)
        root.addLayout(actions)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.profile_list.currentRowChanged.connect(self._select_profile)
        self._refresh_profiles(str(active_name or "Default"))

    def _refresh_profiles(self, active_name=None):
        self.profile_list.blockSignals(True)
        self.profile_list.clear()
        self.active_combo.clear()
        for profile in self.profiles:
            self.profile_list.addItem(profile["name"])
            self.active_combo.addItem(profile["name"])
        self.profile_list.blockSignals(False)
        index = next(
            (i for i, profile in enumerate(self.profiles) if profile["name"] == active_name),
            0,
        )
        self.profile_list.setCurrentRow(index)

    def _save_current(self):
        if self._selected_index < 0 or self._selected_index >= len(self.profiles):
            return True
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "Invalid Profile", "Profile name cannot be empty.")
            return False
        if any(i != self._selected_index and profile["name"].casefold() == name.casefold()
               for i, profile in enumerate(self.profiles)):
            QMessageBox.warning(self, "Duplicate Name", "Profile names must be unique.")
            return False
        profile = {"name": name}
        for key, (enabled, lower, upper) in self.range_controls.items():
            if enabled.isChecked():
                if lower.value() >= upper.value():
                    QMessageBox.warning(
                        self, "Invalid Target", f"{key} minimum must be below its maximum."
                    )
                    return False
                profile[key] = [lower.value(), upper.value()]
            else:
                profile[key] = None
        self.profiles[self._selected_index] = profile
        active = self.active_combo.currentText()
        self._refresh_profiles(active)
        self.profile_list.setCurrentRow(self._selected_index)
        return True

    def _accept(self):
        if self._save_current():
            self.accept()

    def _select_profile(self, index):
        if self._selected_index >= 0 and index != self._selected_index:
            previous = self._selected_index
            self._selected_index = -1
            self._save_profile_values(previous)
        self._selected_index = index
        if index < 0 or index >= len(self.profiles):
            return
        profile = self.profiles[index]
        self.name_edit.setText(profile.get("name", ""))
        for key, (enabled, lower, upper) in self.range_controls.items():
            bounds = profile.get(key)
            enabled.setChecked(isinstance(bounds, (list, tuple)) and len(bounds) == 2)
            if enabled.isChecked():
                lower.setValue(float(bounds[0]))
                upper.setValue(float(bounds[1]))
            else:
                lower.setValue(0)
                upper.setValue(1)
        self.active_combo.setCurrentIndex(index)

    def _save_profile_values(self, index):
        if index < 0 or index >= len(self.profiles):
            return True
        name = self.name_edit.text().strip()
        if name:
            profile = {"name": name}
            for key, (enabled, lower, upper) in self.range_controls.items():
                profile[key] = [lower.value(), upper.value()] if enabled.isChecked() else None
            try:
                profile = validate_target_profile(profile)
            except ValueError as exc:
                QMessageBox.warning(self, "Invalid Profile", str(exc))
                return False
            if any(
                item != index and existing["name"].casefold() == profile["name"].casefold()
                for item, existing in enumerate(self.profiles)
            ):
                QMessageBox.warning(self, "Duplicate Name", "Profile names must be unique.")
                return False
            self.profiles[index] = profile
            item = self.profile_list.item(index)
            if item is not None:
                item.setText(name)
            self.active_combo.setItemText(index, name)
        return True

    def _restore_defaults(self):
        self.profiles = [default_target_profile(self.settings)]
        self._selected_index = -1
        self._refresh_profiles("Default")

    def _new_profile(self):
        if not self._save_current():
            return
        name, accepted = QInputDialog.getText(self, "New Target Profile", "Profile name:")
        if not accepted or not name.strip():
            return
        if any(profile["name"].casefold() == name.strip().casefold()
               for profile in self.profiles):
            QMessageBox.warning(self, "Duplicate Name", "Profile names must be unique.")
            return
        profile = default_target_profile({})
        profile["name"] = name.strip()
        self.profiles.append(profile)
        self._refresh_profiles(profile["name"])

    def _duplicate_profile(self):
        if not self._save_current():
            return
        if self._selected_index < 0:
            return
        clone = dict(self.profiles[self._selected_index])
        clone["name"] = clone["name"] + " copy"
        suffix = 2
        existing = {profile["name"].casefold() for profile in self.profiles}
        base_name = clone["name"]
        while clone["name"].casefold() in existing:
            clone["name"] = f"{base_name} {suffix}"
            suffix += 1
        self.profiles.append(clone)
        self._refresh_profiles(clone["name"])

    def _delete_profile(self):
        if not self._save_current():
            return
        if len(self.profiles) <= 1:
            QMessageBox.information(self, "Target Profiles", "At least one profile is required.")
            return
        if self._selected_index < 0:
            return
        deleted_name = self.profiles[self._selected_index]["name"]
        self.profiles.pop(self._selected_index)
        active = self.active_combo.currentText()
        if active == deleted_name:
            active = self.profiles[0]["name"]
        self._selected_index = -1
        self._refresh_profiles(active)

    def _import_profiles(self):
        if not self._save_current():
            return
        active_name = self.active_combo.currentText()
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Target Profiles", "", "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            imported = load_target_profiles(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            QMessageBox.warning(self, "Import Error", f"Could not import profiles:\n{exc}")
            return
        names = {profile["name"].casefold(): i for i, profile in enumerate(self.profiles)}
        for profile in imported:
            existing_index = names.get(profile["name"].casefold())
            if existing_index is None:
                self.profiles.append(profile)
                names[profile["name"].casefold()] = len(self.profiles) - 1
            else:
                self.profiles[existing_index] = profile
        self._refresh_profiles(active_name)

    def _export_profiles(self):
        if not self._save_current():
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Target Profiles", "voice-train-targets.json",
            "JSON Files (*.json)",
        )
        if not path:
            return
        try:
            save_target_profiles(path, self.profiles)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Export Error", f"Could not export profiles:\n{exc}")

    def get_profiles(self):
        if not self._save_current():
            return [dict(profile) for profile in self.profiles]
        return [dict(profile) for profile in self.profiles]

    def get_active_name(self):
        return self.active_combo.currentText()


def build_diagnostic_report(settings, audio_devices=None, recent_errors=None):
    """Describe active configuration without treating heuristic scores as probabilities."""
    devices = list(audio_devices or ())
    errors = list(recent_errors or ())
    packages = (
        ("librosa", "librosa", True),
        ("PyAudio", "pyaudio", True),
        ("SciPy", "scipy", True),
        ("Numba", "numba", False),
        ("Praat-Parselmouth", "praat-parselmouth", False),
        ("SoundFile", "soundfile", True),
    )
    env_info = detect_runtime_environment()
    runtime_label = (
        "ChromeOS (Crostini)"
        if env_info["is_chromeos"]
        else ("Windows" if env_info["is_windows"] else ("macOS" if env_info["is_macos"] else "Linux"))
    )
    lines = [
        "VoiceTrain diagnostic report",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Platform: {platform.platform()}",
        (
            f"Runtime: {runtime_label} | Qt QPA: {env_info['qt_qpa_platform'] or 'default'} | "
            f"Audio server: {env_info['audio_server']}"
        ),
        "",
        "Audio devices:",
    ]
    if devices:
        for device in devices:
            roles = []
            if int(device.get("input_channels", 0)) > 0:
                roles.append("input")
            if int(device.get("output_channels", 0)) > 0:
                roles.append("output")
            lines.append(
                f"- {device.get('name', 'Unknown device')} "
                f"(index {device.get('index', 'unknown')}; "
                f"{', '.join(roles) or 'no usable channels'}; "
                f"default rate {device.get('default_sample_rate_hz', 'unknown')} Hz)"
            )
    else:
        lines.append("- No audio device information available.")
    lines.extend([
        "Selected input index: "
        f"{settings.get('input_device_index') if settings.get('input_device_index') is not None else 'system default'}",
        "Selected output index: "
        f"{settings.get('output_device_index') if settings.get('output_device_index') is not None else 'system default'}",
        "",
        "DSP backends:",
        "- Pitch: librosa YIN.",
        (
            "- Formants: Praat Burg (praat-parselmouth)."
            if HAS_PARSELMOUTH
            else "- Formants: unavailable; praat-parselmouth is not installed. No substitute is used."
        ),
        (
            f"- Brightness ({BRIGHTNESS_METHODOLOGY_VERSION}): Hann-windowed linear-magnitude spectral centroid, "
            f"{settings.get('brightness_min_hz', int(DEFAULT_BRIGHTNESS_MIN_HZ))}–"
            f"{settings.get('brightness_max_hz', int(DEFAULT_BRIGHTNESS_MAX_HZ))} Hz, "
            "DC-removed, zero pre-emphasis; Voiced and Whole-Speech modes kept separate."
        ),
        "- Alignment: librosa MFCC features with constrained DTW; cost is a distance, not probability.",
        "",
        "Dependencies:",
    ])
    missing = []
    for label, module_name, required in packages:
        try:
            available = importlib.util.find_spec(module_name) is not None
        except (ImportError, ValueError):
            available = False
        distribution = "praat-parselmouth" if label == "Praat-Parselmouth" else module_name
        try:
            version = importlib.metadata.version(distribution) if available else None
        except importlib.metadata.PackageNotFoundError:
            version = None
        state = f"available{f' ({version})' if version else ''}" if available else "unavailable"
        lines.append(f"- {label}: {state}" + (" (required)" if required else " (optional)"))
        if not available:
            missing.append(label)
    if "Praat-Parselmouth" in missing:
        lines.append(
            "  Missing capability: F1/F2/F3 extraction and formant-dependent analysis."
        )
    if "Numba" in missing:
        lines.append("  Numba acceleration is unavailable; this is not an alternate pitch backend.")
    if "librosa" in missing:
        lines.append("  Missing capability: YIN pitch and MFCC-DTW analysis.")
    if "PyAudio" in missing:
        lines.append("  Missing capability: live audio capture and playback.")
    lines.extend([
        "",
        "Active processing parameters:",
        f"- Pitch range: {settings.get('pitch_min')}–{settings.get('pitch_max')} Hz.",
        f"- Brightness mode / band / smoothing: "
        f"{settings.get('brightness_mode', BRIGHTNESS_MODE_VOICED)} / "
        f"{settings.get('brightness_min_hz', int(DEFAULT_BRIGHTNESS_MIN_HZ))}–"
        f"{settings.get('brightness_max_hz', int(DEFAULT_BRIGHTNESS_MAX_HZ))} Hz / "
        f"{settings.get('brightness_smoothing', DEFAULT_SETTINGS['brightness_smoothing'])} frames.",
        f"- Noise gate: {settings.get('noise_gate_threshold', 0.012)} RMS; "
        f"minimum pitch reliability: {settings.get('minimum_pitch_reliability', 0.35)} (heuristic).",
        f"- Analysis frame/hop: {settings.get('analysis_frame_ms', 46)} / "
        f"{settings.get('analysis_hop_ms', 12)} ms.",
        f"- Formant ceiling/window/time step/count: "
        f"{settings.get('formant_ceiling')} Hz / "
        f"{settings.get('formant_window_ms', 25)} ms / "
        f"{settings.get('formant_time_step_ms', 20)} ms / "
        f"{settings.get('formant_count', 5)}.",
        f"- Formant smoothing window: {settings.get('formant_smoothing_frames', 3)} frames.",
        f"- Minimum formant reliability score: "
        f"{settings.get('minimum_formant_reliability', 0.35)} (heuristic threshold).",
        "",
        "Calibration status:",
        "- Pitch reliability: heuristic; not calibrated as probability of pitch error.",
        "- Formant reliability: heuristic; not calibrated as probability of formant error.",
        "- No natural-speech independent-reference calibration is installed.",
        f"- Active microphone profile: {settings.get('active_baseline_profile_name', 'Default')} "
        f"({settings.get('active_baseline_profile_id', 'unknown')}).",
        f"- Microphone profile match: {settings.get('baseline_profile_match_status', 'unknown')}.",
        "",
        "Supported analysis features:",
        "- Pitch contour and speech activity using librosa YIN and application voicing gates.",
        "- F1/F2/F3, vowel references, and formant-based analysis only when Praat-Parselmouth is available.",
        "- MFCC-DTW comparison and manual-anchor alignment.",
        "- Recording comparison, resonance proxy, HNR/CPP, and session summaries.",
        "",
        "Recent processing errors:",
    ])
    if errors:
        lines.extend(f"- {str(error)}" for error in errors[-20:])
    else:
        lines.append("- No processing errors recorded in this application session.")
    return "\n".join(lines)


# ================= Settings Dialog =================


class SettingsDialog(QDialog):
    def _int_setting(self, key):
        raw = self.settings.get(key, DEFAULT_SETTINGS[key])
        try:
            value = float(raw)
            if not np.isfinite(value):
                raise ValueError("Setting must be finite.")
            return int(round(value))
        except (TypeError, ValueError):
            return int(round(float(DEFAULT_SETTINGS[key])))

    def _float_setting(self, key):
        raw = self.settings.get(key, DEFAULT_SETTINGS[key])
        try:
            value = float(raw)
            if not np.isfinite(value):
                raise ValueError("Setting must be finite.")
            return value
        except (TypeError, ValueError):
            return float(DEFAULT_SETTINGS[key])

    def _bool_setting(self, key):
        return bool(self.settings.get(key, DEFAULT_SETTINGS[key]))

    @staticmethod
    def _wrap_scrollable(content_widget):
        """Wrap a tab widget inside a transparent resizable QScrollArea."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.viewport().setObjectName("settingsScrollViewport")
        scroll.viewport().setAutoFillBackground(False)
        scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; } "
            "QWidget#settingsScrollViewport { background: transparent; }"
        )
        content_widget.setObjectName("settingsScrollContent")
        content_widget.setAutoFillBackground(False)
        content_widget.setStyleSheet("#settingsScrollContent { background: transparent; }")
        scroll.setWidget(content_widget)
        return scroll

    def __init__(
        self,
        current_settings,
        parent=None,
        audio_devices=None,
        recent_errors=None,
        initial_tab=0,
    ):
        super().__init__(parent)
        self.setWindowTitle("App Settings")
        self.settings = dict(current_settings)
        self._backup_root = getattr(parent, "audio_dir", None)
        self._restored_after_import = False
        self.audio_devices = list(audio_devices or ())
        self.recent_errors = list(recent_errors or ())
        make_dialog_resizable(
            self,
            420,
            360,
            self._int_setting("settings_dialog_width"),
            self._int_setting("settings_dialog_height"),
        )

        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        tabs.setUsesScrollButtons(True)
        self.tabs = tabs
        layout.addWidget(tabs, stretch=1)

        # ================= Tab 1: General & Layout =================
        general_tab = QWidget()
        general_layout = QVBoxLayout(general_tab)

        range_group = QGroupBox("Pitch, Resonance, Formants, Weight && History")
        range_form = QFormLayout(range_group)

        self.pitch_min_spin = QSpinBox()
        self.pitch_min_spin.setRange(40, 500)
        self.pitch_min_spin.setSuffix(" Hz")
        self.pitch_min_spin.setValue(self._int_setting("pitch_min"))

        self.pitch_max_spin = QSpinBox()
        self.pitch_max_spin.setRange(150, 1200)
        self.pitch_max_spin.setSuffix(" Hz")
        self.pitch_max_spin.setValue(self._int_setting("pitch_max"))

        self.res_range_spin = QSpinBox()
        self.res_range_spin.setRange(10, 60)
        self.res_range_spin.setPrefix("±")
        self.res_range_spin.setSuffix(" %")
        self.res_range_spin.setValue(self._int_setting("resonance_range"))

        self.res_smooth_spin = QSpinBox()
        self.res_smooth_spin.setRange(1, 20)
        self.res_smooth_spin.setSuffix(" frames")
        self.res_smooth_spin.setValue(self._int_setting("resonance_smoothing"))

        self.brightness_mode_combo = QComboBox()
        self.brightness_mode_combo.addItem("Voiced Brightness (Primary)", BRIGHTNESS_MODE_VOICED)
        self.brightness_mode_combo.addItem("Whole-Speech Brightness", BRIGHTNESS_MODE_WHOLE_SPEECH)
        b_mode_idx = self.brightness_mode_combo.findData(
            str(self.settings.get("brightness_mode", DEFAULT_SETTINGS["brightness_mode"]))
        )
        self.brightness_mode_combo.setCurrentIndex(max(0, b_mode_idx))

        self.brightness_max_combo = QComboBox()
        self.brightness_max_combo.addItem("300–4000 Hz (Default)", 4000)
        self.brightness_max_combo.addItem("300–3500 Hz (Legacy)", 3500)
        b_max_idx = self.brightness_max_combo.findData(self._int_setting("brightness_max_hz"))
        self.brightness_max_combo.setCurrentIndex(max(0, b_max_idx))

        self.brightness_smooth_spin = QSpinBox()
        self.brightness_smooth_spin.setRange(1, 20)
        self.brightness_smooth_spin.setSuffix(" frames")
        self.brightness_smooth_spin.setValue(self._int_setting("brightness_smoothing"))

        self.weight_range_spin = QSpinBox()
        self.weight_range_spin.setRange(4, 25)
        self.weight_range_spin.setPrefix("±")
        self.weight_range_spin.setSuffix(" dB")
        self.weight_range_spin.setValue(self._int_setting("weight_range"))

        self.melody_max_spin = QDoubleSpinBox()
        self.melody_max_spin.setRange(2.0, 12.0)
        self.melody_max_spin.setSingleStep(0.5)
        self.melody_max_spin.setDecimals(1)
        self.melody_max_spin.setSuffix(" st")
        self.melody_max_spin.setValue(self._float_setting("melody_max"))

        self.formant_ceil_spin = QSpinBox()
        self.formant_ceil_spin.setRange(4500, 6500)
        self.formant_ceil_spin.setSingleStep(100)
        self.formant_ceil_spin.setSuffix(" Hz")
        self.formant_ceil_spin.setValue(self._int_setting("formant_ceiling"))
        self.formant_ceil_spin.setToolTip(
            "Praat Burg-analysis upper frequency limit. Adjust for recording and vocal-tract characteristics."
        )

        self.formant_smoothing_spin = QSpinBox()
        self.formant_smoothing_spin.setRange(1, 21)
        self.formant_smoothing_spin.setSingleStep(2)
        self.formant_smoothing_spin.setSuffix(" frames")
        self.formant_smoothing_spin.setValue(self._int_setting("formant_smoothing_frames"))
        self.minimum_formant_reliability_spin = QDoubleSpinBox()
        self.minimum_formant_reliability_spin.setRange(0.0, 1.0)
        self.minimum_formant_reliability_spin.setSingleStep(0.05)
        self.minimum_formant_reliability_spin.setDecimals(2)
        self.minimum_formant_reliability_spin.setValue(
            self._float_setting("minimum_formant_reliability")
        )
        self.analysis_frame_ms_spin = QSpinBox()
        self.analysis_frame_ms_spin.setRange(20, 100)
        self.analysis_frame_ms_spin.setSuffix(" ms")
        self.analysis_frame_ms_spin.setValue(self._int_setting("analysis_frame_ms"))
        self.analysis_hop_ms_spin = QSpinBox()
        self.analysis_hop_ms_spin.setRange(5, 40)
        self.analysis_hop_ms_spin.setSuffix(" ms")
        self.analysis_hop_ms_spin.setValue(self._int_setting("analysis_hop_ms"))
        self.formant_time_step_ms_spin = QSpinBox()
        self.formant_time_step_ms_spin.setRange(5, 50)
        self.formant_time_step_ms_spin.setSuffix(" ms")
        self.formant_time_step_ms_spin.setValue(
            self._int_setting("formant_time_step_ms")
        )
        self.formant_window_ms_spin = QSpinBox()
        self.formant_window_ms_spin.setRange(10, 50)
        self.formant_window_ms_spin.setSuffix(" ms")
        self.formant_window_ms_spin.setValue(
            self._int_setting("formant_window_ms")
        )
        self.formant_pre_emphasis_spin = QSpinBox()
        self.formant_pre_emphasis_spin.setRange(0, 200)
        self.formant_pre_emphasis_spin.setSuffix(" Hz")
        self.formant_pre_emphasis_spin.setValue(
            self._int_setting("formant_pre_emphasis_hz")
        )
        self.formant_count_spin = QSpinBox()
        self.formant_count_spin.setRange(3, 6)
        self.formant_count_spin.setValue(self._int_setting("formant_count"))

        self.display_sec_spin = QSpinBox()
        self.display_sec_spin.setRange(1, 15)
        self.display_sec_spin.setSuffix(" s")
        self.display_sec_spin.setValue(self._int_setting("display_seconds"))

        self.trail_sec_spin = QDoubleSpinBox()
        self.trail_sec_spin.setRange(0.5, 10.0)
        self.trail_sec_spin.setSingleStep(0.5)
        self.trail_sec_spin.setDecimals(1)
        self.trail_sec_spin.setSuffix(" s")
        self.trail_sec_spin.setValue(self._float_setting("trail_seconds"))

        range_form.addRow("Min Pitch:", self.pitch_min_spin)
        range_form.addRow("Max Pitch:", self.pitch_max_spin)
        range_form.addRow("Brightness Range:", self.res_range_spin)
        range_form.addRow("Brightness Smoothing:", self.brightness_smooth_spin)
        range_form.addRow("Brightness Mode:", self.brightness_mode_combo)
        range_form.addRow("Brightness Frequency Band:", self.brightness_max_combo)
        range_form.addRow("Smoothing (Weight):", self.res_smooth_spin)
        range_form.addRow("Weight Range:", self.weight_range_spin)
        range_form.addRow("Melody Meter Max:", self.melody_max_spin)
        range_form.addRow("Formant Ceiling (Praat):", self.formant_ceil_spin)
        range_form.addRow("Formant Smoothing:", self.formant_smoothing_spin)
        range_form.addRow("Minimum Formant Reliability:", self.minimum_formant_reliability_spin)
        range_form.addRow("Analysis Frame:", self.analysis_frame_ms_spin)
        range_form.addRow("Analysis Hop:", self.analysis_hop_ms_spin)
        range_form.addRow("Praat Time Step:", self.formant_time_step_ms_spin)
        range_form.addRow("Praat Window:", self.formant_window_ms_spin)
        range_form.addRow("Praat Pre-emphasis:", self.formant_pre_emphasis_spin)
        range_form.addRow("Praat Formant Count:", self.formant_count_spin)
        range_form.addRow("Graph History (Spec & Pitch):", self.display_sec_spin)
        range_form.addRow("2D Trail Length:", self.trail_sec_spin)
        general_layout.addWidget(range_group)

        mod_group = QGroupBox("Visible Modules")
        mod_layout = QVBoxLayout(mod_group)
        self.chk_spec = QCheckBox("Spectrogram")
        self.chk_spec.setChecked(self._bool_setting("show_spectrogram"))
        self.chk_formants = QCheckBox("Formants Overlay on Spectrogram (F1, F2, F3)")
        self.chk_formants.setChecked(self._bool_setting("show_formants"))
        self.chk_pitch = QCheckBox("Pitch Contour")
        self.chk_pitch.setChecked(self._bool_setting("show_pitch"))
        self.chk_2d = QCheckBox("2D Pitch vs. Resonance")
        self.chk_2d.setChecked(self._bool_setting("show_2d"))
        self.chk_vowel_space = QCheckBox("Vowel Space (F1 vs. F2)")
        self.chk_vowel_space.setChecked(self._bool_setting("show_vowel_space"))
        self.chk_meter = QCheckBox("Brightness Meter Bar")
        self.chk_meter.setChecked(self._bool_setting("show_meter"))
        self.chk_brightness_graph = QCheckBox("Live Brightness Graph")
        self.chk_brightness_graph.setChecked(self._bool_setting("show_brightness_graph"))
        self.chk_brightness_diagnostics = QCheckBox("Brightness Supporting Diagnostics")
        self.chk_brightness_diagnostics.setChecked(
            self._bool_setting("show_brightness_diagnostics")
        )
        self.chk_weight_meter = QCheckBox("Vocal Weight Est. Meter Bar")
        self.chk_weight_meter.setChecked(self._bool_setting("show_weight_meter"))
        self.chk_melody_meter = QCheckBox("Melody / Intonation Meter Bar")
        self.chk_melody_meter.setChecked(self._bool_setting("show_melody_meter"))
        self.chk_advanced_analysis = QCheckBox("Advanced Analysis Tab")
        self.chk_advanced_analysis.setChecked(
            self._bool_setting("show_advanced_analysis")
        )

        for chk in (
            self.chk_spec,
            self.chk_formants,
            self.chk_pitch,
            self.chk_brightness_graph,
            self.chk_2d,
            self.chk_vowel_space,
            self.chk_meter,
            self.chk_brightness_diagnostics,
            self.chk_weight_meter,
            self.chk_melody_meter,
            self.chk_advanced_analysis,
        ):
            mod_layout.addWidget(chk)
        general_layout.addWidget(mod_group)

        pos_group = QGroupBox("Module Placement")
        pos_form = QFormLayout(pos_group)
        self.combo_2d_side = QComboBox()
        self.combo_2d_side.addItems(["Right", "Left", "Bottom"])
        self.combo_2d_side.setCurrentText(
            str(self.settings.get("layout_2d_side", DEFAULT_SETTINGS["layout_2d_side"]))
        )

        self.combo_stack = QComboBox()
        self.combo_stack.addItems(["Spectrogram Top", "Pitch Top"])
        self.combo_stack.setCurrentText(
            str(self.settings.get("layout_stack_order", DEFAULT_SETTINGS["layout_stack_order"]))
        )

        self.combo_prompt_position = QComboBox()
        self.combo_prompt_position.addItems(["Top", "Bottom"])
        self.combo_prompt_position.setCurrentText(
            str(
                self.settings.get(
                    "reading_prompt_position",
                    DEFAULT_SETTINGS["reading_prompt_position"],
                )
            )
        )

        pos_form.addRow("2D Plot Position:", self.combo_2d_side)
        pos_form.addRow("Main Stack Order:", self.combo_stack)
        pos_form.addRow("Reading Prompts Position:", self.combo_prompt_position)
        general_layout.addWidget(pos_group)
        general_layout.addStretch()

        tabs.addTab(self._wrap_scrollable(general_tab), "General && Layout")

        appearance_tab = QWidget()
        appearance_layout = QVBoxLayout(appearance_tab)

        window_group = QGroupBox("Window Size && Resolution")
        window_form = QFormLayout(window_group)

        self.window_resolution_combo = QComboBox()
        for key, label, _, _ in WINDOW_RESOLUTION_PRESETS:
            self.window_resolution_combo.addItem(label, key)

        self.window_width_spin = QSpinBox()
        self.window_width_spin.setRange(MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH)
        self.window_width_spin.setSingleStep(10)
        self.window_width_spin.setSuffix(" px")

        self.window_height_spin = QSpinBox()
        self.window_height_spin.setRange(MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT)
        self.window_height_spin.setSingleStep(10)
        self.window_height_spin.setSuffix(" px")

        win_w = max(MIN_WINDOW_WIDTH, min(MAX_WINDOW_WIDTH, self._int_setting("window_width")))
        win_h = max(MIN_WINDOW_HEIGHT, min(MAX_WINDOW_HEIGHT, self._int_setting("window_height")))
        win_mode = str(self.settings.get("window_mode", DEFAULT_SETTINGS["window_mode"]))
        self.window_width_spin.setValue(win_w)
        self.window_height_spin.setValue(win_h)

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("W:"))
        size_row.addWidget(self.window_width_spin)
        size_row.addWidget(QLabel("H:"))
        size_row.addWidget(self.window_height_spin)
        self.use_current_size_button = QPushButton("Use Current Window Size")
        self.use_current_size_button.setEnabled(parent is not None)
        self.use_current_size_button.clicked.connect(self._use_current_window_size)
        size_row.addWidget(self.use_current_size_button)

        window_form.addRow("Resolution Preset:", self.window_resolution_combo)
        window_form.addRow("Custom Dimensions:", size_row)
        self._sync_window_resolution_combo(win_w, win_h, win_mode)
        self.window_resolution_combo.currentIndexChanged.connect(
            self._on_window_resolution_preset_changed
        )
        self.window_width_spin.valueChanged.connect(self._on_window_dimensions_changed)
        self.window_height_spin.valueChanged.connect(self._on_window_dimensions_changed)
        appearance_layout.addWidget(window_group)

        self.appearance_presets = normalize_appearance_presets(
            self.settings.get("appearance_presets", [])
        )
        initial_theme_mode = str(
            self.settings.get("theme_mode", DEFAULT_SETTINGS["theme_mode"])
        )
        if initial_theme_mode == "Light":
            initial_theme_mode = "White"
        if (
            initial_theme_mode not in BUILTIN_THEME_NAMES
            and initial_theme_mode != "Custom"
            and find_appearance_preset(self.appearance_presets, initial_theme_mode) is None
        ):
            initial_theme_mode = DEFAULT_SETTINGS["theme_mode"]

        theme_group = QGroupBox("Theme && Appearance Presets")
        theme_form = QFormLayout(theme_group)
        theme_row = QHBoxLayout()
        self.theme_mode_combo = QComboBox()
        self.theme_mode_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.theme_mode_combo.setMinimumContentsLength(12)
        self.save_appearance_preset_button = QPushButton("Save Preset...")
        self.save_appearance_preset_button.setToolTip(
            "Save current colors, font, text outline, diagram transparency, and background image as a named preset."
        )
        self.save_appearance_preset_button.clicked.connect(self._save_appearance_preset)
        self.delete_appearance_preset_button = QPushButton("Delete")
        self.delete_appearance_preset_button.setToolTip(
            "Delete the selected custom appearance preset."
        )
        self.delete_appearance_preset_button.clicked.connect(
            self._delete_appearance_preset
        )
        theme_row.addWidget(self.theme_mode_combo, stretch=1)
        theme_row.addWidget(self.save_appearance_preset_button)
        theme_row.addWidget(self.delete_appearance_preset_button)
        theme_form.addRow("Theme:", theme_row)

        initial_preset = find_appearance_preset(
            self.appearance_presets, initial_theme_mode
        )
        self.theme_color_buttons = {}
        self.theme_color_values = {}
        for key, label, setting_key in (
            ("background", "Background:", "custom_theme_background"),
            ("surface", "Panels and Controls:", "custom_theme_surface"),
            ("text", "Text:", "custom_theme_text"),
            ("accent", "Accent:", "custom_theme_accent"),
        ):
            color = (
                initial_preset[key]
                if initial_preset is not None
                else str(self.settings.get(setting_key, DEFAULT_SETTINGS[setting_key]))
            )
            self.theme_color_values[key] = color
            button = QPushButton()
            button.clicked.connect(
                lambda checked=False, color_key=key, title=label.rstrip(":"):
                    self._choose_theme_color(color_key, title)
            )
            self.theme_color_buttons[key] = button
            self._update_theme_color_button(key)
            theme_form.addRow(label, button)
        self._rebuild_theme_mode_combo(selected_mode=initial_theme_mode)
        self._sync_theme_controls_enabled(self.theme_mode_combo.currentText())
        appearance_layout.addWidget(theme_group)

        font_group = QGroupBox("Font && Text Outline")
        font_form = QFormLayout(font_group)

        font_family_row = QHBoxLayout()
        saved_font_family = str(self.settings.get("font_family") or "").strip()
        self.font_custom_checkbox = QCheckBox("Custom font:")
        self.font_custom_checkbox.setChecked(bool(saved_font_family))
        self.font_family_combo = QFontComboBox()
        if saved_font_family:
            self.font_family_combo.setCurrentFont(QFont(saved_font_family))
        self.font_family_combo.setEnabled(bool(saved_font_family))
        self.font_custom_checkbox.toggled.connect(self.font_family_combo.setEnabled)
        font_family_row.addWidget(self.font_custom_checkbox)
        font_family_row.addWidget(self.font_family_combo, stretch=1)
        font_form.addRow("Font Family:", font_family_row)

        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(8, 20)
        self.font_size_spin.setSuffix(" pt")
        self.font_size_spin.setValue(
            max(8, min(20, self._int_setting("font_size")))
        )
        font_form.addRow("Font Size:", self.font_size_spin)

        self.font_bold_checkbox = QCheckBox("Bold letters")
        self.font_bold_checkbox.setChecked(self._bool_setting("font_bold"))
        font_form.addRow("Font Weight:", self.font_bold_checkbox)

        self.font_contrast_combo = QComboBox()
        self.font_contrast_combo.addItem("Theme Default", "default")
        self.font_contrast_combo.addItem(
            "White Letters with Black Outline", "white_on_black"
        )
        self.font_contrast_combo.addItem(
            "Black Letters with White Outline", "black_on_white"
        )
        contrast_idx = self.font_contrast_combo.findData(
            str(self.settings.get("font_contrast_mode", DEFAULT_SETTINGS["font_contrast_mode"]))
        )
        self.font_contrast_combo.setCurrentIndex(max(0, contrast_idx))
        font_form.addRow("Text Outline:", self.font_contrast_combo)

        appearance_layout.addWidget(font_group)

        diagram_group = QGroupBox("Diagram Background Transparency")
        diagram_layout = QFormLayout(diagram_group)
        opacity_row = QHBoxLayout()
        self.diagram_opacity_slider = QSlider(Qt.Horizontal)
        self.diagram_opacity_slider.setRange(0, 100)
        opacity = self._int_setting("diagram_background_opacity")
        self.diagram_opacity_slider.setValue(max(0, min(opacity, 100)))
        self.diagram_opacity_label = QLabel()
        self.diagram_opacity_slider.valueChanged.connect(
            self._update_diagram_opacity_label
        )
        self._update_diagram_opacity_label(self.diagram_opacity_slider.value())
        opacity_row.addWidget(self.diagram_opacity_slider, stretch=1)
        opacity_row.addWidget(self.diagram_opacity_label)
        diagram_layout.addRow("Diagram background opacity:", opacity_row)
        appearance_layout.addWidget(diagram_group)

        background_group = QGroupBox("App Background")
        background_layout = QVBoxLayout(background_group)
        background_layout.addWidget(
            QLabel("Choose an image to display behind the app's controls.")
        )
        background_row = QHBoxLayout()
        self.background_image_path_edit = QLineEdit(
            str(self.settings.get("background_image_path") or "")
        )
        self.background_image_path_edit.setReadOnly(True)
        self.background_image_path_edit.setPlaceholderText("No custom background")
        self.choose_background_button = QPushButton("Choose Image...")
        self.clear_background_button = QPushButton("Clear")
        self.choose_background_button.clicked.connect(self._choose_background_image)
        self.clear_background_button.clicked.connect(
            lambda: self.background_image_path_edit.clear()
        )
        background_row.addWidget(self.background_image_path_edit, stretch=1)
        background_row.addWidget(self.choose_background_button)
        background_row.addWidget(self.clear_background_button)
        background_layout.addLayout(background_row)
        appearance_layout.addWidget(background_group)
        self.theme_mode_combo.currentTextChanged.connect(
            self._on_theme_mode_changed
        )
        appearance_layout.addStretch()
        tabs.addTab(self._wrap_scrollable(appearance_tab), "Appearance")

        # ================= Tab 2: Custom Target Zones =================
        target_tab = QWidget()
        target_layout = QVBoxLayout(target_tab)

        self.chk_targets = QCheckBox("Show Custom Target Zones on Graphs && Meters")
        self.chk_targets.setChecked(self._bool_setting("show_target_zones"))
        target_layout.addWidget(self.chk_targets)

        preset_group = QGroupBox("Starting-Point Presets (Editable)")
        preset_row = QHBoxLayout(preset_group)
        btn_bright = QPushButton("Brighter / Higher")
        btn_andro = QPushButton("Androgynous")
        btn_dark = QPushButton("Darker / Lower")
        btn_bright.clicked.connect(
            lambda: self._apply_target_preset(175, 255, 6, 22, -8, -1, 2.0, 4.5)
        )
        btn_andro.clicked.connect(
            lambda: self._apply_target_preset(135, 185, -4, 10, -4, 3, 1.4, 3.0)
        )
        btn_dark.clicked.connect(
            lambda: self._apply_target_preset(85, 145, -22, -5, 1, 8, 0.8, 2.2)
        )
        preset_row.addWidget(btn_bright)
        preset_row.addWidget(btn_andro)
        preset_row.addWidget(btn_dark)
        target_layout.addWidget(preset_group)

        t_group = QGroupBox("Target Ranges")
        t_form = QFormLayout(t_group)

        self.t_pitch_min = QSpinBox()
        self.t_pitch_min.setRange(40, 1000)
        self.t_pitch_min.setSuffix(" Hz")
        self.t_pitch_min.setValue(self._int_setting("target_pitch_min"))

        self.t_pitch_max = QSpinBox()
        self.t_pitch_max.setRange(50, 1200)
        self.t_pitch_max.setSuffix(" Hz")
        self.t_pitch_max.setValue(self._int_setting("target_pitch_max"))

        self.t_res_min = QSpinBox()
        self.t_res_min.setRange(-60, 55)
        self.t_res_min.setSuffix(" %")
        self.t_res_min.setValue(self._int_setting("target_res_min"))

        self.t_res_max = QSpinBox()
        self.t_res_max.setRange(-55, 60)
        self.t_res_max.setSuffix(" %")
        self.t_res_max.setValue(self._int_setting("target_res_max"))

        self.t_weight_min = QSpinBox()
        self.t_weight_min.setRange(-25, 24)
        self.t_weight_min.setSuffix(" dB")
        self.t_weight_min.setValue(self._int_setting("target_weight_min"))

        self.t_weight_max = QSpinBox()
        self.t_weight_max.setRange(-24, 25)
        self.t_weight_max.setSuffix(" dB")
        self.t_weight_max.setValue(self._int_setting("target_weight_max"))

        self.t_melody_min = QDoubleSpinBox()
        self.t_melody_min.setRange(0.0, 11.5)
        self.t_melody_min.setSingleStep(0.2)
        self.t_melody_min.setDecimals(1)
        self.t_melody_min.setSuffix(" st")
        self.t_melody_min.setValue(self._float_setting("target_melody_min"))

        self.t_melody_max = QDoubleSpinBox()
        self.t_melody_max.setRange(0.5, 12.0)
        self.t_melody_max.setSingleStep(0.2)
        self.t_melody_max.setDecimals(1)
        self.t_melody_max.setSuffix(" st")
        self.t_melody_max.setValue(self._float_setting("target_melody_max"))

        t_form.addRow("Target Pitch Min:", self.t_pitch_min)
        t_form.addRow("Target Pitch Max:", self.t_pitch_max)
        t_form.addRow("Target Brightness Min:", self.t_res_min)
        t_form.addRow("Target Brightness Max:", self.t_res_max)
        t_form.addRow("Target Weight Min:", self.t_weight_min)
        t_form.addRow("Target Weight Max:", self.t_weight_max)
        t_form.addRow("Target Melody Min:", self.t_melody_min)
        t_form.addRow("Target Melody Max:", self.t_melody_max)
        target_layout.addWidget(t_group)
        target_layout.addStretch()

        tabs.addTab(self._wrap_scrollable(target_tab), "Target Zones")

        # ================= Tab 3: Audio Hardware =================
        audio_tab = QWidget()
        audio_layout = QVBoxLayout(audio_tab)
        device_group = QGroupBox("Audio Devices")
        device_form = QFormLayout(device_group)

        self.input_device_combo = QComboBox()
        self.input_device_combo.addItem("System Default", None)
        self.output_device_combo = QComboBox()
        self.output_device_combo.addItem("System Default", None)
        for device in self.audio_devices:
            index = device["index"]
            name = device["name"]
            if device["input_channels"] > 0:
                self.input_device_combo.addItem(name, index)
            if device["output_channels"] > 0:
                self.output_device_combo.addItem(name, index)

        input_index = self.input_device_combo.findData(
            self.settings.get("input_device_index")
        )
        output_index = self.output_device_combo.findData(
            self.settings.get("output_device_index")
        )
        self.input_device_combo.setCurrentIndex(max(0, input_index))
        self.output_device_combo.setCurrentIndex(max(0, output_index))
        device_form.addRow("Microphone:", self.input_device_combo)
        device_form.addRow("Playback Output:", self.output_device_combo)
        audio_layout.addWidget(device_group)

        practice_group = QGroupBox("Practice Timer && Capture")
        practice_form = QFormLayout(practice_group)
        self.rest_cue_enabled_checkbox = QCheckBox("Enable vocal rest cue banner")
        self.rest_cue_enabled_checkbox.setChecked(self._bool_setting("rest_cue_enabled"))
        self.rest_cue_interval_spin = QSpinBox()
        self.rest_cue_interval_spin.setRange(5, 60)
        self.rest_cue_interval_spin.setSuffix(" min")
        self.rest_cue_interval_spin.setValue(
            max(5, min(60, self._int_setting("rest_cue_interval_min")))
        )
        self.manual_record_max_spin = QSpinBox()
        self.manual_record_max_spin.setRange(15, 120)
        self.manual_record_max_spin.setSuffix(" s")
        self.manual_record_max_spin.setValue(
            max(15, min(120, self._int_setting("manual_record_max_seconds")))
        )
        self.auto_switch_calibration_checkbox = QCheckBox(
            "Auto-switch calibration profile when microphone changes"
        )
        self.auto_switch_calibration_checkbox.setChecked(
            self._bool_setting("auto_switch_calibration_profile")
        )
        practice_form.addRow("Rest Cue:", self.rest_cue_enabled_checkbox)
        practice_form.addRow("Rest Cue Interval (voiced time):", self.rest_cue_interval_spin)
        practice_form.addRow("Manual Record Max Duration:", self.manual_record_max_spin)
        practice_form.addRow(
            "Microphone Profiles:", self.auto_switch_calibration_checkbox
        )
        audio_layout.addWidget(practice_group)

        audio_layout.addWidget(
            QLabel("Device changes apply the next time recording or playback starts.")
        )
        audio_layout.addStretch()
        tabs.addTab(self._wrap_scrollable(audio_tab), "Audio")

        diagnostics_tab = QWidget()
        diagnostics_layout = QVBoxLayout(diagnostics_tab)
        diagnostics_intro = QLabel(
            "Diagnostics report current configuration and dependency availability. "
            "Reliability scores are heuristic quality indicators, not probabilities."
        )
        diagnostics_intro.setWordWrap(True)
        diagnostics_layout.addWidget(diagnostics_intro)
        self.diagnostics_report = QPlainTextEdit()
        self.diagnostics_report.setReadOnly(True)
        self.diagnostics_report.setPlainText(build_diagnostic_report(
            self.settings, self.audio_devices, self.recent_errors
        ))
        diagnostics_layout.addWidget(self.diagnostics_report, stretch=1)
        diagnostics_buttons = QHBoxLayout()
        refresh_diagnostics_button = QPushButton("Refresh")
        copy_diagnostics_button = QPushButton("Copy Report")
        save_diagnostics_button = QPushButton("Save Report...")
        refresh_diagnostics_button.clicked.connect(self._refresh_diagnostic_report)
        copy_diagnostics_button.clicked.connect(self._copy_diagnostic_report)
        save_diagnostics_button.clicked.connect(self._save_diagnostic_report)
        diagnostics_buttons.addWidget(refresh_diagnostics_button)
        diagnostics_buttons.addWidget(copy_diagnostics_button)
        diagnostics_buttons.addWidget(save_diagnostics_button)
        diagnostics_layout.addLayout(diagnostics_buttons)
        tabs.addTab(self._wrap_scrollable(diagnostics_tab), "Diagnostics")

        backup_tab = QWidget()
        backup_layout = QVBoxLayout(backup_tab)
        backup_layout.addWidget(QLabel(
            "Export or restore settings, calibration and target profiles, saved prompts, "
            "and practice history. Restoring first creates an automatic pre-restore backup."
        ))
        self.include_recordings_checkbox = QCheckBox(
            "Include saved audio recordings & metadata"
        )
        self.include_recordings_checkbox.setChecked(False)
        backup_layout.addWidget(self.include_recordings_checkbox)
        backup_buttons = QHBoxLayout()
        export_backup_button = QPushButton("Export Backup...")
        import_backup_button = QPushButton("Import Backup...")
        export_backup_button.clicked.connect(self._export_backup)
        import_backup_button.clicked.connect(self._import_backup)
        backup_buttons.addWidget(export_backup_button)
        backup_buttons.addWidget(import_backup_button)
        backup_buttons.addStretch(1)
        backup_layout.addLayout(backup_buttons)
        backup_layout.addStretch(1)
        tabs.addTab(self._wrap_scrollable(backup_tab), "Backup && Restore")
        if isinstance(initial_tab, int) and 0 <= initial_tab < tabs.count():
            tabs.setCurrentIndex(initial_tab)

        # --- Buttons ---
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self._restore_defaults)
        layout.addWidget(buttons)

    def _refresh_diagnostic_report(self):
        self.diagnostics_report.setPlainText(build_diagnostic_report(
            self.get_settings(), self.audio_devices, self.recent_errors
        ))

    def _export_backup(self):
        if not self._backup_root:
            QMessageBox.warning(self, "Backup", "The application data folder is unavailable.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export VoiceTrain Backup", "voicetrain-backup.zip",
            "VoiceTrain Backup (*.zip)",
        )
        if not path:
            return
        if not path.lower().endswith(".zip"):
            path += ".zip"
        try:
            result = export_backup(
                path, self._backup_root,
                include_recordings=self.include_recordings_checkbox.isChecked(),
            )
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            QMessageBox.critical(self, "Backup Failed", f"Could not export backup:\n{exc}")
            return
        QMessageBox.information(
            self, "Backup Complete",
            f"Created backup with {result['file_count']} files at:\n{result['archive_path']}",
        )

    def _import_backup(self):
        if not self._backup_root:
            QMessageBox.warning(self, "Restore", "The application data folder is unavailable.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Import VoiceTrain Backup", "", "VoiceTrain Backup (*.zip)"
        )
        if not path:
            return
        try:
            summary = validate_backup(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Invalid Backup", str(exc))
            return
        details = (
            f"Target profiles: {summary['settings_profile_count']}\n"
            f"Calibration profiles: {summary.get('calibration_profile_count', 0)}\n"
            f"Recording/metadata files: {summary['recording_file_count']}\n"
            f"Uncompressed size: {summary['uncompressed_size_bytes'] / (1024 * 1024):.1f} MiB\n\n"
            "A pre-restore backup will be created before applying these files. "
            "Continue?"
        )
        if QMessageBox.question(
            self, "Confirm Backup Restore", details,
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return
        try:
            result = restore_backup(path, self._backup_root)
            parent = self.parent()
            if parent is not None and hasattr(parent, "reload_state_after_restore"):
                parent.reload_state_after_restore()
                self.settings = dict(parent.settings)
                self._restored_after_import = True
            QMessageBox.information(
                self, "Restore Complete",
                "Backup restored. The previous data was saved to:\n"
                f"{result['pre_restore_backup']}",
            )
            if self._restored_after_import:
                self.done(QDialog.Accepted)
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            QMessageBox.critical(self, "Restore Failed", f"Could not restore backup:\n{exc}")

    def _copy_diagnostic_report(self):
        QApplication.clipboard().setText(self.diagnostics_report.toPlainText())

    def _save_diagnostic_report(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Diagnostic Report", "voicetrain-diagnostics.txt",
            "Text files (*.txt)",
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as report_file:
                report_file.write(self.diagnostics_report.toPlainText())
                report_file.write("\n")
        except OSError as exc:
            QMessageBox.warning(
                self, "Save Diagnostic Report", f"Could not save report:\n{exc}"
            )

    def _sync_window_resolution_combo(self, width, height, mode):
        if mode in ("maximized", "fullscreen"):
            target_key = mode
        else:
            target_key = "custom"
            for key, _, preset_w, preset_h in WINDOW_RESOLUTION_PRESETS:
                if preset_w == width and preset_h == height:
                    target_key = key
                    break
        idx = self.window_resolution_combo.findData(target_key)
        self.window_resolution_combo.blockSignals(True)
        self.window_resolution_combo.setCurrentIndex(max(0, idx))
        self.window_resolution_combo.blockSignals(False)
        is_normal = target_key not in ("maximized", "fullscreen")
        self.window_width_spin.setEnabled(is_normal)
        self.window_height_spin.setEnabled(is_normal)

    def _on_window_resolution_preset_changed(self):
        key = self.window_resolution_combo.currentData()
        is_normal = key not in ("maximized", "fullscreen")
        self.window_width_spin.setEnabled(is_normal)
        self.window_height_spin.setEnabled(is_normal)
        for preset_key, _, preset_w, preset_h in WINDOW_RESOLUTION_PRESETS:
            if preset_key == key and preset_w is not None and preset_h is not None:
                self.window_width_spin.blockSignals(True)
                self.window_height_spin.blockSignals(True)
                self.window_width_spin.setValue(preset_w)
                self.window_height_spin.setValue(preset_h)
                self.window_width_spin.blockSignals(False)
                self.window_height_spin.blockSignals(False)
                break

    def _on_window_dimensions_changed(self):
        self._sync_window_resolution_combo(
            self.window_width_spin.value(),
            self.window_height_spin.value(),
            "normal",
        )

    def _use_current_window_size(self):
        parent = self.parent()
        if parent is None:
            return
        if parent.isFullScreen():
            mode = "fullscreen"
            w = self.window_width_spin.value()
            h = self.window_height_spin.value()
        elif parent.isMaximized():
            mode = "maximized"
            w = self.window_width_spin.value()
            h = self.window_height_spin.value()
        else:
            mode = "normal"
            w = max(MIN_WINDOW_WIDTH, min(MAX_WINDOW_WIDTH, parent.width()))
            h = max(MIN_WINDOW_HEIGHT, min(MAX_WINDOW_HEIGHT, parent.height()))
            self.window_width_spin.blockSignals(True)
            self.window_height_spin.blockSignals(True)
            self.window_width_spin.setValue(w)
            self.window_height_spin.setValue(h)
            self.window_width_spin.blockSignals(False)
            self.window_height_spin.blockSignals(False)
        self._sync_window_resolution_combo(w, h, mode)

    def _rebuild_theme_mode_combo(self, selected_mode=None):
        target_mode = (
            selected_mode
            if selected_mode is not None
            else self.theme_mode_combo.currentText()
        )
        items = (
            list(BUILTIN_THEME_NAMES)
            + [preset["name"] for preset in self.appearance_presets]
            + ["Custom"]
        )
        self.theme_mode_combo.blockSignals(True)
        self.theme_mode_combo.clear()
        self.theme_mode_combo.addItems(items)
        if target_mode in items:
            self.theme_mode_combo.setCurrentText(target_mode)
        else:
            self.theme_mode_combo.setCurrentText(DEFAULT_SETTINGS["theme_mode"])
        self.theme_mode_combo.blockSignals(False)
        self._sync_theme_controls_enabled(self.theme_mode_combo.currentText())

    def _sync_theme_controls_enabled(self, mode):
        is_saved = find_appearance_preset(self.appearance_presets, mode) is not None
        colors_enabled = mode == "Custom" or is_saved
        for button in self.theme_color_buttons.values():
            button.setEnabled(colors_enabled)
        self.delete_appearance_preset_button.setEnabled(is_saved)

    def _apply_appearance_preset_to_controls(self, preset):
        for key in ("background", "surface", "text", "accent"):
            self.theme_color_values[key] = preset[key]
            self._update_theme_color_button(key)
        font_family = str(preset.get("font_family") or "").strip()
        self.font_custom_checkbox.setChecked(bool(font_family))
        if font_family:
            self.font_family_combo.setCurrentFont(QFont(font_family))
        else:
            self.font_family_combo.setCurrentFont(
                QFontDatabase.systemFont(QFontDatabase.GeneralFont)
            )
        self.font_family_combo.setEnabled(bool(font_family))
        self.font_size_spin.setValue(max(8, min(20, int(preset["font_size"]))))
        self.font_bold_checkbox.setChecked(bool(preset["font_bold"]))
        contrast_idx = self.font_contrast_combo.findData(preset["font_contrast_mode"])
        self.font_contrast_combo.setCurrentIndex(max(0, contrast_idx))
        self.diagram_opacity_slider.setValue(
            max(0, min(100, int(preset["diagram_background_opacity"])))
        )
        self.background_image_path_edit.setText(
            str(preset.get("background_image_path") or "")
        )

    def _on_theme_mode_changed(self, mode):
        self._sync_theme_controls_enabled(mode)
        preset = find_appearance_preset(self.appearance_presets, mode)
        if preset is not None:
            self._apply_appearance_preset_to_controls(preset)

    def _capture_current_appearance_preset(self, name):
        mode = self.theme_mode_combo.currentText()
        colors = THEME_PRESETS[mode] if mode in THEME_PRESETS else self.theme_color_values
        preset = {"name": name}
        for key in ("background", "surface", "text", "accent"):
            color = QColor(str(colors.get(key, "")))
            if not color.isValid():
                color = QColor(THEME_PRESETS["Dark"][key])
            preset[key] = color.name()
        preset["font_family"] = (
            self.font_family_combo.currentFont().family()
            if self.font_custom_checkbox.isChecked()
            else ""
        )
        preset["font_size"] = self.font_size_spin.value()
        preset["font_bold"] = self.font_bold_checkbox.isChecked()
        preset["font_contrast_mode"] = self.font_contrast_combo.currentData()
        preset["diagram_background_opacity"] = self.diagram_opacity_slider.value()
        preset["background_image_path"] = self.background_image_path_edit.text().strip()
        return preset

    def _save_appearance_preset(self):
        current_mode = self.theme_mode_combo.currentText()
        default_name = (
            current_mode
            if find_appearance_preset(self.appearance_presets, current_mode) is not None
            else ""
        )
        raw_name, ok = QInputDialog.getText(
            self,
            "Save Appearance Preset",
            "Preset name:",
            text=default_name,
        )
        if not ok:
            return
        name = raw_name.strip()
        if not name:
            QMessageBox.warning(
                self,
                "Save Appearance Preset",
                "Please enter a preset name.",
            )
            return
        if name.lower() in RESERVED_THEME_NAMES:
            QMessageBox.warning(
                self,
                "Save Appearance Preset",
                f"'{name}' is a reserved theme name. Please choose another name.",
            )
            return

        preset = self._capture_current_appearance_preset(name)
        existing_idx = next(
            (
                idx
                for idx, item in enumerate(self.appearance_presets)
                if item["name"].lower() == name.lower()
            ),
            None,
        )
        if existing_idx is not None:
            reply = QMessageBox.question(
                self,
                "Overwrite Appearance Preset",
                f"A preset named '{self.appearance_presets[existing_idx]['name']}' already exists. Overwrite it?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
            self.appearance_presets[existing_idx] = preset
        else:
            self.appearance_presets.append(preset)

        for key in ("background", "surface", "text", "accent"):
            self.theme_color_values[key] = preset[key]
            self._update_theme_color_button(key)
        self._rebuild_theme_mode_combo(selected_mode=preset["name"])

    def _delete_appearance_preset(self):
        current_mode = self.theme_mode_combo.currentText()
        preset = find_appearance_preset(self.appearance_presets, current_mode)
        if preset is None:
            return
        reply = QMessageBox.question(
            self,
            "Delete Appearance Preset",
            f"Delete appearance preset '{preset['name']}'?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        self.appearance_presets = [
            item
            for item in self.appearance_presets
            if item.get("name") != preset["name"]
        ]
        self._rebuild_theme_mode_combo(selected_mode="Custom")

    def _update_diagram_opacity_label(self, opacity):
        self.diagram_opacity_label.setText(
            f"{opacity}% opaque / {100 - opacity}% transparent"
        )

    def _choose_theme_color(self, key, title):
        selected = QColorDialog.getColor(
            QColor(self.theme_color_values[key]), self, f"Choose {title} Color"
        )
        if selected.isValid():
            self.theme_color_values[key] = selected.name()
            self._update_theme_color_button(key)
            if (
                find_appearance_preset(
                    self.appearance_presets, self.theme_mode_combo.currentText()
                )
                is not None
            ):
                self.theme_mode_combo.blockSignals(True)
                self.theme_mode_combo.setCurrentText("Custom")
                self.theme_mode_combo.blockSignals(False)
                self._sync_theme_controls_enabled("Custom")

    def _update_theme_color_button(self, key):
        color = QColor(self.theme_color_values[key])
        text_color = "#111111" if color.lightness() > 145 else "#ffffff"
        button = self.theme_color_buttons[key]
        button.setText(color.name())
        button.setStyleSheet(
            f"background-color: {color.name()}; color: {text_color}; "
            "border: 1px solid #687386; padding: 5px;"
        )

    def _choose_background_image(self):
        current_path = self.background_image_path_edit.text()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose App Background",
            current_path,
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if path:
            if QPixmap(path).isNull():
                QMessageBox.warning(
                    self,
                    "Background Image",
                    "The selected file could not be loaded as an image.",
                )
                return
            self.background_image_path_edit.setText(path)

    def _apply_target_preset(self, p_min, p_max, r_min, r_max, w_min, w_max, m_min, m_max):
        self.chk_targets.setChecked(True)
        self.t_pitch_min.setValue(int(round(float(p_min))))
        self.t_pitch_max.setValue(int(round(float(p_max))))
        self.t_res_min.setValue(int(round(float(r_min))))
        self.t_res_max.setValue(int(round(float(r_max))))
        self.t_weight_min.setValue(int(round(float(w_min))))
        self.t_weight_max.setValue(int(round(float(w_max))))
        self.t_melody_min.setValue(float(m_min))
        self.t_melody_max.setValue(float(m_max))

    def _restore_defaults(self):
        self.pitch_min_spin.setValue(DEFAULT_SETTINGS["pitch_min"])
        self.pitch_max_spin.setValue(DEFAULT_SETTINGS["pitch_max"])
        self.res_range_spin.setValue(DEFAULT_SETTINGS["resonance_range"])
        self.res_smooth_spin.setValue(DEFAULT_SETTINGS["resonance_smoothing"])
        self.brightness_mode_combo.setCurrentIndex(
            max(0, self.brightness_mode_combo.findData(DEFAULT_SETTINGS["brightness_mode"]))
        )
        self.brightness_max_combo.setCurrentIndex(
            max(0, self.brightness_max_combo.findData(DEFAULT_SETTINGS["brightness_max_hz"]))
        )
        self.brightness_smooth_spin.setValue(DEFAULT_SETTINGS["brightness_smoothing"])
        self.weight_range_spin.setValue(DEFAULT_SETTINGS["weight_range"])
        self.melody_max_spin.setValue(DEFAULT_SETTINGS["melody_max"])
        self.formant_ceil_spin.setValue(DEFAULT_SETTINGS["formant_ceiling"])
        self.formant_smoothing_spin.setValue(DEFAULT_SETTINGS["formant_smoothing_frames"])
        self.minimum_formant_reliability_spin.setValue(
            DEFAULT_SETTINGS["minimum_formant_reliability"]
        )
        self.analysis_frame_ms_spin.setValue(DEFAULT_SETTINGS["analysis_frame_ms"])
        self.analysis_hop_ms_spin.setValue(DEFAULT_SETTINGS["analysis_hop_ms"])
        self.formant_time_step_ms_spin.setValue(DEFAULT_SETTINGS["formant_time_step_ms"])
        self.formant_window_ms_spin.setValue(DEFAULT_SETTINGS["formant_window_ms"])
        self.formant_pre_emphasis_spin.setValue(DEFAULT_SETTINGS["formant_pre_emphasis_hz"])
        self.formant_count_spin.setValue(DEFAULT_SETTINGS["formant_count"])
        self.display_sec_spin.setValue(DEFAULT_SETTINGS["display_seconds"])
        self.trail_sec_spin.setValue(DEFAULT_SETTINGS["trail_seconds"])
        self.chk_spec.setChecked(DEFAULT_SETTINGS["show_spectrogram"])
        self.chk_formants.setChecked(DEFAULT_SETTINGS["show_formants"])
        self.chk_pitch.setChecked(DEFAULT_SETTINGS["show_pitch"])
        self.chk_brightness_graph.setChecked(DEFAULT_SETTINGS["show_brightness_graph"])
        self.chk_2d.setChecked(DEFAULT_SETTINGS["show_2d"])
        self.chk_vowel_space.setChecked(DEFAULT_SETTINGS["show_vowel_space"])
        self.chk_meter.setChecked(DEFAULT_SETTINGS["show_meter"])
        self.chk_brightness_diagnostics.setChecked(
            DEFAULT_SETTINGS["show_brightness_diagnostics"]
        )
        self.chk_weight_meter.setChecked(DEFAULT_SETTINGS["show_weight_meter"])
        self.chk_melody_meter.setChecked(DEFAULT_SETTINGS["show_melody_meter"])
        self.chk_advanced_analysis.setChecked(DEFAULT_SETTINGS["show_advanced_analysis"])
        self.combo_2d_side.setCurrentText(DEFAULT_SETTINGS["layout_2d_side"])
        self.combo_stack.setCurrentText(DEFAULT_SETTINGS["layout_stack_order"])
        self.combo_prompt_position.setCurrentText(
            DEFAULT_SETTINGS["reading_prompt_position"]
        )
        self.theme_mode_combo.setCurrentText(DEFAULT_SETTINGS["theme_mode"])
        for key, setting_key in (
            ("background", "custom_theme_background"),
            ("surface", "custom_theme_surface"),
            ("text", "custom_theme_text"),
            ("accent", "custom_theme_accent"),
        ):
            self.theme_color_values[key] = DEFAULT_SETTINGS[setting_key]
            self._update_theme_color_button(key)
        self.diagram_opacity_slider.setValue(
            DEFAULT_SETTINGS["diagram_background_opacity"]
        )
        self._sync_theme_controls_enabled(self.theme_mode_combo.currentText())
        self.font_custom_checkbox.setChecked(bool(DEFAULT_SETTINGS["font_family"]))
        self.font_family_combo.setCurrentFont(
            QFontDatabase.systemFont(QFontDatabase.GeneralFont)
        )
        self.font_family_combo.setEnabled(bool(DEFAULT_SETTINGS["font_family"]))
        self.font_size_spin.setValue(DEFAULT_SETTINGS["font_size"])
        self.font_bold_checkbox.setChecked(DEFAULT_SETTINGS["font_bold"])
        self.font_contrast_combo.setCurrentIndex(
            max(0, self.font_contrast_combo.findData(DEFAULT_SETTINGS["font_contrast_mode"]))
        )
        self.background_image_path_edit.clear()
        self.chk_targets.setChecked(DEFAULT_SETTINGS["show_target_zones"])
        self.t_pitch_min.setValue(DEFAULT_SETTINGS["target_pitch_min"])
        self.t_pitch_max.setValue(DEFAULT_SETTINGS["target_pitch_max"])
        self.t_res_min.setValue(DEFAULT_SETTINGS["target_res_min"])
        self.t_res_max.setValue(DEFAULT_SETTINGS["target_res_max"])
        self.t_weight_min.setValue(DEFAULT_SETTINGS["target_weight_min"])
        self.t_weight_max.setValue(DEFAULT_SETTINGS["target_weight_max"])
        self.t_melody_min.setValue(DEFAULT_SETTINGS["target_melody_min"])
        self.t_melody_max.setValue(DEFAULT_SETTINGS["target_melody_max"])
        self.window_width_spin.blockSignals(True)
        self.window_height_spin.blockSignals(True)
        self.window_width_spin.setValue(DEFAULT_SETTINGS["window_width"])
        self.window_height_spin.setValue(DEFAULT_SETTINGS["window_height"])
        self.window_width_spin.blockSignals(False)
        self.window_height_spin.blockSignals(False)
        self._sync_window_resolution_combo(
            DEFAULT_SETTINGS["window_width"],
            DEFAULT_SETTINGS["window_height"],
            DEFAULT_SETTINGS["window_mode"],
        )
        self.input_device_combo.setCurrentIndex(0)
        self.output_device_combo.setCurrentIndex(0)
        self.rest_cue_enabled_checkbox.setChecked(DEFAULT_SETTINGS["rest_cue_enabled"])
        self.rest_cue_interval_spin.setValue(DEFAULT_SETTINGS["rest_cue_interval_min"])
        self.manual_record_max_spin.setValue(DEFAULT_SETTINGS["manual_record_max_seconds"])
        self.auto_switch_calibration_checkbox.setChecked(
            DEFAULT_SETTINGS["auto_switch_calibration_profile"]
        )

    def _on_accept(self):
        if self.pitch_min_spin.value() >= self.pitch_max_spin.value() - 20:
            QMessageBox.warning(
                self, "Invalid Pitch Range", "Min Pitch must be at least 20 Hz below Max Pitch."
            )
            return
        if self.t_pitch_min.value() >= self.t_pitch_max.value():
            QMessageBox.warning(
                self, "Invalid Target Pitch", "Target Pitch Min must be below Target Pitch Max."
            )
            return
        if self.t_res_min.value() >= self.t_res_max.value():
            QMessageBox.warning(
                self,
                "Invalid Target Resonance",
                "Target Resonance Min must be below Target Resonance Max.",
            )
            return
        if self.t_weight_min.value() >= self.t_weight_max.value():
            QMessageBox.warning(
                self,
                "Invalid Target Weight",
                "Target Weight Min must be below Target Weight Max.",
            )
            return
        if self.t_melody_min.value() >= self.t_melody_max.value():
            QMessageBox.warning(
                self,
                "Invalid Target Melody",
                "Target Melody Min must be below Target Melody Max.",
            )
            return
        self.accept()

    def get_settings(self):
        if self._restored_after_import:
            parent = self.parent()
            return dict(getattr(parent, "settings", self.settings))
        settings = dict(self.settings)
        settings.update({
            "pitch_min": self.pitch_min_spin.value(),
            "pitch_max": self.pitch_max_spin.value(),
            "resonance_range": self.res_range_spin.value(),
            "resonance_smoothing": self.res_smooth_spin.value(),
            "brightness_mode": self.brightness_mode_combo.currentData(),
            "brightness_min_hz": int(DEFAULT_BRIGHTNESS_MIN_HZ),
            "brightness_max_hz": int(self.brightness_max_combo.currentData()),
            "brightness_smoothing": self.brightness_smooth_spin.value(),
            "show_brightness_graph": self.chk_brightness_graph.isChecked(),
            "show_brightness_diagnostics": self.chk_brightness_diagnostics.isChecked(),
            "weight_range": self.weight_range_spin.value(),
            "melody_max": round(self.melody_max_spin.value(), 1),
            "formant_ceiling": self.formant_ceil_spin.value(),
            "formant_smoothing_frames": self.formant_smoothing_spin.value(),
            "minimum_formant_reliability": self.minimum_formant_reliability_spin.value(),
            "analysis_frame_ms": self.analysis_frame_ms_spin.value(),
            "analysis_hop_ms": self.analysis_hop_ms_spin.value(),
            "formant_time_step_ms": self.formant_time_step_ms_spin.value(),
            "formant_window_ms": self.formant_window_ms_spin.value(),
            "formant_pre_emphasis_hz": self.formant_pre_emphasis_spin.value(),
            "formant_count": self.formant_count_spin.value(),
            "display_seconds": self.display_sec_spin.value(),
            "trail_seconds": round(self.trail_sec_spin.value(), 1),
            "show_spectrogram": self.chk_spec.isChecked(),
            "show_formants": self.chk_formants.isChecked(),
            "show_pitch": self.chk_pitch.isChecked(),
            "show_2d": self.chk_2d.isChecked(),
            "show_vowel_space": self.chk_vowel_space.isChecked(),
            "show_meter": self.chk_meter.isChecked(),
            "show_weight_meter": self.chk_weight_meter.isChecked(),
            "show_melody_meter": self.chk_melody_meter.isChecked(),
            "show_advanced_analysis": self.chk_advanced_analysis.isChecked(),
            "layout_2d_side": self.combo_2d_side.currentText(),
            "layout_stack_order": self.combo_stack.currentText(),
            "reading_prompt_position": self.combo_prompt_position.currentText(),
            "background_image_path": self.background_image_path_edit.text(),
            "theme_mode": self.theme_mode_combo.currentText(),
            "custom_theme_background": self.theme_color_values["background"],
            "custom_theme_surface": self.theme_color_values["surface"],
            "custom_theme_text": self.theme_color_values["text"],
            "custom_theme_accent": self.theme_color_values["accent"],
            "font_family": (
                self.font_family_combo.currentFont().family()
                if self.font_custom_checkbox.isChecked()
                else ""
            ),
            "font_size": self.font_size_spin.value(),
            "font_bold": self.font_bold_checkbox.isChecked(),
            "font_contrast_mode": self.font_contrast_combo.currentData(),
            "diagram_background_opacity": self.diagram_opacity_slider.value(),
            "appearance_presets": [dict(preset) for preset in self.appearance_presets],
            "show_target_zones": self.chk_targets.isChecked(),
            "target_pitch_min": self.t_pitch_min.value(),
            "target_pitch_max": self.t_pitch_max.value(),
            "target_res_min": self.t_res_min.value(),
            "target_res_max": self.t_res_max.value(),
            "target_weight_min": self.t_weight_min.value(),
            "target_weight_max": self.t_weight_max.value(),
            "target_melody_min": round(self.t_melody_min.value(), 1),
            "target_melody_max": round(self.t_melody_max.value(), 1),
            "input_device_index": self.input_device_combo.currentData(),
            "output_device_index": self.output_device_combo.currentData(),
            "rest_cue_enabled": self.rest_cue_enabled_checkbox.isChecked(),
            "rest_cue_interval_min": self.rest_cue_interval_spin.value(),
            "manual_record_max_seconds": self.manual_record_max_spin.value(),
            "auto_switch_calibration_profile": (
                self.auto_switch_calibration_checkbox.isChecked()
            ),
            "noise_gate_threshold": self.settings.get(
                "noise_gate_threshold", DEFAULT_SETTINGS["noise_gate_threshold"]
            ),
            "window_width": self.window_width_spin.value(),
            "window_height": self.window_height_spin.value(),
            "window_mode": (
                self.window_resolution_combo.currentData()
                if self.window_resolution_combo.currentData() in ("maximized", "fullscreen")
                else "normal"
            ),
            "settings_dialog_width": self.width(),
            "settings_dialog_height": self.height(),
        })
        return settings


# ================= Personal Perceptual Brightness Comparison =================


class BrightnessComparisonWidget(QWidget):
    """Record or pick takes, compare via A/B playback, record subjective perception, and inspect acoustics."""

    def __init__(
        self,
        recordings_dir,
        get_settings,
        get_baselines,
        analyze_clip_fn,
        p_audio=None,
        play_clip_fn=None,
        on_recording_saved=None,
        sample_rate_fn=None,
        parent=None,
    ):
        super().__init__(parent)
        self.recordings_dir = recordings_dir
        self.get_settings = get_settings
        self.get_baselines = get_baselines
        self.analyze_clip_fn = analyze_clip_fn
        self.p_audio = p_audio
        self.play_clip_fn = play_clip_fn
        self.on_recording_saved = on_recording_saved
        self.sample_rate_fn = sample_rate_fn

        self.comparisons_path = os.path.join(
            os.path.dirname(self.recordings_dir), "brightness_comparisons.json"
        )
        self.recording = False
        self.stream = None
        self.audio_lock = threading.Lock()
        self.recorded_chunks = []

        self._build_ui()
        self.refresh_takes()
        self.refresh_history()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        intro = QLabel(
            "Personal Perceptual Validation: record or select two takes of the same vowel or phrase, "
            "listen A/B without looking at numbers first, judge which sounds brighter, then inspect "
            "the acoustic measurements. This is a personal sanity check, not a claim of universal perceptual accuracy."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        rec_group = QGroupBox("1. Record Takes for Comparison")
        rec_row = QHBoxLayout(rec_group)
        self.prompt_edit = QLineEdit("Sustained /a/")
        self.prompt_edit.setPlaceholderText("Vowel or phrase label (e.g. Sustained /a/)")
        self.record_take_btn = QPushButton("Record Take")
        self.record_take_btn.clicked.connect(self._toggle_record_take)
        self.record_status_label = QLabel("Ready.")
        rec_row.addWidget(QLabel("Exercise / phrase:"))
        rec_row.addWidget(self.prompt_edit, stretch=1)
        rec_row.addWidget(self.record_take_btn)
        rec_row.addWidget(self.record_status_label)
        layout.addWidget(rec_group)

        ab_group = QGroupBox("2. Select && Listen A/B")
        ab_layout = QVBoxLayout(ab_group)
        select_row = QHBoxLayout()
        self.take_a_combo = QComboBox()
        self.take_b_combo = QComboBox()
        for combo in (self.take_a_combo, self.take_b_combo):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
        self.refresh_takes_btn = QPushButton("Refresh Takes")
        self.refresh_takes_btn.clicked.connect(self.refresh_takes)
        select_row.addWidget(QLabel("Take A:"))
        select_row.addWidget(self.take_a_combo, stretch=1)
        select_row.addWidget(QLabel("Take B:"))
        select_row.addWidget(self.take_b_combo, stretch=1)
        select_row.addWidget(self.refresh_takes_btn)
        ab_layout.addLayout(select_row)

        play_row = QHBoxLayout()
        self.play_a_btn = QPushButton("Play A")
        self.play_b_btn = QPushButton("Play B")
        self.play_ab_btn = QPushButton("Play A → B")
        self.play_a_btn.clicked.connect(lambda: self._play_take("A"))
        self.play_b_btn.clicked.connect(lambda: self._play_take("B"))
        self.play_ab_btn.clicked.connect(self._play_ab_sequence)
        play_row.addWidget(self.play_a_btn)
        play_row.addWidget(self.play_b_btn)
        play_row.addWidget(self.play_ab_btn)
        play_row.addStretch()
        ab_layout.addLayout(play_row)
        layout.addWidget(ab_group)

        judge_group = QGroupBox("3. Record Your Perception && Inspect Acoustics")
        judge_layout = QVBoxLayout(judge_group)
        judge_row = QHBoxLayout()
        self.perception_combo = QComboBox()
        self.perception_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.perception_combo.setMinimumContentsLength(12)
        self.perception_combo.addItems([
            "Select perception...",
            "A sounds brighter",
            "B sounds brighter",
            "About the same / unsure",
        ])
        self.notes_edit = QLineEdit()
        self.notes_edit.setPlaceholderText("Optional observation (vowel, effort, mic distance...)")
        self.save_inspect_btn = QPushButton("Save Judgment && Inspect")
        self.inspect_only_btn = QPushButton("Inspect Acoustics")
        self.save_inspect_btn.clicked.connect(self._save_and_inspect)
        self.inspect_only_btn.clicked.connect(self.inspect_acoustics)
        judge_row.addWidget(QLabel("Perceived brighter:"))
        judge_row.addWidget(self.perception_combo)
        judge_row.addWidget(self.notes_edit, stretch=1)
        judge_actions_row = QHBoxLayout()
        judge_actions_row.addWidget(self.save_inspect_btn)
        judge_actions_row.addWidget(self.inspect_only_btn)
        judge_actions_row.addStretch()
        judge_layout.addLayout(judge_row)
        judge_layout.addLayout(judge_actions_row)

        self.acoustic_output = QPlainTextEdit()
        self.acoustic_output.setReadOnly(True)
        self.acoustic_output.setMinimumHeight(140)
        self.acoustic_output.setPlaceholderText(
            "Listen to A and B first, choose which sounded brighter, then inspect the acoustic comparison here."
        )
        judge_layout.addWidget(self.acoustic_output)

        hist_group = QGroupBox("Saved Personal Comparisons")
        hist_layout = QVBoxLayout(hist_group)
        self.history_list = QListWidget()
        self.history_list.setMinimumHeight(70)
        self.history_list.currentRowChanged.connect(self._on_history_selected)
        hist_layout.addWidget(self.history_list)

        self.splitter = QSplitter(Qt.Vertical)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(judge_group)
        self.splitter.addWidget(hist_group)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        layout.addWidget(self.splitter, stretch=1)

    def _load_clip_metadata(self, wav_path):
        if not wav_path:
            return {}
        meta_path = os.path.splitext(wav_path)[0] + ".json"
        if not os.path.exists(meta_path):
            return {}
        try:
            with open(meta_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def refresh_takes(self):
        prev_a = self.take_a_combo.currentData()
        prev_b = self.take_b_combo.currentData()
        self.take_a_combo.clear()
        self.take_b_combo.clear()
        if not os.path.isdir(self.recordings_dir):
            return
        files = sorted(
            (name for name in os.listdir(self.recordings_dir) if name.lower().endswith(".wav")),
            reverse=True,
        )
        for name in files:
            path = os.path.join(self.recordings_dir, name)
            meta = self._load_clip_metadata(path)
            dur = meta.get("duration")
            dur_str = f"{dur:.1f}s" if isinstance(dur, (int, float)) else "?s"
            prompt_tag = meta.get("brightness_check_prompt")
            label = f"{name} ({dur_str})" + (f" [{prompt_tag}]" if prompt_tag else "")
            self.take_a_combo.addItem(label, path)
            self.take_b_combo.addItem(label, path)
        if prev_a:
            idx_a = self.take_a_combo.findData(prev_a)
            if idx_a >= 0:
                self.take_a_combo.setCurrentIndex(idx_a)
        elif self.take_a_combo.count() > 1:
            self.take_a_combo.setCurrentIndex(1)
        if prev_b:
            idx_b = self.take_b_combo.findData(prev_b)
            if idx_b >= 0:
                self.take_b_combo.setCurrentIndex(idx_b)
        elif self.take_b_combo.count() > 0:
            self.take_b_combo.setCurrentIndex(0)

    def _audio_callback(self, in_data, frame_count, time_info, status):
        chunk = np.frombuffer(in_data, dtype=np.int16).copy()
        with self.audio_lock:
            self.recorded_chunks.append(chunk)
        return (None, pyaudio.paContinue)

    def _toggle_record_take(self):
        if self.recording:
            self._finish_record_take()
            return
        if self.p_audio is None:
            QMessageBox.information(self, "Audio Unavailable", "Microphone capture is not initialized.")
            return
        settings = self.get_settings() or {}
        sr = int(self.sample_rate_fn() if self.sample_rate_fn else 44100)
        with self.audio_lock:
            self.recorded_chunks.clear()
        try:
            self.stream, actual_rate, _ = open_input_stream_with_fallback(
                self.p_audio,
                sr,
                1024,
                self._audio_callback,
                device_index=settings.get("input_device_index"),
                pyaudio_module=pyaudio,
            )
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Microphone Error",
                chromebook_microphone_help(f"Could not open input device:\n{exc}"),
            )
            self.stream = None
            return
        self.recording = True
        self._active_take_sr = int(actual_rate)
        self.record_take_btn.setText("Stop Take")
        self.record_status_label.setText("Recording take...")

    def _finish_record_take(self):
        if self.stream is not None:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        self.recording = False
        self.record_take_btn.setText("Record Take")
        with self.audio_lock:
            chunks = list(self.recorded_chunks)
        if not chunks:
            self.record_status_label.setText("No audio captured.")
            return
        samples = np.concatenate(chunks).astype(np.int16)
        sr = getattr(self, "_active_take_sr", 44100)
        if len(samples) < int(0.2 * sr):
            self.record_status_label.setText("Take too short (< 0.2s).")
            return

        os.makedirs(self.recordings_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        wav_path = os.path.join(self.recordings_dir, f"rec_{stamp}.wav")
        sf.write(wav_path, samples, sr, subtype="PCM_16")

        settings = dict(self.get_settings() or {})
        baselines = dict(self.get_baselines() or {})
        stats = self.analyze_clip_fn(samples, sample_rate=sr, settings=settings, baselines=baselines)
        stats["analysis_status"] = "complete"
        stats["sample_rate"] = sr
        stats["brightness_check_prompt"] = self.prompt_edit.text().strip() or "Brightness check"
        stats["notes"] = f"Brightness Check: {stats['brightness_check_prompt']}"
        meta_path = os.path.splitext(wav_path)[0] + ".json"
        with open(meta_path, "w", encoding="utf-8") as handle:
            json.dump(stats, handle, indent=2)

        self.record_status_label.setText(f"Saved {os.path.basename(wav_path)}")
        self.refresh_takes()
        idx_b = self.take_b_combo.findData(wav_path)
        if idx_b >= 0:
            self.take_b_combo.setCurrentIndex(idx_b)
        if self.on_recording_saved is not None:
            self.on_recording_saved()

    def _play_take(self, slot):
        path = self.take_a_combo.currentData() if slot == "A" else self.take_b_combo.currentData()
        if not path or not os.path.exists(path):
            QMessageBox.information(self, "Playback", f"Select an existing recording for Take {slot}.")
            return
        if self.play_clip_fn is not None:
            self.play_clip_fn(path, False)

    def _play_ab_sequence(self):
        path_a = self.take_a_combo.currentData()
        path_b = self.take_b_combo.currentData()
        if not path_a or not path_b or not os.path.exists(path_a) or not os.path.exists(path_b):
            QMessageBox.information(self, "Playback", "Select existing recordings for both A and B.")
            return
        if self.play_clip_fn is not None:
            self.play_clip_fn(path_a, path_b)

    @staticmethod
    def _fmt(val, fmt="{:.1f}", suffix=""):
        if isinstance(val, (int, float)) and np.isfinite(val):
            return fmt.format(val) + suffix
        return "--"

    def _build_comparison_report(self, path_a, path_b, judgment, notes):
        meta_a = self._load_clip_metadata(path_a)
        meta_b = self._load_clip_metadata(path_b)
        b_a = meta_a.get("brightness_voiced_median_hz")
        b_b = meta_b.get("brightness_voiced_median_hz")
        rel_ab = compute_relative_brightness(b_b, b_a)
        pitch_comp = check_pitch_comparability(
            meta_b.get("avg_pitch"),
            meta_a.get("avg_pitch"),
            fmin_hz=float((self.get_settings() or {}).get("brightness_min_hz", DEFAULT_BRIGHTNESS_MIN_HZ)),
        )
        diag_a = meta_a.get("brightness_diagnostics") or {}
        diag_b = meta_b.get("brightness_diagnostics") or {}

        agreement = "Undecided / not judged"
        if b_a is not None and b_b is not None and judgment in ("A sounds brighter", "B sounds brighter", "About the same / unsure"):
            diff_hz = b_b - b_a
            if judgment == "B sounds brighter":
                agreement = "Matches perception (B higher centroid)" if diff_hz > 15 else "Differs from perception (B not higher centroid)"
            elif judgment == "A sounds brighter":
                agreement = "Matches perception (A higher centroid)" if diff_hz < -15 else "Differs from perception (A not higher centroid)"
            else:
                agreement = "Small acoustic difference" if abs(diff_hz) <= 30 else f"Centroid differed by {diff_hz:+.0f} Hz"

        lines = [
            f"Prompt: {self.prompt_edit.text().strip() or 'Unspecified'}",
            f"Take A: {os.path.basename(path_a)}",
            f"Take B: {os.path.basename(path_b)}",
            f"Your perception: {judgment}" + (f" | Notes: {notes}" if notes else ""),
            f"Agreement check: {agreement}",
            "",
            f"Voiced Brightness (Hz):   A = {self._fmt(b_a, '{:.0f}', ' Hz')}   |   B = {self._fmt(b_b, '{:.0f}', ' Hz')}"
            + (
                f"   (B vs A: {rel_ab['delta_hz']:+.0f} Hz / {rel_ab['relative_pct']:+.1f}%)"
                if rel_ab["delta_hz"] is not None else ""
            ),
            f"Whole-Speech (Hz):        A = {self._fmt(meta_a.get('brightness_whole_speech_median_hz'), '{:.0f}', ' Hz')}   |   B = {self._fmt(meta_b.get('brightness_whole_speech_median_hz'), '{:.0f}', ' Hz')}",
            f"Relative vs Calib (%):    A = {self._fmt(meta_a.get('brightness_relative_median_pct'), '{:+.1f}', '%')}   |   B = {self._fmt(meta_b.get('brightness_relative_median_pct'), '{:+.1f}', '%')}",
            f"Matched Vowel:            A = {meta_a.get('brightness_matched_vowel') or '--'}   |   B = {meta_b.get('brightness_matched_vowel') or '--'}",
            f"High/Low Ratio (dB):      A = {self._fmt(diag_a.get('high_low_ratio_db'), '{:+.1f}', ' dB')}   |   B = {self._fmt(diag_b.get('high_low_ratio_db'), '{:+.1f}', ' dB')}",
            f"Spectral Slope (dB/kHz):  A = {self._fmt(diag_a.get('spectral_slope_db_per_khz'), '{:+.2f}')}   |   B = {self._fmt(diag_b.get('spectral_slope_db_per_khz'), '{:+.2f}')}",
            f"Hi-Freq Harmonic Ratio:   A = {self._fmt(diag_a.get('high_freq_harmonic_ratio'), '{:.2f}')}   |   B = {self._fmt(diag_b.get('high_freq_harmonic_ratio'), '{:.2f}')}",
            f"Median F0 (Hz):           A = {self._fmt(meta_a.get('avg_pitch'), '{:.1f}', ' Hz')}   |   B = {self._fmt(meta_b.get('avg_pitch'), '{:.1f}', ' Hz')}",
            f"Median F1/F2/F3 (Hz):     A = {self._fmt(meta_a.get('avg_f1'), '{:.0f}')}/{self._fmt(meta_a.get('avg_f2'), '{:.0f}')}/{self._fmt(meta_a.get('avg_f3'), '{:.0f}')}   |   B = {self._fmt(meta_b.get('avg_f1'), '{:.0f}')}/{self._fmt(meta_b.get('avg_f2'), '{:.0f}')}/{self._fmt(meta_b.get('avg_f3'), '{:.0f}')}",
        ]
        if not pitch_comp["comparable"] and pitch_comp["warning"]:
            lines.append(f"Pitch comparability note: {pitch_comp['warning']}")
        lines.append("")
        lines.append("Note: Personal sanity check only — reflects your perception on these takes, not universal perceptual accuracy.")
        return "\n".join(lines), {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prompt": self.prompt_edit.text().strip() or "Unspecified",
            "take_a": path_a,
            "take_b": path_b,
            "judgment": judgment,
            "notes": notes,
            "agreement": agreement,
            "acoustics": {
                "a_voiced_hz": b_a,
                "b_voiced_hz": b_b,
                "delta_hz": rel_ab["delta_hz"],
                "delta_pct": rel_ab["relative_pct"],
                "a_whole_speech_hz": meta_a.get("brightness_whole_speech_median_hz"),
                "b_whole_speech_hz": meta_b.get("brightness_whole_speech_median_hz"),
                "a_pitch_hz": meta_a.get("avg_pitch"),
                "b_pitch_hz": meta_b.get("avg_pitch"),
            },
        }

    def inspect_acoustics(self):
        path_a = self.take_a_combo.currentData()
        path_b = self.take_b_combo.currentData()
        if not path_a or not path_b or not os.path.exists(path_a) or not os.path.exists(path_b):
            QMessageBox.information(self, "Inspect Acoustics", "Select existing recordings for both A and B.")
            return
        report, _ = self._build_comparison_report(
            path_a, path_b, self.perception_combo.currentText(), self.notes_edit.text().strip()
        )
        self.acoustic_output.setPlainText(report)

    def load_comparisons(self):
        if not os.path.exists(self.comparisons_path):
            return []
        try:
            with open(self.comparisons_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def save_comparison_entry(self, entry):
        entries = self.load_comparisons()
        entries.insert(0, entry)
        os.makedirs(os.path.dirname(self.comparisons_path), exist_ok=True)
        with open(self.comparisons_path, "w", encoding="utf-8") as handle:
            json.dump(entries, handle, indent=2)
        self.refresh_history()
        return entries

    def _save_and_inspect(self):
        path_a = self.take_a_combo.currentData()
        path_b = self.take_b_combo.currentData()
        if not path_a or not path_b or not os.path.exists(path_a) or not os.path.exists(path_b):
            QMessageBox.information(self, "Brightness Check", "Select existing recordings for both A and B.")
            return
        if path_a == path_b:
            QMessageBox.information(self, "Brightness Check", "Choose two different takes to compare.")
            return
        judgment = self.perception_combo.currentText()
        if judgment == "Select perception...":
            QMessageBox.information(
                self,
                "Record Perception First",
                "Choose which take sounded brighter before saving the comparison.",
            )
            return
        notes = self.notes_edit.text().strip()
        report, entry = self._build_comparison_report(path_a, path_b, judgment, notes)
        self.acoustic_output.setPlainText(report)
        self.save_comparison_entry(entry)

    def refresh_history(self):
        self.history_list.clear()
        for entry in self.load_comparisons():
            a_name = os.path.basename(entry.get("take_a", ""))
            b_name = os.path.basename(entry.get("take_b", ""))
            text = (
                f"[{entry.get('prompt', '')}] {a_name} vs {b_name} — "
                f"{entry.get('judgment', '')} ({entry.get('agreement', '')})"
            )
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, entry)
            self.history_list.addItem(item)

    def _on_history_selected(self, row):
        item = self.history_list.item(row) if row >= 0 else None
        entry = item.data(Qt.UserRole) if item is not None else None
        if not isinstance(entry, dict):
            return
        path_a = entry.get("take_a")
        path_b = entry.get("take_b")
        if path_a and path_b and os.path.exists(path_a) and os.path.exists(path_b):
            report, _ = self._build_comparison_report(
                path_a, path_b, entry.get("judgment", ""), entry.get("notes", "")
            )
            self.acoustic_output.setPlainText(report)
        else:
            self.acoustic_output.setPlainText(json.dumps(entry, indent=2))


# ================= Custom Reading Prompt Dialog =================


class CustomPromptDialog(QDialog):
    """Add or edit a user-created reading prompt (title + body text)."""

    def __init__(self, title="", body="", window_title="Custom Reading Prompt", parent=None):
        super().__init__(parent)
        self.setWindowTitle(window_title)
        make_dialog_resizable(self, 340, 240, 460, 320)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.title_edit = QLineEdit(str(title or ""))
        self.title_edit.setPlaceholderText("Short prompt title (e.g., Morning Warm-Up)")
        form.addRow("Title:", self.title_edit)
        layout.addLayout(form)

        layout.addWidget(QLabel("Prompt text:"))
        self.body_edit = QPlainTextEdit(str(body or ""))
        self.body_edit.setPlaceholderText("Enter or paste your practice text here.")
        layout.addWidget(self.body_edit, stretch=1)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_accept(self):
        if not self.title_edit.text().strip():
            QMessageBox.warning(self, "Invalid Title", "Prompt title cannot be empty.")
            self.title_edit.setFocus()
            return
        self.accept()

    def get_prompt(self):
        return self.title_edit.text().strip(), self.body_edit.toPlainText()


# ================= Upgraded Pitch Pipe Controls =================


class MiniPianoKeyboard(QWidget):
    """Compact 1-octave interactive piano keyboard (C..B) with press-and-hold support."""

    note_pressed = pyqtSignal(int, float)
    note_released = pyqtSignal()

    WHITE_OFFSETS = (0, 2, 4, 5, 7, 9, 11)
    BLACK_OFFSETS = ((1, 0), (3, 1), (6, 3), (8, 4), (10, 5))

    def __init__(self, octave=3, parent=None):
        super().__init__(parent)
        self.octave = int(np.clip(octave, 2, 5))
        self.selected_midi = None
        self.pressed_midi = None
        self.setMinimumSize(238, 68)
        self.setMaximumHeight(78)

    def set_octave(self, octave):
        self.octave = int(np.clip(octave, 2, 5))
        self.update()

    def set_selected_frequency(self, freq_hz, sync_octave=False):
        try:
            midi = int(round(hz_to_midi(freq_hz)))
        except (TypeError, ValueError):
            self.selected_midi = None
            self.update()
            return
        self.selected_midi = midi
        if sync_octave:
            self.octave = int(np.clip((midi // 12) - 1, 2, 5))
        self.update()

    def _white_key_rects(self):
        w = max(1.0, float(self.width()) - 2.0)
        h = max(1.0, float(self.height()) - 2.0)
        kw = w / 7.0
        base_midi = (self.octave + 1) * 12
        return [
            (base_midi + offset, QRectF(1.0 + i * kw, 1.0, kw, h))
            for i, offset in enumerate(self.WHITE_OFFSETS)
        ]

    def _black_key_rects(self):
        w = max(1.0, float(self.width()) - 2.0)
        h = max(1.0, float(self.height()) - 2.0)
        kw = w / 7.0
        bw = kw * 0.62
        bh = h * 0.60
        base_midi = (self.octave + 1) * 12
        return [
            (base_midi + offset, QRectF(1.0 + (white_idx + 1) * kw - bw / 2.0, 1.0, bw, bh))
            for offset, white_idx in self.BLACK_OFFSETS
        ]

    def _midi_at_pos(self, pos):
        for midi, rect in self._black_key_rects():
            if rect.contains(pos):
                return midi
        for midi, rect in self._white_key_rects():
            if rect.contains(pos):
                return midi
        return None

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            midi = self._midi_at_pos(event.localPos())
            if midi is not None:
                self.selected_midi = midi
                self.pressed_midi = midi
                self.update()
                self.note_pressed.emit(midi, midi_to_hz(midi))
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.pressed_midi is not None:
            self.pressed_midi = None
            self.update()
            self.note_released.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        white_rects = self._white_key_rects()
        black_rects = self._black_key_rects()

        for midi, rect in white_rects:
            if midi == self.pressed_midi:
                fill = QColor("#4cc9f0")
            elif midi == self.selected_midi:
                fill = QColor("#bde8f7")
            else:
                fill = QColor("#f8f9fa")
            painter.setPen(QPen(QColor("#343a40"), 1))
            painter.setBrush(QBrush(fill))
            painter.drawRect(rect)

            note_idx = midi % 12
            if note_idx == 0:
                painter.setPen(QColor("#495057"))
                small = QFont(painter.font())
                small.setPointSize(max(7, small.pointSize() - 2))
                painter.setFont(small)
                painter.drawText(
                    rect.adjusted(2, 0, -2, -3),
                    Qt.AlignBottom | Qt.AlignHCenter,
                    f"C{self.octave}",
                )

        for midi, rect in black_rects:
            if midi == self.pressed_midi:
                fill = QColor("#06d6a0")
            elif midi == self.selected_midi:
                fill = QColor("#3a86ff")
            else:
                fill = QColor("#1e222b")
            painter.setPen(QPen(QColor("#111318"), 1))
            painter.setBrush(QBrush(fill))
            painter.drawRoundedRect(rect, 2, 2)


class PitchPipePopup(QFrame):
    """Non-blocking compact popup for Pitch Pipe note, mode, timbre, and glide controls."""

    frequency_changed = pyqtSignal(float)
    mode_changed = pyqtSignal(str)
    timbre_changed = pyqtSignal(str)
    glide_toggled = pyqtSignal(bool)
    play_requested = pyqtSignal()
    hold_started = pyqtSignal(float)
    hold_stopped = pyqtSignal()
    glide_preview_requested = pyqtSignal()
    target_midpoint_requested = pyqtSignal()
    escape_pressed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Tool | Qt.FramelessWindowHint)
        self.setObjectName("pitchPipePopup")
        self.setFrameShape(QFrame.StyledPanel)
        self.setFrameShadow(QFrame.Raised)
        self.setMinimumWidth(290)
        self._syncing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        header_row = QHBoxLayout()
        self.note_label = QLabel("A3")
        self.note_label.setMinimumWidth(36)
        self.note_label.setStyleSheet("font-weight: bold;")
        self.freq_spin = QDoubleSpinBox()
        self.freq_spin.setRange(50.0, 1000.0)
        self.freq_spin.setDecimals(1)
        self.freq_spin.setSingleStep(1.0)
        self.freq_spin.setSuffix(" Hz")
        self.target_midpoint_btn = QPushButton("Target Midpoint")
        self.target_midpoint_btn.setToolTip(
            "Reset pitch pipe frequency to the midpoint of your Target Pitch range."
        )
        header_row.addWidget(self.note_label)
        header_row.addWidget(self.freq_spin, stretch=1)
        header_row.addWidget(self.target_midpoint_btn)
        layout.addLayout(header_row)

        octave_row = QHBoxLayout()
        self.octave_down_btn = QPushButton("Oct -")
        self.octave_down_btn.setFixedWidth(52)
        self.octave_label = QLabel("Octave 3")
        self.octave_label.setAlignment(Qt.AlignCenter)
        self.octave_up_btn = QPushButton("Oct +")
        self.octave_up_btn.setFixedWidth(52)
        octave_row.addWidget(self.octave_down_btn)
        octave_row.addWidget(self.octave_label, stretch=1)
        octave_row.addWidget(self.octave_up_btn)
        layout.addLayout(octave_row)

        self.keyboard = MiniPianoKeyboard(octave=3)
        layout.addWidget(self.keyboard)

        options_row = QHBoxLayout()
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("1s Pulse", "pulse")
        self.mode_combo.addItem("Hold", "hold")
        self.mode_combo.addItem("Drone", "drone")
        self.timbre_combo = QComboBox()
        self.timbre_combo.addItem("Pure Sine", "sine")
        self.timbre_combo.addItem("Soft Harmonic", "soft_harmonic")
        options_row.addWidget(self.mode_combo, stretch=1)
        options_row.addWidget(self.timbre_combo, stretch=1)
        layout.addLayout(options_row)

        action_row = QHBoxLayout()
        self.glide_checkbox = QCheckBox("Glide Preview")
        self.glide_checkbox.setToolTip(
            "Glide smoothly up into the target pitch instead of jumping directly."
        )
        self.preview_glide_btn = QPushButton("Glide")
        self.preview_glide_btn.setToolTip("Play a pitch-glide preview into the selected note.")
        self.hold_play_btn = QPushButton("Hold to Play")
        self.hold_play_btn.setToolTip("Press and hold to sound the reference pitch.")
        self.play_btn = QPushButton("Play")
        action_row.addWidget(self.glide_checkbox)
        action_row.addWidget(self.preview_glide_btn)
        action_row.addWidget(self.hold_play_btn)
        action_row.addWidget(self.play_btn)
        layout.addLayout(action_row)

        self.freq_spin.valueChanged.connect(self._on_spin_changed)
        self.target_midpoint_btn.clicked.connect(self.target_midpoint_requested.emit)
        self.octave_down_btn.clicked.connect(lambda: self._shift_octave(-1))
        self.octave_up_btn.clicked.connect(lambda: self._shift_octave(1))
        self.keyboard.note_pressed.connect(self._on_keyboard_pressed)
        self.keyboard.note_released.connect(self._on_keyboard_released)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self.timbre_combo.currentIndexChanged.connect(self._on_timbre_changed)
        self.glide_checkbox.toggled.connect(self._on_glide_toggled)
        self.preview_glide_btn.clicked.connect(self.glide_preview_requested.emit)
        self.hold_play_btn.pressed.connect(
            lambda: self.hold_started.emit(float(self.freq_spin.value()))
        )
        self.hold_play_btn.released.connect(self.hold_stopped.emit)
        self.play_btn.clicked.connect(self.play_requested.emit)

    def set_state(self, freq_hz, mode="pulse", timbre="sine", glide=False, sync_octave=True):
        self._syncing = True
        try:
            freq = float(np.clip(float(freq_hz), 50.0, 1000.0))
            self.freq_spin.setValue(freq)
            self.note_label.setText(hz_to_note_name(freq))
            self.keyboard.set_selected_frequency(freq, sync_octave=sync_octave)
            self.octave_label.setText(f"Octave {self.keyboard.octave}")
            m_idx = self.mode_combo.findData(mode)
            if m_idx >= 0:
                self.mode_combo.setCurrentIndex(m_idx)
            t_idx = self.timbre_combo.findData(timbre)
            if t_idx >= 0:
                self.timbre_combo.setCurrentIndex(t_idx)
            self.glide_checkbox.setChecked(bool(glide))
        finally:
            self._syncing = False

    def set_playing_state(self, is_drone_active):
        mode = self.mode_combo.currentData()
        if mode == "drone" and is_drone_active:
            self.play_btn.setText("Stop Drone")
        else:
            self.play_btn.setText("Start Drone" if mode == "drone" else "Play")

    def _shift_octave(self, delta):
        new_oct = int(np.clip(self.keyboard.octave + delta, 2, 5))
        self.keyboard.set_octave(new_oct)
        self.octave_label.setText(f"Octave {new_oct}")

    def _on_spin_changed(self, value):
        self.note_label.setText(hz_to_note_name(value))
        self.keyboard.set_selected_frequency(value, sync_octave=False)
        if not self._syncing:
            self.frequency_changed.emit(float(value))

    def _on_keyboard_pressed(self, _midi, freq_hz):
        self._syncing = True
        try:
            self.freq_spin.setValue(float(np.clip(freq_hz, 50.0, 1000.0)))
            self.note_label.setText(hz_to_note_name(freq_hz))
        finally:
            self._syncing = False
        self.frequency_changed.emit(float(freq_hz))
        mode = self.mode_combo.currentData()
        if mode == "hold":
            self.hold_started.emit(float(freq_hz))
        elif mode == "pulse":
            self.play_requested.emit()

    def _on_keyboard_released(self):
        if self.mode_combo.currentData() == "hold":
            self.hold_stopped.emit()

    def _on_mode_changed(self):
        mode = self.mode_combo.currentData()
        self.set_playing_state(False)
        if not self._syncing and mode is not None:
            self.mode_changed.emit(str(mode))

    def _on_timbre_changed(self):
        timbre = self.timbre_combo.currentData()
        if not self._syncing and timbre is not None:
            self.timbre_changed.emit(str(timbre))

    def _on_glide_toggled(self, checked):
        if not self._syncing:
            self.glide_toggled.emit(bool(checked))

    def show_near(self, anchor_widget):
        self.adjustSize()
        if anchor_widget is not None:
            top_left = anchor_widget.mapToGlobal(anchor_widget.rect().topLeft())
            x = top_left.x()
            y = top_left.y() - self.height() - 6
            app = QApplication.instance()
            screen = app.primaryScreen() if app is not None else None
            if screen is not None:
                avail = screen.availableGeometry()
                if y < avail.top():
                    y = anchor_widget.mapToGlobal(anchor_widget.rect().bottomLeft()).y() + 6
                x = max(avail.left() + 4, min(x, avail.right() - self.width() - 4))
            self.move(x, y)
        self.show()
        self.raise_()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.hide()
            self.escape_pressed.emit()
            event.accept()
            return
        super().keyPressEvent(event)


# ================= Tier 2 Library & Profile Dialogs =================


class ImportAudioDialog(QDialog):
    """Confirm options for importing an external audio file into Past Recordings."""

    def __init__(
        self,
        source_path,
        duration_s,
        sample_rate,
        channels,
        max_duration_s=120.0,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Import Audio Clip")
        make_dialog_resizable(self, 360, 220, 460, 270)

        layout = QVBoxLayout(self)
        info_lines = [
            f"File: {os.path.basename(source_path)}",
            f"Duration: {duration_s:.1f}s  |  Sample rate: {sample_rate} Hz  |  Channels: {channels}",
        ]
        if duration_s > max_duration_s:
            info_lines.append(
                f"Note: Exceeds {max_duration_s:.0f}s safety limit — only the first {max_duration_s:.0f}s will be imported."
            )
        info_lbl = QLabel("\n".join(info_lines))
        info_lbl.setWordWrap(True)
        layout.addWidget(info_lbl)

        self.exclude_checkbox = QCheckBox(
            "Reference / voice-goal clip (exclude from Progress && Trends)"
        )
        self.exclude_checkbox.setChecked(True)
        layout.addWidget(self.exclude_checkbox)

        tag_row = QHBoxLayout()
        tag_row.addWidget(QLabel("Tags (comma-separated):"))
        self.tags_edit = QLineEdit()
        self.tags_edit.setPlaceholderText("e.g., reference, milestone")
        tag_row.addWidget(self.tags_edit, stretch=1)
        layout.addLayout(tag_row)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_options(self):
        tags = [t.strip().lower() for t in self.tags_edit.text().split(",") if t.strip()]
        return {
            "exclude_from_trends": self.exclude_checkbox.isChecked(),
            "tags": tags,
        }


class DeriveTargetProfileDialog(QDialog):
    """Review and edit percentile-derived Target Profile ranges from a selected clip."""

    FIELDS = (
        ("pitch", "Pitch (Hz)", 0.0, 1500.0),
        ("resonance", "Brightness / Resonance (%)", -100.0, 100.0),
        ("weight", "Vocal Weight (H1*-H2*, dB)", -100.0, 100.0),
        ("hnr", "Breathiness / HNR (dB)", -30.0, 60.0),
    )

    def __init__(self, derived_result, existing_names=(), parent=None):
        super().__init__(parent)
        self.setWindowTitle("Create Target Profile from Clip")
        make_dialog_resizable(self, 420, 320, 520, 400)
        self.existing_names = {str(n).casefold() for n in existing_names}

        profile = dict(derived_result.get("profile") or {})
        counts = dict(derived_result.get("counts") or {})
        warnings = list(derived_result.get("warnings") or [])

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.name_edit = QLineEdit(str(profile.get("name") or "Derived Profile"))
        form.addRow("Profile Name:", self.name_edit)

        self.controls = {}
        for key, label, lo_lim, hi_lim in self.FIELDS:
            row = QHBoxLayout()
            enabled = QCheckBox("Enabled")
            lo_spin = QDoubleSpinBox()
            hi_spin = QDoubleSpinBox()
            for spin in (lo_spin, hi_spin):
                spin.setRange(lo_lim, hi_lim)
                spin.setDecimals(1)
                spin.setSingleStep(1.0)
            bounds = profile.get(key)
            has_bounds = isinstance(bounds, (list, tuple)) and len(bounds) == 2
            enabled.setChecked(has_bounds)
            if has_bounds:
                lo_spin.setValue(float(bounds[0]))
                hi_spin.setValue(float(bounds[1]))
            else:
                lo_spin.setValue(0.0)
                hi_spin.setValue(1.0)
            count_lbl = QLabel(f"({counts.get(key, 0)} valid frames)")
            row.addWidget(enabled)
            row.addWidget(QLabel("Min"))
            row.addWidget(lo_spin)
            row.addWidget(QLabel("Max"))
            row.addWidget(hi_spin)
            row.addWidget(count_lbl)
            form.addRow(label + ":", row)
            self.controls[key] = (enabled, lo_spin, hi_spin)
        layout.addLayout(form)

        if warnings:
            warn_lbl = QLabel("Notes:\n" + "\n".join(f"• {w}" for w in warnings))
            warn_lbl.setWordWrap(True)
            warn_lbl.setStyleSheet("color: #ff9f1c;")
            layout.addWidget(warn_lbl)

        self.activate_checkbox = QCheckBox("Activate this target profile immediately")
        self.activate_checkbox.setChecked(True)
        layout.addWidget(self.activate_checkbox)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_accept(self):
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "Invalid Name", "Profile name cannot be empty.")
            return
        if name.casefold() in self.existing_names:
            QMessageBox.warning(
                self,
                "Duplicate Profile Name",
                f"A target profile named '{name}' already exists. Please choose another name.",
            )
            return
        for key, (enabled, lo_spin, hi_spin) in self.controls.items():
            if enabled.isChecked() and lo_spin.value() >= hi_spin.value():
                QMessageBox.warning(
                    self, "Invalid Range", f"{key} minimum must be below its maximum."
                )
                return
        self.accept()

    def get_profile_and_activate(self):
        profile = {
            "name": self.name_edit.text().strip(),
            "cpp": None,
            "consistency": None,
            "target_percentage": [0.0, 100.0],
        }
        for key, (enabled, lo_spin, hi_spin) in self.controls.items():
            profile[key] = (
                [round(lo_spin.value(), 1), round(hi_spin.value(), 1)]
                if enabled.isChecked()
                else None
            )
        return validate_target_profile(profile), self.activate_checkbox.isChecked()


class TrimClipDialog(QDialog):
    """Select start/end bounds, preview audio, and save trimmed copy or replace original."""

    def __init__(
        self,
        clip_name,
        duration_s,
        start_s=0.0,
        end_s=None,
        preview_fn=None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Trim Recording")
        make_dialog_resizable(self, 360, 200, 440, 240)
        self.duration_s = max(0.1, float(duration_s))
        self.preview_fn = preview_fn
        self.chosen_mode = "copy"

        layout = QVBoxLayout(self)
        lbl = QLabel(f"Clip: {clip_name} (Duration: {self.duration_s:.2f}s)")
        lbl.setWordWrap(True)
        layout.addWidget(lbl)

        form = QFormLayout()
        self.start_spin = QDoubleSpinBox()
        self.start_spin.setRange(0.0, max(0.0, self.duration_s - 0.05))
        self.start_spin.setDecimals(2)
        self.start_spin.setSingleStep(0.05)
        self.start_spin.setSuffix(" s")
        self.start_spin.setValue(float(np.clip(start_s, 0.0, max(0.0, self.duration_s - 0.05))))

        init_end = self.duration_s if end_s is None else float(end_s)
        self.end_spin = QDoubleSpinBox()
        self.end_spin.setRange(0.05, self.duration_s)
        self.end_spin.setDecimals(2)
        self.end_spin.setSingleStep(0.05)
        self.end_spin.setSuffix(" s")
        self.end_spin.setValue(float(np.clip(init_end, 0.05, self.duration_s)))

        form.addRow("Start Time:", self.start_spin)
        form.addRow("End Time:", self.end_spin)
        layout.addLayout(form)

        btn_row = QHBoxLayout()
        self.preview_btn = QPushButton("Preview Trim")
        self.preview_btn.setEnabled(self.preview_fn is not None)
        self.preview_btn.clicked.connect(self._on_preview)
        self.copy_btn = QPushButton("Save as Trimmed Copy")
        self.replace_btn = QPushButton("Replace Original")
        self.cancel_btn = QPushButton("Cancel")
        self.copy_btn.clicked.connect(lambda: self._accept_mode("copy"))
        self.replace_btn.clicked.connect(lambda: self._accept_mode("replace"))
        self.cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.preview_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.copy_btn)
        btn_row.addWidget(self.replace_btn)
        btn_row.addWidget(self.cancel_btn)
        layout.addLayout(btn_row)

    def _valid_bounds(self):
        s = self.start_spin.value()
        e = self.end_spin.value()
        if e <= s + 0.05:
            QMessageBox.warning(
                self, "Invalid Trim Bounds", "End time must be at least 0.05s after Start time."
            )
            return None
        return (s, e)

    def _on_preview(self):
        bounds = self._valid_bounds()
        if bounds is not None and self.preview_fn is not None:
            self.preview_fn(*bounds)

    def _accept_mode(self, mode):
        if self._valid_bounds() is None:
            return
        self.chosen_mode = mode
        self.accept()

    def get_result(self):
        return self.chosen_mode, self.start_spin.value(), self.end_spin.value()



