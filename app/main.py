from datetime import datetime, timezone
import copy
import csv
import hashlib
import importlib.util
import json
import logging
import os
import shutil
import sys
import threading
import uuid
from collections import deque

import librosa
import matplotlib as mpl
from matplotlib import patheffects
import numpy as np
import pyaudio
import soundfile as sf
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import QEvent, QObject, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QFontDatabase, QIcon, QPalette, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QAction,
    QActionGroup,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QInputDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QFileDialog,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QToolButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

if __package__:
    from .dialogs import (
        BrightnessComparisonWidget,
        CALIBRATION_STEPS,
        CalibrationWizard,
        CustomPromptDialog,
        DEFAULT_SETTINGS,
        DeriveTargetProfileDialog,
        ImportAudioDialog,
        MAX_WINDOW_HEIGHT,
        MAX_WINDOW_WIDTH,
        MIN_WINDOW_HEIGHT,
        MIN_WINDOW_WIDTH,
        PitchPipePopup,
        SettingsDialog,
        THEME_PRESETS,
        TargetProfilesDialog,
        TrimClipDialog,
        WINDOW_RESOLUTION_PRESETS,
        find_appearance_preset,
        normalize_appearance_presets,
    )
    from .drills import DrillsTabWidget
    from .baselines import (
        assign_profile_to_device,
        delete_profile as delete_baseline_profile,
        duplicate_profile as duplicate_baseline_profile,
        get_profile,
        load_profile_store,
        make_profile,
        normalize_device_signature,
        rename_profile as rename_baseline_profile,
        save_profile_store,
        select_matching_profile,
        set_active_profile,
        signature_from_device_info,
    )
    from .analytics import coupling_frames, frames_from_clip_entries
    from .practice import (
        add_practice,
        backfill_missing_days,
        calendar_summary,
        load_practice_log,
        save_practice_log,
    )
    from .backup import export_backup, restore_backup, validate_backup
    from .playback import (
        InteractivePlaybackThread,
        TimeStretchWorker,
        playback_time_to_original,
    )
    from .library import (
        BatchReanalyzeWorker,
        ImportAudioWorker,
        MAX_IMPORT_DURATION_S,
        PRESET_TAGS,
        atomic_write_json,
        build_import_file_filter,
        derive_target_profile_from_stats,
        export_summary_csv,
        filter_recording_entries,
        normalize_clip_metadata,
        normalize_tags,
        sanitize_for_strict_json,
        slice_pcm_audio,
    )
    from .dsp import (
        BRIGHTNESS_METHODOLOGY_VERSION,
        BRIGHTNESS_MODE_VOICED,
        BRIGHTNESS_MODE_WHOLE_SPEECH,
        DEFAULT_BRIGHTNESS_MAX_HZ,
        DEFAULT_BRIGHTNESS_MIN_HZ,
        HAS_PARSELMOUTH,
        IncrementalSpectrogramBuffer,
        LivePitchTracker,
        PITCH_PIPE_MODES,
        PITCH_PIPE_TIMBRES,
        ResonanceSmoother,
        analyze_live_frame,
        apply_fade_envelope,
        check_baseline_compatibility,
        check_pitch_comparability,
        check_vowel_nucleus,
        compute_breathiness_metrics,
        compute_corrected_h1_h2,
        compute_cpp,
        compute_delta_f,
        compute_formants,
        compute_formant_profile,
        compute_live_formant_profile,
        compute_frame_brightness,
        compute_relative_brightness,
        compute_resonance_shift_pct,
        compute_voice_metrics,
        analyze_speech,
        classify_vowel,
        classify_vowel_reference,
        entry_delta_f,
        estimate_pitch_yin,
        hz_to_note_name,
        pitch_reliability,
        formant_reliability_by_formant,
        voice_quality_reliability,
        periodicity_from_hnr,
        recommended_pitch_window_length,
        refine_pitch_candidate,
        resolve_brightness_reference,
        resolve_resonance_reference,
        resonance_consistency,
        resonance_drift,
        rolling_brightness_stats,
        build_frame_measurements,
        manual_alignment_map,
        automatic_feature_alignment,
        automatic_audio_alignment,
        build_aligned_alternating_audio,
        summarize_repeatability,
        default_target_profile,
        load_target_profiles,
        save_target_profiles,
        synthesize_pitch_pipe_chunk,
        synthesize_pitch_pipe_glide,
        synthesize_pitch_pipe_tone,
        trimmed_brightness_smooth,
        validate_target_profile,
        parselmouth,
    )
    from .meters import (
        BreathinessMeter,
        DEFAULT_DARK_OUTLINE,
        ElidingLabel,
        InputLevelMeter,
        LinearMeter,
        OutlinedLabel,
        RelativeMeter,
        VowelSpacePlot,
        install_outlined_text_support,
    )
    from .live_plots import LivePlotsWidget, PyQtGraphVowelSpacePlot
    from .platform_support import (
        apply_qt_app_attributes,
        chromebook_microphone_help,
        configure_qt_environment,
        create_pyaudio,
        detect_runtime_environment,
        mono_to_channels,
        open_input_stream_with_fallback,
        open_output_stream_with_fallback,
        preferred_pitch_pipe_chunk_size,
        prepare_output_pcm,
        resolve_asset_path,
        resolve_audio_data_dir,
        resolve_input_device,
    )
else:
    from dialogs import (
        BrightnessComparisonWidget,
        CALIBRATION_STEPS,
        CalibrationWizard,
        CustomPromptDialog,
        DEFAULT_SETTINGS,
        DeriveTargetProfileDialog,
        ImportAudioDialog,
        MAX_WINDOW_HEIGHT,
        MAX_WINDOW_WIDTH,
        MIN_WINDOW_HEIGHT,
        MIN_WINDOW_WIDTH,
        PitchPipePopup,
        SettingsDialog,
        THEME_PRESETS,
        TargetProfilesDialog,
        TrimClipDialog,
        WINDOW_RESOLUTION_PRESETS,
        find_appearance_preset,
        normalize_appearance_presets,
    )
    from drills import DrillsTabWidget
    from baselines import (
        assign_profile_to_device,
        delete_profile as delete_baseline_profile,
        duplicate_profile as duplicate_baseline_profile,
        get_profile,
        load_profile_store,
        make_profile,
        normalize_device_signature,
        rename_profile as rename_baseline_profile,
        save_profile_store,
        select_matching_profile,
        set_active_profile,
        signature_from_device_info,
    )
    from analytics import coupling_frames, frames_from_clip_entries
    from practice import (
        add_practice,
        backfill_missing_days,
        calendar_summary,
        load_practice_log,
        save_practice_log,
    )
    from backup import export_backup, restore_backup, validate_backup
    from playback import (
        InteractivePlaybackThread,
        TimeStretchWorker,
        playback_time_to_original,
    )
    from library import (
        BatchReanalyzeWorker,
        ImportAudioWorker,
        MAX_IMPORT_DURATION_S,
        PRESET_TAGS,
        atomic_write_json,
        build_import_file_filter,
        derive_target_profile_from_stats,
        export_summary_csv,
        filter_recording_entries,
        normalize_clip_metadata,
        normalize_tags,
        sanitize_for_strict_json,
        slice_pcm_audio,
    )
    from dsp import (
        BRIGHTNESS_METHODOLOGY_VERSION,
        BRIGHTNESS_MODE_VOICED,
        BRIGHTNESS_MODE_WHOLE_SPEECH,
        DEFAULT_BRIGHTNESS_MAX_HZ,
        DEFAULT_BRIGHTNESS_MIN_HZ,
        HAS_PARSELMOUTH,
        IncrementalSpectrogramBuffer,
        LivePitchTracker,
        PITCH_PIPE_MODES,
        PITCH_PIPE_TIMBRES,
        ResonanceSmoother,
        analyze_live_frame,
        apply_fade_envelope,
        check_baseline_compatibility,
        check_pitch_comparability,
        check_vowel_nucleus,
        compute_breathiness_metrics,
        compute_corrected_h1_h2,
        compute_cpp,
        compute_delta_f,
        compute_formants,
        compute_formant_profile,
        compute_live_formant_profile,
        compute_frame_brightness,
        compute_relative_brightness,
        compute_resonance_shift_pct,
        compute_voice_metrics,
        analyze_speech,
        classify_vowel,
        classify_vowel_reference,
        entry_delta_f,
        estimate_pitch_yin,
        hz_to_note_name,
        pitch_reliability,
        formant_reliability_by_formant,
        voice_quality_reliability,
        periodicity_from_hnr,
        recommended_pitch_window_length,
        refine_pitch_candidate,
        resolve_brightness_reference,
        resolve_resonance_reference,
        resonance_consistency,
        resonance_drift,
        rolling_brightness_stats,
        build_frame_measurements,
        manual_alignment_map,
        automatic_feature_alignment,
        automatic_audio_alignment,
        build_aligned_alternating_audio,
        summarize_repeatability,
        default_target_profile,
        load_target_profiles,
        save_target_profiles,
        synthesize_pitch_pipe_chunk,
        synthesize_pitch_pipe_glide,
        synthesize_pitch_pipe_tone,
        trimmed_brightness_smooth,
        validate_target_profile,
        parselmouth,
    )
    from meters import (
        BreathinessMeter,
        DEFAULT_DARK_OUTLINE,
        ElidingLabel,
        InputLevelMeter,
        LinearMeter,
        OutlinedLabel,
        RelativeMeter,
        VowelSpacePlot,
        install_outlined_text_support,
    )
    from live_plots import LivePlotsWidget, PyQtGraphVowelSpacePlot
    from platform_support import (
        apply_qt_app_attributes,
        chromebook_microphone_help,
        configure_qt_environment,
        create_pyaudio,
        detect_runtime_environment,
        mono_to_channels,
        open_input_stream_with_fallback,
        open_output_stream_with_fallback,
        preferred_pitch_pipe_chunk_size,
        prepare_output_pcm,
        resolve_asset_path,
        resolve_audio_data_dir,
        resolve_input_device,
    )

READING_PROMPTS = (
    (
        "everyday_keys",
        "Everyday: The keys",
        "I left my keys beside the front door this morning.",
    ),
    (
        "everyday_coffee",
        "Everyday: Coffee",
        "Could you bring the blue folder when you come back?",
    ),
    (
        "everyday_train",
        "Everyday: The train",
        "The train is a little late, so we have time for coffee.",
    ),
    (
        "everyday_notes",
        "Everyday: The notes",
        "Please send the updated notes before lunch.",
    ),
    (
        "phonetic_original",
        "Original phonetic passage",
        "Bright yellow birds sing softly near the quiet stream. "
        "A friendly visitor asks, “Are you ready to leave?” "
        "We gather a few useful things and walk together.",
    ),
    (
        "rainbow_passage",
        "The Rainbow Passage (paste your copy)",
        "",
    ),
    (
        "comma_gets_a_cure",
        "Comma Gets a Cure (paste your copy)",
        "",
    ),
    ("custom", "Custom text", ""),
)


BUILTIN_READONLY_PROMPT_KEYS = frozenset({
    "everyday_keys",
    "everyday_coffee",
    "everyday_train",
    "everyday_notes",
    "phonetic_original",
})
PERSISTED_SLOT_KEYS = ("rainbow_passage", "comma_gets_a_cure", "custom")

ECHO_STATE_IDLE = "idle"
ECHO_STATE_LISTENING = "listening"
ECHO_STATE_ECHOING = "echoing"
ECHO_STATE_GUARD = "guard"
ECHO_STATE_PAUSED_PIPE = "paused_pitch_pipe"


def is_text_input_widget(widget):
    """Return True when keyboard focus is inside a text or numeric input control."""
    cur = widget
    while cur is not None:
        if isinstance(
            cur,
            (
                QLineEdit,
                QTextEdit,
                QPlainTextEdit,
                QAbstractSpinBox,
                QSpinBox,
                QDoubleSpinBox,
            ),
        ):
            return True
        if isinstance(cur, QComboBox) and cur.isEditable():
            return True
        cur = cur.parentWidget() if hasattr(cur, "parentWidget") else None
    return False


def move_clip_to_trash(wav_path, recordings_dir=None):
    """Move a .wav clip and its companion .json to recordings/_trash/ with collision safety."""
    if not wav_path:
        raise FileNotFoundError("No clip path provided.")
    base_dir = recordings_dir or os.path.dirname(wav_path)
    trash_dir = os.path.join(base_dir, "_trash")
    os.makedirs(trash_dir, exist_ok=True)

    stem = os.path.splitext(os.path.basename(wav_path))[0]
    src_json = os.path.splitext(wav_path)[0] + ".json"

    candidate_stem = stem
    suffix = 1
    while (
        os.path.exists(os.path.join(trash_dir, candidate_stem + ".wav"))
        or os.path.exists(os.path.join(trash_dir, candidate_stem + ".json"))
    ):
        candidate_stem = f"{stem}_{suffix}"
        suffix += 1

    dst_wav = os.path.join(trash_dir, candidate_stem + ".wav")
    shutil.move(wav_path, dst_wav)

    dst_json = None
    if os.path.exists(src_json):
        dst_json = os.path.join(trash_dir, candidate_stem + ".json")
        shutil.move(src_json, dst_json)

    return dst_wav, dst_json


def default_reading_prompts_store():
    """Return a clean default reading-prompt persistence structure (no copyrighted text)."""
    return {
        "version": 1,
        "slots": {key: "" for key in PERSISTED_SLOT_KEYS},
        "custom_prompts": [],
        "active_key": "everyday_keys",
    }


def load_reading_prompts(path):
    """Load persisted reading prompts from JSON, falling back cleanly if missing or corrupted."""
    store = default_reading_prompts_store()
    if not path or not os.path.exists(path):
        return store
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("Reading prompts file must contain a JSON object.")

        raw_slots = data.get("slots")
        if isinstance(raw_slots, dict):
            for key in PERSISTED_SLOT_KEYS:
                val = raw_slots.get(key)
                if isinstance(val, str):
                    store["slots"][key] = val

        raw_custom = data.get("custom_prompts")
        if isinstance(raw_custom, list):
            seen_ids = set()
            for entry in raw_custom:
                if not isinstance(entry, dict):
                    continue
                entry_id = str(entry.get("id") or "").strip()
                title = str(entry.get("title") or "").strip()
                text = entry.get("text")
                if not entry_id or not title or not isinstance(text, str):
                    continue
                if entry_id in seen_ids or entry_id in BUILTIN_READONLY_PROMPT_KEYS or entry_id in PERSISTED_SLOT_KEYS:
                    continue
                seen_ids.add(entry_id)
                store["custom_prompts"].append({"id": entry_id, "title": title, "text": text})

        active_key = data.get("active_key")
        if isinstance(active_key, str) and active_key.strip():
            store["active_key"] = active_key.strip()
    except (OSError, ValueError, TypeError) as exc:
        logging.warning("Could not load reading prompts from %s; using defaults: %s", path, exc)
        return default_reading_prompts_store()
    return store


def save_reading_prompts(path, store):
    """Atomically write reading prompts store to disk using temp file + os.replace."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = default_reading_prompts_store()
    if isinstance(store, dict):
        raw_slots = store.get("slots") or {}
        for key in PERSISTED_SLOT_KEYS:
            val = raw_slots.get(key, "")
            payload["slots"][key] = val if isinstance(val, str) else str(val or "")
        for entry in store.get("custom_prompts") or []:
            if isinstance(entry, dict):
                entry_id = str(entry.get("id") or "").strip()
                title = str(entry.get("title") or "").strip()
                text = entry.get("text", "")
                if entry_id and title and isinstance(text, str):
                    payload["custom_prompts"].append(
                        {"id": entry_id, "title": title, "text": text}
                    )
        active_key = store.get("active_key")
        if isinstance(active_key, str) and active_key.strip():
            payload["active_key"] = active_key.strip()

    temp_path = path + ".tmp"
    try:
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.flush()
        os.replace(temp_path, path)
    except Exception:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        raise


def _configure_transparent_canvas(canvas):
    canvas.setAttribute(Qt.WA_TranslucentBackground, True)
    canvas.setStyleSheet("background: transparent;")


def _wrap_tab_scrollable(content_widget):
    """Wrap a widget inside a transparent QScrollArea so window shrinking never clips controls."""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    scroll.viewport().setObjectName("tabScrollViewport")
    scroll.viewport().setAutoFillBackground(False)
    scroll.setStyleSheet(
        "QScrollArea { background: transparent; border: none; } "
        "QWidget#tabScrollViewport { background: transparent; }"
    )
    content_widget.setObjectName("tabScrollContent")
    content_widget.setAutoFillBackground(False)
    content_widget.setStyleSheet("#tabScrollContent { background: transparent; }")
    scroll.setWidget(content_widget)
    return scroll


# ================= Playback Thread =================


class PlaybackThread(QThread):
    error_occurred = pyqtSignal(str)

    def __init__(
        self, p, audio_data, sample_rate, chunk_size, output_device_index=None
    ):
        super().__init__()
        self.p = p
        self.audio_data = audio_data
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.output_device_index = output_device_index
        self._stop_requested = False

    def stop(self):
        self._stop_requested = True

    def run(self):
        stream = None
        try:
            if self.p is None:
                raise RuntimeError("Audio output is unavailable.")
            stream, out_rate, out_channels = open_output_stream_with_fallback(
                self.p,
                self.sample_rate,
                self.chunk_size,
                device_index=self.output_device_index,
                pyaudio_module=pyaudio,
            )
            pcm = prepare_output_pcm(
                self.audio_data, self.sample_rate, out_rate, out_channels
            )
            step = max(1, int(self.chunk_size)) * max(1, int(out_channels))
            for i in range(0, len(pcm), step):
                if self._stop_requested:
                    break
                chunk = pcm[i : i + step]
                stream.write(chunk.tobytes())
        except Exception as exc:
            self.error_occurred.emit(str(exc))
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass


class PitchPipeThread(QThread):
    """Non-blocking click-free pitch pipe playback thread supporting pulse, hold, drone, and glide."""

    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        p,
        sample_rate,
        mode,
        freq_hz,
        timbre="sine",
        output_device_index=None,
        start_freq_hz=None,
        chunk_size=None,
    ):
        super().__init__()
        self.p = p
        self.sample_rate = int(sample_rate)
        self.mode = str(mode)
        self.output_device_index = output_device_index
        self.start_freq_hz = start_freq_hz
        self.chunk_size = (
            int(chunk_size)
            if chunk_size is not None
            else preferred_pitch_pipe_chunk_size(512)
        )
        self._lock = threading.Lock()
        self._freq_hz = float(freq_hz)
        self._timbre = str(timbre)
        self._stop_requested = False

    def set_frequency(self, freq_hz):
        with self._lock:
            self._freq_hz = float(freq_hz)

    def set_timbre(self, timbre):
        if timbre in PITCH_PIPE_TIMBRES:
            with self._lock:
                self._timbre = str(timbre)

    def stop(self):
        with self._lock:
            self._stop_requested = True

    def run(self):
        stream = None
        try:
            if self.p is None:
                raise RuntimeError("Audio output is unavailable.")
            stream, out_rate, out_channels = open_output_stream_with_fallback(
                self.p,
                self.sample_rate,
                self.chunk_size,
                device_index=self.output_device_index,
                pyaudio_module=pyaudio,
            )

            with self._lock:
                freq = self._freq_hz
                timbre = self._timbre
                stop_req = self._stop_requested

            if stop_req:
                return

            if self.mode in ("pulse", "glide"):
                if self.mode == "glide":
                    samples_f = synthesize_pitch_pipe_glide(
                        freq,
                        start_freq_hz=self.start_freq_hz,
                        glide_s=0.5,
                        hold_s=0.8,
                        sample_rate=out_rate,
                        timbre=timbre,
                        amplitude=0.35,
                        fade_ms=12.0,
                    )
                else:
                    samples_f = synthesize_pitch_pipe_tone(
                        freq,
                        duration_s=1.0,
                        sample_rate=out_rate,
                        timbre=timbre,
                        amplitude=0.35,
                        fade_ms=12.0,
                    )
                pcm = np.clip(samples_f * 32767.0, -32768, 32767).astype(np.int16)
                for i in range(0, len(pcm), self.chunk_size):
                    with self._lock:
                        if self._stop_requested:
                            tail_f = samples_f[i : min(len(samples_f), i + self.chunk_size)]
                            if tail_f.size > 0:
                                tail_f = apply_fade_envelope(
                                    tail_f, out_rate, fade_in_ms=0.0, fade_out_ms=12.0
                                )
                                tail_pcm = np.clip(tail_f * 32767.0, -32768, 32767).astype(np.int16)
                                stream.write(mono_to_channels(tail_pcm, out_channels).tobytes())
                            break
                    stream.write(
                        mono_to_channels(
                            pcm[i : i + self.chunk_size], out_channels
                        ).tobytes()
                    )
                return

            # Continuous phase-locked chunk loop for hold and drone modes
            phase = 0.0
            prev_freq = freq
            fade_in_samples = max(2, int(round(0.012 * out_rate)))
            fade_in_pos = 0
            while True:
                with self._lock:
                    stop_req = self._stop_requested
                    target_freq = self._freq_hz
                    timbre = self._timbre
                if stop_req:
                    fade_out_n = max(2, int(round(0.012 * out_rate)))
                    tail_f, phase = synthesize_pitch_pipe_chunk(
                        target_freq,
                        fade_out_n,
                        sample_rate=out_rate,
                        phase=phase,
                        timbre=timbre,
                        amplitude=0.35,
                        prev_freq_hz=prev_freq,
                    )
                    tail_f = apply_fade_envelope(
                        tail_f, out_rate, fade_in_ms=0.0, fade_out_ms=12.0
                    )
                    tail_pcm = np.clip(tail_f * 32767.0, -32768, 32767).astype(np.int16)
                    stream.write(mono_to_channels(tail_pcm, out_channels).tobytes())
                    break

                chunk_f, phase = synthesize_pitch_pipe_chunk(
                    target_freq,
                    self.chunk_size,
                    sample_rate=out_rate,
                    phase=phase,
                    timbre=timbre,
                    amplitude=0.35,
                    prev_freq_hz=prev_freq,
                )
                prev_freq = target_freq
                if fade_in_pos < fade_in_samples:
                    take = min(chunk_f.size, fade_in_samples - fade_in_pos)
                    idx = np.arange(fade_in_pos, fade_in_pos + take, dtype=np.float64)
                    ramp = 0.5 * (1.0 - np.cos(np.pi * idx / max(1, fade_in_samples - 1)))
                    chunk_f = chunk_f.copy()
                    chunk_f[:take] *= ramp.astype(np.float32)
                    fade_in_pos += take

                chunk_pcm = np.clip(chunk_f * 32767.0, -32768, 32767).astype(np.int16)
                stream.write(mono_to_channels(chunk_pcm, out_channels).tobytes())
        except Exception as exc:
            self.error_occurred.emit(str(exc))
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass


class MainWindowShortcutFilter(QObject):
    """Focus-safe application event filter for VoiceTrain main window shortcuts."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window

    def eventFilter(self, obj, event):
        if event.type() != QEvent.KeyPress or getattr(self.window, "_closed", False):
            return False
        if QApplication.activeModalWidget() is not None:
            return False
        target_win = obj.window() if isinstance(obj, QWidget) else None
        popup = getattr(self.window, "pitch_pipe_popup", None)
        if target_win not in (self.window, popup):
            return False
        return self.window._handle_shortcut_key_event(obj, event)


class LiveDspWorker(QThread):
    """Dedicated background worker computing live DSP and incremental spectrogram columns."""

    frame_ready = pyqtSignal(object)

    def __init__(
        self,
        sample_rate,
        display_seconds,
        n_fft=2048,
        hop_length=512,
        max_freq=4000.0,
        parent=None,
    ):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_requested = False
        self._latest_request = None
        self._pending_spec_chunks = deque()
        self._pending_spec_samples = 0
        self._max_pending_spec_samples = max(
            1, int(round(float(sample_rate) * float(display_seconds)))
        )
        self._spec_reset_params = None
        self._spec_buffer = IncrementalSpectrogramBuffer(
            sample_rate=sample_rate,
            display_seconds=display_seconds,
            n_fft=n_fft,
            hop_length=hop_length,
            max_freq=max_freq,
        )

    def submit_frame(self, audio_window, new_spec_chunks, config):
        """Submit latest audio window (latest-frame-wins) plus ordered spectrogram chunks."""
        with self._cond:
            if self._stop_requested:
                return
            for chunk in new_spec_chunks or ():
                if chunk is not None and len(chunk) > 0:
                    self._pending_spec_chunks.append(chunk)
                    self._pending_spec_samples += len(chunk)
            while (
                len(self._pending_spec_chunks) > 1
                and self._pending_spec_samples - len(self._pending_spec_chunks[0])
                >= self._max_pending_spec_samples
            ):
                removed = self._pending_spec_chunks.popleft()
                self._pending_spec_samples -= len(removed)
            self._latest_request = (audio_window, config)
            self._cond.notify()

    def request_spec_reset(
        self, sample_rate, display_seconds, n_fft=2048, hop_length=512, max_freq=4000.0
    ):
        with self._cond:
            self._spec_reset_params = (
                sample_rate,
                display_seconds,
                n_fft,
                hop_length,
                max_freq,
            )
            self._pending_spec_chunks.clear()
            self._pending_spec_samples = 0
            self._max_pending_spec_samples = max(
                1, int(round(float(sample_rate) * float(display_seconds)))
            )
            self._cond.notify()

    def stop(self):
        with self._cond:
            self._stop_requested = True
            self._latest_request = None
            self._pending_spec_chunks.clear()
            self._pending_spec_samples = 0
            self._cond.notify_all()

    def run(self):
        while True:
            with self._cond:
                while (
                    not self._stop_requested
                    and self._latest_request is None
                    and self._spec_reset_params is None
                    and not self._pending_spec_chunks
                ):
                    self._cond.wait()
                if self._stop_requested:
                    return
                reset_params = self._spec_reset_params
                self._spec_reset_params = None
                spec_chunks = list(self._pending_spec_chunks)
                self._pending_spec_chunks.clear()
                self._pending_spec_samples = 0
                req = self._latest_request
                self._latest_request = None

            if reset_params is not None:
                sr, disp, nfft, hop, mfreq = reset_params
                self._spec_buffer.reconfigure(
                    sample_rate=sr,
                    display_seconds=disp,
                    n_fft=nfft,
                    hop_length=hop,
                    max_freq=mfreq,
                )
                self._spec_buffer.reset()

            spec_updated = False
            if spec_chunks:
                if len(spec_chunks) == 1:
                    added = self._spec_buffer.append_audio(spec_chunks[0])
                else:
                    added = self._spec_buffer.append_audio(np.concatenate(spec_chunks))
                spec_updated = added > 0

            if req is not None:
                audio_window, config = req
                self._spec_buffer.reconfigure(
                    sample_rate=config.get("sample_rate"),
                    display_seconds=config.get("display_seconds"),
                    n_fft=config.get("spec_n_fft"),
                    hop_length=config.get("hop_length"),
                    max_freq=config.get("max_freq"),
                )
                payload = analyze_live_frame(audio_window, config)
                if spec_updated:
                    payload["spec_buffer"] = self._spec_buffer.buffer.copy()
                self.frame_ready.emit(payload)
            elif spec_updated:
                self.frame_ready.emit(
                    {
                        "status": "spec_only",
                        "spec_buffer": self._spec_buffer.buffer.copy(),
                    }
                )


class ClipAnalysisWorker(QThread):
    analysis_ready = pyqtSignal(str, object)
    analysis_failed = pyqtSignal(str, str)

    def __init__(self, analyzer, path, samples, sample_rate, settings, baselines):
        super().__init__()
        self.analyzer = analyzer
        self.path = path
        self.samples = samples.copy()
        self.sample_rate = sample_rate
        self.settings = settings
        self.baselines = baselines

    def run(self):
        try:
            stats = self.analyzer._analyze_clip(
                self.samples,
                sample_rate=self.sample_rate,
                settings=self.settings,
                baselines=self.baselines,
            )
        except Exception as exc:
            self.analysis_failed.emit(self.path, str(exc))
        else:
            self.analysis_ready.emit(self.path, stats)


class AlignmentWorker(QThread):
    alignment_ready = pyqtSignal(str, str, object)
    alignment_failed = pyqtSignal(str)

    def __init__(self, path_a, path_b):
        super().__init__()
        self.path_a = path_a
        self.path_b = path_b

    def run(self):
        try:
            samples_a, sample_rate_a = sf.read(self.path_a, dtype="float32", always_2d=True)
            samples_b, sample_rate_b = sf.read(self.path_b, dtype="float32", always_2d=True)
            result = automatic_audio_alignment(
                samples_a, sample_rate_a, samples_b, sample_rate_b
            )
        except Exception as exc:
            self.alignment_failed.emit(str(exc))
        else:
            self.alignment_ready.emit(self.path_a, self.path_b, result)


class AlignedPlaybackWorker(QThread):
    playback_ready = pyqtSignal(object, int)
    playback_failed = pyqtSignal(str)

    def __init__(self, path_a, path_b, anchors):
        super().__init__()
        self.path_a = path_a
        self.path_b = path_b
        self.anchors = list(anchors)

    def run(self):
        try:
            samples_a, sample_rate_a = sf.read(self.path_a, dtype="float32", always_2d=True)
            samples_b, sample_rate_b = sf.read(self.path_b, dtype="float32", always_2d=True)
            audio, sample_rate = build_aligned_alternating_audio(
                samples_a, sample_rate_a, samples_b, sample_rate_b, self.anchors
            )
            pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
        except Exception as exc:
            self.playback_failed.emit(str(exc))
        else:
            self.playback_ready.emit(pcm, sample_rate)


# ================= Main Application =================


class VoiceTrainApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self._ui_ready = False
        self._closed = False
        self.setWindowTitle("Voice Training App")
        self.setMinimumSize(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)
        self.resize(1380, 880)

        self.audio_dir = resolve_audio_data_dir(__file__)
        self.recordings_dir = os.path.join(self.audio_dir, "recordings")
        os.makedirs(self.recordings_dir, exist_ok=True)
        self.baseline_path = os.path.join(self.audio_dir, "baseline.json")
        self.baselines_path = os.path.join(self.audio_dir, "baselines.json")
        self.settings_path = os.path.join(self.audio_dir, "settings.json")
        self.practice_log_path = os.path.join(self.audio_dir, "practice_log.json")
        self.settings = self._load_settings()
        self.recent_processing_errors = deque(maxlen=20)
        stored_profiles = self.settings.get("target_profiles", [])
        valid_profiles = []
        if isinstance(stored_profiles, list):
            for profile in stored_profiles:
                try:
                    valid_profiles.append(validate_target_profile(profile))
                except ValueError as exc:
                    print(f"Skipping invalid target profile: {exc}")
        if not valid_profiles:
            valid_profiles = [default_target_profile(self.settings)]
        self.settings["target_profiles"] = valid_profiles
        if self.settings.get("active_target_profile") not in [
            profile["name"] for profile in valid_profiles
        ]:
            self.settings["active_target_profile"] = valid_profiles[0]["name"]
        self._apply_target_profile_values(self.settings["active_target_profile"])
        self.practice_session_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self._normalize_diagram_opacity()
        self.background_pixmap = QPixmap()
        self._cached_bg_key = None
        self._cached_bg_pixmap = QPixmap()
        self._apply_theme()
        self.setAutoFillBackground(True)
        self._apply_background_image()

        self.p, self._pyaudio_init_error = create_pyaudio(pyaudio)
        self.input_device_info = None
        self.input_host_api_name = ""
        try:
            if self.p is None:
                raise RuntimeError(self._pyaudio_init_error or "PyAudio unavailable.")
            input_device_index = self.settings.get("input_device_index")
            resolved_idx, dev_info = resolve_input_device(self.p, input_device_index)
            if int(dev_info.get("maxInputChannels", 0)) <= 0:
                raise ValueError("Selected audio device has no input channels.")
            self.sample_rate = int(dev_info.get("defaultSampleRate", 44100)) or 44100
            self.input_device_info = dict(dev_info)
            host_api_index = int(dev_info.get("hostApi", 0))
            try:
                self.input_host_api_name = str(
                    self.p.get_host_api_info_by_index(host_api_index).get("name", "")
                )
            except Exception:
                self.input_host_api_name = ""
            print(
                f"Using input device [{resolved_idx}]: {dev_info['name']} @ {self.sample_rate} Hz"
            )
        except Exception as exc:
            self.sample_rate = 44100
            self.input_device_signature = normalize_device_signature(
                "Unknown input", "", self.sample_rate
            )
            self.recent_processing_errors.append(
                f"Audio input initialization: {exc}; using 44100 Hz until a device is selected."
            )
            print(f"Audio input warning: {exc}; using 44100 Hz until a device is selected.")

        self.chunk_size = 1024
        self.spec_n_fft = 2048
        self.hop_length = 512
        self.max_freq = 4000
        self.save_seconds = 10
        self.update_interval_ms = 40

        self.spec_ring_buffer = IncrementalSpectrogramBuffer(
            sample_rate=self.sample_rate,
            display_seconds=int(self.settings.get("display_seconds", 3)),
            n_fft=self.spec_n_fft,
            hop_length=self.hop_length,
            max_freq=self.max_freq,
        )
        self.max_freq_bin = self.spec_ring_buffer.n_freq_bins

        if self.input_device_info is not None:
            self.input_device_signature = signature_from_device_info(
                self.input_device_info, self.input_host_api_name
            )
        self.baselines = self._load_baselines()
        self._last_calendar_voiced_seconds = 0.0
        self._pending_practice_deltas = {}
        self._calendar_session_recorded = False
        try:
            self.practice_log = load_practice_log(self.practice_log_path)
        except (OSError, ValueError) as exc:
            self.recent_processing_errors.append(f"Practice calendar load: {exc}")
            self.practice_log = {"schema_version": 1, "days": {}}
        self.res_shift_smooth = deque(maxlen=self.settings["resonance_smoothing"])
        self.weight_shift_smooth = deque(maxlen=self.settings["resonance_smoothing"])
        b_smooth = max(
            1,
            int(
                self.settings.get(
                    "brightness_smoothing", DEFAULT_SETTINGS["brightness_smoothing"]
                )
            ),
        )
        self.brightness_hz_smooth = deque(maxlen=b_smooth)
        self.brightness_pct_smooth = deque(maxlen=b_smooth)
        self.resonance_smoother = ResonanceSmoother(
            median_window=max(5, min(7, b_smooth)),
            ema_alpha=0.30,
            max_jump_pct=25.0,
            hold_max_ticks=4,
        )
        self.pitch_tracker = LivePitchTracker(
            median_window=3,
            max_jump_semitones=10.5,
            min_voicing_confidence=float(
                self.settings.get("minimum_pitch_reliability", 0.35)
            ),
        )
        self.pitch_history = deque()
        self.f1_history = deque()
        self.f2_history = deque()
        self.f3_history = deque()
        self.brightness_raw_hz_history = deque()
        self.brightness_smooth_hz_history = deque()
        self.brightness_raw_pct_history = deque()
        self.brightness_smooth_pct_history = deque()
        self.brightness_valid_history = deque()
        self.scatter_history = deque()
        self._last_brightness_ref_tag = None
        self._pending_ref_tag = None
        self._pending_ref_count = 0
        self._apply_history_settings()

        # Speech segmentation (VAD) state
        try:
            noise_gate_threshold = float(
                self.settings.get("noise_gate_threshold", 0.012)
            )
        except (TypeError, ValueError):
            noise_gate_threshold = DEFAULT_SETTINGS["noise_gate_threshold"]
        self.vad_rms_threshold = float(np.clip(noise_gate_threshold, 0.001, 0.05))
        self.settings["noise_gate_threshold"] = self.vad_rms_threshold
        self.max_segment_samples = self.sample_rate * 10
        self.min_segment_samples = int(self.sample_rate * 0.4)
        self.silence_end_samples = int(self.sample_rate * 0.7)
        self.tail_keep_samples = int(self.sample_rate * 0.15)
        pre_roll_chunks = max(1, int(0.25 * self.sample_rate / self.chunk_size))
        self.vad_pre_roll = deque(maxlen=pre_roll_chunks)
        self.vad_queue = deque()
        self.in_speech = False
        self.speech_chunks = []
        self.speech_samples = 0
        self.silence_samples = 0

        self.audio_lock = threading.Lock()
        self.audio_chunks = deque()
        self.total_samples = 0
        self._spec_pending_chunks = deque()
        self._spec_pending_samples = 0
        self.live_dsp_worker = None
        self.recording = False
        self.stream = None
        self.playback_thread = None
        self.echo_playback_thread = None
        self.pitch_pipe_thread = None
        self.analysis_threads = {}
        self.alignment_worker = None
        self.aligned_playback_worker = None
        self.alignment_result = None
        self.manual_alignment_anchors = []
        self.last_recording_path = None
        self.selected_recording_path = None
        self.ab_paths = {"A": None, "B": None}
        self.ab_queue = []
        self._updating_recording_details = False

        # Echo Practice & in-memory phrase replay state
        self.echo_practice_enabled = bool(self.settings.get("echo_practice_enabled", False))
        self.echo_state = ECHO_STATE_IDLE
        self.echo_guard_ms = 350
        self._echo_suppress_vad = False
        self.last_phrase_audio = None
        self.last_phrase_sample_rate = self.sample_rate
        self._last_phrase_wav_path = None
        self._prefer_memory_replay = False

        # Preallocated input meter scratch buffer & pending accumulators (zero audio-callback allocs)
        self._meter_scratch = np.empty(self.chunk_size, dtype=np.float32)
        self._meter_pending_peak = 0.0
        self._meter_pending_sq_sum = 0.0
        self._meter_pending_samples = 0

        # Reading prompts persistence
        self.reading_prompts_path = os.path.join(self.audio_dir, "reading_prompts.json")
        self.reading_prompts_store = load_reading_prompts(self.reading_prompts_path)
        self._updating_reading_prompt_ui = False

        # Pitch Pipe state
        self._pitch_pipe_freq_hz = self._resolve_initial_pitch_pipe_hz()
        self._pitch_pipe_mode = str(self.settings.get("pitch_pipe_mode", "pulse"))
        if self._pitch_pipe_mode not in PITCH_PIPE_MODES:
            self._pitch_pipe_mode = "pulse"
        self._pitch_pipe_timbre = str(self.settings.get("pitch_pipe_timbre", "sine"))
        if self._pitch_pipe_timbre not in PITCH_PIPE_TIMBRES:
            self._pitch_pipe_timbre = "sine"
        self._pitch_pipe_glide = bool(self.settings.get("pitch_pipe_glide", False))
        self._pitch_pipe_is_drone = False

        # Live readout anti-flicker hold state (UI labels/meters only; plots remain exact)
        self._live_display_hold_max_ticks = 3
        self._live_pitch_miss_ticks = 0
        self._live_formant_miss_ticks = 0
        self._live_brightness_miss_ticks = 0

        # Tier 2 state: Manual record, Interactive scrubber/loop/speed, Library search/batch
        self.capture_mode = str(self.settings.get("capture_mode", "vad"))
        if self.capture_mode not in ("vad", "manual"):
            self.capture_mode = "vad"
        self._manual_record_chunks = []
        self._manual_record_samples = 0
        self._playback_speed = 1.0
        self._stretch_cache = {}
        self._stretch_worker = None
        self._import_worker = None
        self._batch_worker = None
        self._loop_region = None
        self._loop_enabled = False
        self._active_playback_path = None
        self._active_playback_dur_s = 0.0
        self._playhead_time_s = None
        self._rec_playhead_line = None
        self._formant_playhead_line = None
        self._rec_region_patch = None
        self._formant_region_patch = None
        self._formant_track_ax = None
        self._plot_drag_state = None
        self._all_recording_entries = []
        self._active_filter_tags = set()
        self._tag_chip_buttons = {}

        # Live plot widget & vowel space plot (PyQtGraph)
        self.live_plots = LivePlotsWidget()
        self.canvas = self.live_plots
        self.vowel_space_plot = PyQtGraphVowelSpacePlot()
        self.vowel_space_plot.set_formants_available(HAS_PARSELMOUTH)
        self.vowel_space_plot.set_baselines(self.baselines)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_audio_and_ui)
        self.echo_guard_timer = QTimer(self)
        self.echo_guard_timer.setSingleShot(True)
        self.echo_guard_timer.timeout.connect(self._on_echo_guard_finished)
        self.reading_prompts_save_timer = QTimer(self)
        self.reading_prompts_save_timer.setSingleShot(True)
        self.reading_prompts_save_timer.setInterval(350)
        self.reading_prompts_save_timer.timeout.connect(self._persist_reading_prompts)
        self.noise_gate_save_timer = QTimer(self)
        self.noise_gate_save_timer.setSingleShot(True)
        self.noise_gate_save_timer.setInterval(400)
        self.noise_gate_save_timer.timeout.connect(self._save_settings)
        self.practice_log_save_timer = QTimer(self)
        self.practice_log_save_timer.setInterval(5000)
        self.practice_log_save_timer.timeout.connect(self._flush_practice_log)
        self.practice_log_save_timer.start()
        self.window_geometry_save_timer = QTimer(self)
        self.window_geometry_save_timer.setSingleShot(True)
        self.window_geometry_save_timer.setInterval(500)
        self.window_geometry_save_timer.timeout.connect(self._save_settings)

        # Practice tab widgets
        self.reading_prompt_toggle = QToolButton()
        self.reading_prompt_toggle.setText("Reading Prompts")
        self.reading_prompt_toggle.setCheckable(True)
        self.reading_prompt_toggle.setArrowType(Qt.RightArrow)
        self.reading_prompt_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.reading_prompt_combo = QComboBox()
        self.reading_prompt_text = QPlainTextEdit()
        self.reading_prompt_text.setPlaceholderText(
            "Paste a passage you have permission to use, or enter your own text."
        )
        self.reading_prompt_text.setToolTip(
            "The named published passages are text slots; paste your authorized copy."
        )
        self.reading_prompt_text.setMaximumHeight(100)
        self.prompt_add_button = QPushButton("Add Prompt...")
        self.prompt_edit_button = QPushButton("Edit...")
        self.prompt_delete_button = QPushButton("Delete")
        self.prompt_clear_button = QPushButton("Clear Slot")
        self.reading_prompt_panel = QWidget()
        self._active_reading_prompt = None
        self._rebuild_reading_prompt_combo(
            select_key=self.reading_prompts_store.get("active_key", "everyday_keys")
        )
        self.record_button = QPushButton("Start Recording")
        self.record_button.setToolTip("Start or stop live practice recording (Space)")
        self.calibrate_button = QPushButton("Calibrate Baseline...")
        self.baseline_profile_combo = QComboBox()
        self.baseline_profile_combo.setMinimumContentsLength(12)
        self.baseline_profile_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.baseline_profile_actions_button = QToolButton()
        self.baseline_profile_actions_button.setText("Mic Profile Actions")
        self.baseline_profile_actions_button.setPopupMode(QToolButton.InstantPopup)
        self.baseline_profile_menu = QMenu(self.baseline_profile_actions_button)
        for label, callback in (
            ("Create / Calibrate New Profile...", self._create_baseline_profile),
            ("Recalibrate Active Profile...", self.open_calibration_wizard),
            ("Rename Active Profile...", self._rename_baseline_profile),
            ("Duplicate Active Profile...", self._duplicate_baseline_profile),
            ("Delete Active Profile...", self._delete_baseline_profile),
            ("Assign Active Profile to Current Mic", self._assign_baseline_profile),
        ):
            action = self.baseline_profile_menu.addAction(label)
            action.triggered.connect(
                lambda _checked=False, cb=callback: cb()
            )
        self.baseline_profile_actions_button.setMenu(self.baseline_profile_menu)
        self.baseline_profile_mismatch_label = ElidingLabel("", max_lines=1)
        self.baseline_profile_mismatch_label.setStyleSheet(
            "color: #ff9f1c; font-weight: bold;"
        )
        self.baseline_profile_mismatch_label.setVisible(False)
        self.calibrate_new_mic_profile_button = QPushButton(
            "Calibrate New Profile for This Mic"
        )
        self.calibrate_new_mic_profile_button.setVisible(False)
        self.toolbar_target_profile_combo = QComboBox()
        self.toolbar_target_profile_combo.setMinimumContentsLength(10)
        self.toolbar_target_profile_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.toolbar_target_profile_combo.addItems(
            [profile["name"] for profile in self.settings.get("target_profiles", [])]
        )
        self.toolbar_target_profile_combo.setCurrentText(
            self.settings.get("active_target_profile", "Default")
        )
        self._refresh_baseline_profile_controls()
        self.ref_mode_combo = QComboBox()
        self.ref_mode_combo.addItems([
            "Ref: Speaking",
            "Ref: Auto (Vowel-Aware)",
            "Ref: /a/ (ah)",
            "Ref: /i/ (ee)",
            "Ref: /u/ (oo)",
        ])
        saved_ref_mode = str(self.settings.get("brightness_ref_mode", "Ref: Speaking"))
        if (
            not getattr(self, "_saved_ref_mode_explicit", False)
            and self._has_multi_vowel_calibration(self.baselines)
        ):
            saved_ref_mode = "Ref: Auto (Vowel-Aware)"
            self.settings["brightness_ref_mode"] = saved_ref_mode
        ref_idx = self.ref_mode_combo.findText(saved_ref_mode)
        if ref_idx >= 0:
            self.ref_mode_combo.setCurrentIndex(ref_idx)
        self.ref_mode_combo.setToolTip(
            "Auto smoothly blends calibrated /a/, /i/, and /u/ baselines by formant proximity, "
            "falling back to Speaking when formants are uncertain; use Speaking for baseline speech."
        )
        self.resonance_metric_combo = QComboBox()
        self.resonance_metric_combo.addItem("Metric: Formant ΔF (Primary)", "delta_f")
        self.resonance_metric_combo.addItem("Metric: Spectral Centroid", "centroid")
        r_metric_idx = self.resonance_metric_combo.findData(
            str(self.settings.get("resonance_metric", "delta_f"))
        )
        self.resonance_metric_combo.setCurrentIndex(max(0, r_metric_idx))
        self.resonance_metric_combo.setToolTip(
            "Formant ΔF tracks vocal-tract resonance spacing (F1/F2/F3) independent of loudness; "
            "Spectral Centroid tracks overall spectral energy distribution."
        )
        self.brightness_mode_combo = QComboBox()
        self.brightness_mode_combo.addItem("Mode: Voiced", BRIGHTNESS_MODE_VOICED)
        self.brightness_mode_combo.addItem("Mode: Whole Speech", BRIGHTNESS_MODE_WHOLE_SPEECH)
        b_mode_idx = self.brightness_mode_combo.findData(
            self.settings.get("brightness_mode", BRIGHTNESS_MODE_VOICED)
        )
        self.brightness_mode_combo.setCurrentIndex(max(0, b_mode_idx))
        self.brightness_mode_combo.setToolTip(
            "Voiced Brightness (primary) excludes unvoiced consonants/noise; "
            "Whole-Speech includes unvoiced consonants."
        )
        self.brightness_graph_scale_combo = QComboBox()
        self.brightness_graph_scale_combo.addItem("Graph: Relative (%)", "relative")
        self.brightness_graph_scale_combo.addItem("Graph: Absolute (Hz)", "absolute")
        b_scale_idx = self.brightness_graph_scale_combo.findData(
            self.settings.get("brightness_graph_scale", "relative")
        )
        self.brightness_graph_scale_combo.setCurrentIndex(max(0, b_scale_idx))
        self.brightness_diagnostics_checkbox = QCheckBox("Diagnostics")
        self.brightness_diagnostics_checkbox.setChecked(
            bool(self.settings.get("show_brightness_diagnostics", False))
        )
        self.brightness_check_button = QPushButton("Brightness Check")
        self.brightness_check_button.setToolTip(
            "Open Personal Perceptual Validation (A/B listening vs brightness metrics)."
        )
        self.brightness_subtitle_label = ElidingLabel(
            "Formant-spacing resonance (ΔF) relative to your calibrated reference."
            if self._effective_resonance_metric() == "delta_f"
            else "Spectral brightness estimate relative to your calibrated reference.",
            max_lines=1,
        )
        self.brightness_subtitle_label.setStyleSheet("font-style: italic; font-size: 11px; opacity: 0.85;")
        self.brightness_subtitle_label.setToolTip(self.brightness_subtitle_label.text())
        self.brightness_quality_label = ElidingLabel(
            "Ref: --  |  Valid: --%  |  Quality: --", max_lines=1
        )
        self.brightness_quality_label.setToolTip(self.brightness_quality_label.text())
        self.brightness_diagnostics_label = ElidingLabel(
            "Hi/Lo: -- dB  |  Slope: -- dB/kHz  |  Hi-Harm: --  |  F1/F2/F3: --",
            max_lines=1,
        )
        self.brightness_diagnostics_label.setToolTip(self.brightness_diagnostics_label.text())
        self.brightness_diagnostics_label.setVisible(
            bool(self.settings.get("show_brightness_diagnostics", False))
        )
        self.brightness_warning_label = ElidingLabel("", max_lines=1)
        self.brightness_warning_label.setStyleSheet("color: #ff9f1c; font-size: 11px;")
        self.brightness_warning_label.setVisible(False)
        self.replay_last_button = QPushButton("Replay Last Clip")
        self.replay_last_button.setToolTip("Replay the most recent captured phrase (R)")
        self.replay_last_button.setEnabled(False)
        self.dont_save_checkbox = QCheckBox("Don't Save Clips")
        self.dont_save_checkbox.setToolTip(
            "Warm-up Mode: skip saving clips to disk while keeping live feedback, Echo Practice, and Replay Last Clip."
        )
        self.capture_mode_combo = QComboBox()
        self.capture_mode_combo.addItem("Auto-Clip (VAD, ≤10 s)", "vad")
        self.capture_mode_combo.addItem("Manual Record (Continuous)", "manual")
        self.capture_mode_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.capture_mode_combo.setMinimumContentsLength(14)
        cm_idx = self.capture_mode_combo.findData(self.capture_mode)
        self.capture_mode_combo.setCurrentIndex(max(0, cm_idx))
        self.capture_mode_combo.setToolTip(
            "Auto-Clip splits phrases on pauses (up to 10s). Manual Record captures continuously until stopped."
        )
        self.manual_record_timer_label = QLabel("")
        self.manual_record_timer_label.setVisible(False)
        self.echo_practice_checkbox = QCheckBox("Echo Practice")
        self.echo_practice_checkbox.setChecked(self.echo_practice_enabled)
        self.echo_practice_checkbox.setToolTip(
            "Automatically replay each spoken phrase after you pause, pausing mic capture during playback."
        )
        self.echo_status_label = QLabel()
        self.echo_status_label.setMinimumWidth(88)
        self._set_echo_state(ECHO_STATE_IDLE)

        self.pitch_pipe_button = QPushButton()
        self.pitch_pipe_button.setToolTip("Play / toggle target pitch pipe reference tone (P)")
        self.pitch_pipe_options_button = QToolButton()
        self.pitch_pipe_options_button.setText("▾")
        self.pitch_pipe_options_button.setFixedWidth(24)
        self.pitch_pipe_options_button.setToolTip(
            "Open Pitch Pipe keyboard, mode (Pulse/Hold/Drone), timbre, and glide options"
        )
        self.pitch_pipe_popup = PitchPipePopup(self)
        self.pitch_pipe_popup.set_state(
            self._pitch_pipe_freq_hz,
            mode=self._pitch_pipe_mode,
            timbre=self._pitch_pipe_timbre,
            glide=self._pitch_pipe_glide,
            sync_octave=True,
        )
        self._update_pitch_pipe_button_text()

        self.noise_gate_slider = QSlider(Qt.Horizontal)
        self.noise_gate_slider.setRange(1, 50)
        self.noise_gate_slider.setValue(int(round(self.vad_rms_threshold * 1000)))
        self.noise_gate_value_label = OutlinedLabel()
        self._update_noise_gate_label(self.noise_gate_slider.value())
        self.input_level_meter = InputLevelMeter(gate_rms=self.vad_rms_threshold)
        self.pitch_display = ElidingLabel("Pitch: -- Hz (--)", max_lines=1)
        self.formant_display = ElidingLabel(
            "F1: -- | F2: -- | F3: -- Hz"
            if HAS_PARSELMOUTH
            else "Formants: pip install praat-parselmouth",
            max_lines=1,
        )
        self.confidence_display = ElidingLabel(
            "CPP estimate: -- dB  |  H1*-H2*: -- dB", max_lines=1
        )

        self.resonance_display = ElidingLabel(self._baseline_status_text(), max_lines=2)
        self.resonance_display.setToolTip(self.resonance_display.text())
        self.resonance_meter = RelativeMeter(
            max_range=self.settings["resonance_range"],
            left_label="Darker",
            right_label="Brighter",
            left_color="#4cc9f0",
            right_color="#ff9f1c",
        )
        self.weight_display = ElidingLabel(self._weight_status_text(), max_lines=1)
        self.weight_display.setToolTip(self.weight_display.text())
        self.weight_meter = RelativeMeter(
            max_range=self.settings["weight_range"],
            left_label="Lighter",
            right_label="Heavier",
            left_color="#a78bfa",
            right_color="#ef476f",
        )
        self.breathiness_meter = BreathinessMeter()
        self.melody_display = ElidingLabel("Melody: -- st", max_lines=1)
        self.melody_display.setToolTip(self.melody_display.text())
        self.melody_meter = LinearMeter(
            max_value=self.settings["melody_max"],
            left_label="Monotone",
            right_label="Expressive",
            fill_color="#f72585",
        )
        self._apply_meter_targets()

        # Recordings tab widgets
        self.recordings_list = QListWidget()
        self.recordings_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.rec_search_edit = QLineEdit()
        self.rec_search_edit.setPlaceholderText("Search notes, filename, or tags...")
        self.rec_fav_filter_checkbox = QCheckBox("Favorites")
        self.rec_source_filter_combo = QComboBox()
        self.rec_source_filter_combo.addItem("All Sources", "all")
        self.rec_source_filter_combo.addItem("My Recordings", "my")
        self.rec_source_filter_combo.addItem("References", "references")
        self.rec_date_filter_combo = QComboBox()
        self.rec_date_filter_combo.addItem("All time", "all")
        self.rec_date_filter_combo.addItem("Today", "today")
        self.rec_date_filter_combo.addItem("Last 7 days", "7d")
        self.rec_date_filter_combo.addItem("Last 30 days", "30d")
        self.rec_tag_chips_widget = QWidget()
        self.rec_tag_chips_layout = QHBoxLayout(self.rec_tag_chips_widget)
        self.rec_tag_chips_layout.setContentsMargins(0, 0, 0, 0)
        self.rec_tag_chips_layout.setSpacing(4)

        self.rec_figure = Figure(figsize=(8, 2.2))
        self.rec_figure.set_facecolor(
            self._diagram_background_rgba("background")
        )
        self.rec_ax = self.rec_figure.add_subplot(111)
        self.rec_ax.set_facecolor(self._diagram_background_rgba("surface"))
        self.rec_canvas = FigureCanvas(self.rec_figure)
        _configure_transparent_canvas(self.rec_canvas)
        self.rec_canvas.setMinimumHeight(190)
        self.rec_details_label = QLabel("Select a recording to view detailed statistics.")
        self.rec_details_label.setWordWrap(True)
        self.rec_play_button = QPushButton("Play Selected")
        self.rec_stop_button = QPushButton("Stop")
        self.rec_stop_button.setToolTip("Stop any active audio playback or pitch pipe (Esc)")
        self.rec_stop_button.setEnabled(False)
        self.rec_speed_button = QPushButton("1.0×")
        self.rec_speed_button.setCheckable(True)
        self.rec_speed_button.setToolTip("Toggle playback speed between 1.0× and 0.75×")
        self.rec_loop_checkbox = QCheckBox("Loop Region")
        self.rec_loop_checkbox.setToolTip("Loop playback across the selected A↔B time span")
        self.rec_clear_region_button = QPushButton("Clear Region")
        self.rec_clear_region_button.setEnabled(False)
        self.rec_playback_pos_label = QLabel("0.00s / 0.00s")
        self.rec_delete_button = QPushButton("Delete Selected")
        self.rec_refresh_button = QPushButton("Refresh")
        self.rec_status_label = QLabel("Speech clips (up to 10s, silence removed)")
        self.favorite_checkbox = QCheckBox("Favorite")
        self.favorite_checkbox.setToolTip("Toggle favorite status on selected recording (F)")
        self.favorite_checkbox.setEnabled(False)
        self.exclude_trends_checkbox = QCheckBox(
            "Reference / voice-goal clip (exclude from Progress && Trends)"
        )
        self.exclude_trends_checkbox.setEnabled(False)
        self.preset_tag_checkboxes = {}
        for tag_name in PRESET_TAGS:
            cb = QCheckBox(tag_name)
            cb.setEnabled(False)
            self.preset_tag_checkboxes[tag_name] = cb
        self.clip_tags_edit = QLineEdit()
        self.clip_tags_edit.setPlaceholderText("Tags (comma-separated)")
        self.clip_tags_edit.setEnabled(False)
        self.clip_tags_apply_button = QPushButton("Save Tags")
        self.clip_tags_apply_button.setEnabled(False)
        self.derive_profile_button = QPushButton("Create Target Profile from Clip…")
        self.derive_profile_button.setEnabled(False)
        self.notes_edit = QPlainTextEdit()
        self.notes_edit.setPlaceholderText("Notes for this clip")
        self.notes_edit.setMaximumHeight(80)
        self.notes_edit.setEnabled(False)
        self.save_notes_button = QPushButton("Save Notes")
        self.save_notes_button.setEnabled(False)
        self.export_csv_button = QPushButton("Export CSV")
        self.export_csv_button.setEnabled(False)
        self.export_json_button = QPushButton("Export JSON")
        self.export_json_button.setEnabled(False)
        self.import_audio_button = QPushButton("Import Audio…")
        self.trim_clip_button = QPushButton("Trim Clip…")
        self.trim_clip_button.setEnabled(False)
        self.batch_reanalyze_button = QPushButton("Batch Re-analyze")
        self.batch_reanalyze_button.setEnabled(False)
        self.batch_export_csv_button = QPushButton("Export Summary CSV")
        self.batch_export_csv_button.setEnabled(False)
        self.library_progress_bar = QProgressBar()
        self.library_progress_bar.setVisible(False)
        self.library_cancel_button = QPushButton("Cancel")
        self.library_cancel_button.setVisible(False)
        self.ab_set_a_button = QPushButton("Set A")
        self.ab_set_b_button = QPushButton("Set B")
        self.ab_compare_button = QPushButton("Play A/B")
        self.ab_status_label = QLabel("A: —  |  B: —")

        self.drills_tab_widget = DrillsTabWidget(
            get_settings=lambda: self.settings,
            get_baselines=lambda: self.baselines,
            get_active_profile=self._active_target_profile,
        )

        self.trends_figure = Figure(figsize=(8, 7))
        self.trends_canvas = FigureCanvas(self.trends_figure)
        _configure_transparent_canvas(self.trends_canvas)
        self.calendar_figure = Figure(figsize=(10, 1.8))
        self.calendar_axis = self.calendar_figure.add_subplot(111)
        self.calendar_canvas = FigureCanvas(self.calendar_figure)
        _configure_transparent_canvas(self.calendar_canvas)

        self._practice_splitter_initialized = False
        self.init_ui()
        self.create_connections()
        self._apply_meter_theme()
        self.refresh_recordings_list()
        self._init_menu_bar()
        self._apply_window_geometry(apply_state=False)
        self._apply_practice_splitter_sizes()
        app = QApplication.instance()
        self._shortcut_filter = MainWindowShortcutFilter(self)
        if app is not None:
            app.installEventFilter(self._shortcut_filter)
        self._ui_ready = True

    def _apply_theme(self):
        appearance_presets = normalize_appearance_presets(
            self.settings.get("appearance_presets", [])
        )
        self.settings["appearance_presets"] = appearance_presets
        mode = self.settings.get("theme_mode", "Dark")
        if mode == "Light":
            mode = "White"
            self.settings["theme_mode"] = mode
        saved_preset = find_appearance_preset(appearance_presets, mode)
        if mode == "Custom":
            colors = {}
            invalid_colors = []
            for name, setting_key in (
                ("background", "custom_theme_background"),
                ("surface", "custom_theme_surface"),
                ("text", "custom_theme_text"),
                ("accent", "custom_theme_accent"),
            ):
                color = QColor(str(self.settings.get(setting_key, "")))
                if not color.isValid():
                    invalid_colors.append(setting_key)
                    color = QColor(THEME_PRESETS["Dark"][name])
                    self.settings[setting_key] = color.name()
                colors[name] = color.name()
            if invalid_colors:
                QMessageBox.warning(
                    self,
                    "Invalid Theme Color",
                    "Some custom theme colors were invalid and have been reset: "
                    + ", ".join(invalid_colors),
                )
        elif saved_preset is not None:
            colors = {
                name: saved_preset[name]
                for name in ("background", "surface", "text", "accent")
            }
        else:
            if mode not in THEME_PRESETS:
                QMessageBox.warning(
                    self,
                    "Invalid Theme",
                    f"Unknown theme '{mode}'. Dark mode will be used.",
                )
                mode = "Dark"
                self.settings["theme_mode"] = mode
            colors = dict(THEME_PRESETS[mode])

        surface = QColor(colors["surface"])
        if surface.lightness() > 127:
            border = surface.darker(125).name()
            hover = surface.darker(108).name()
        else:
            border = surface.lighter(145).name()
            hover = surface.lighter(115).name()

        colors["border"] = border
        colors["hover"] = hover
        self.theme_colors = colors
        text = colors["text"]

        contrast_mode = str(self.settings.get("font_contrast_mode", "default"))
        if contrast_mode == "white_on_black":
            outline_enabled = True
            outline_fill = "#ffffff"
            outline_stroke = "#000000"
        elif contrast_mode == "black_on_white":
            outline_enabled = True
            outline_fill = "#000000"
            outline_stroke = "#ffffff"
        else:
            outline_enabled = False
            outline_fill = text
            outline_stroke = None

        font_family = str(self.settings.get("font_family") or "").strip()
        try:
            font_size = int(round(float(self.settings.get("font_size", 10))))
        except (TypeError, ValueError):
            font_size = 10
        font_size = max(8, min(20, font_size))
        font_bold = bool(self.settings.get("font_bold", False))

        system_font = QFontDatabase.systemFont(QFontDatabase.GeneralFont)
        effective_family = (
            font_family.replace('"', "") if font_family else system_font.family()
        )
        font_rules = [
            f"color: {text};",
            f"font-size: {font_size}pt;",
            f'font-family: "{effective_family}";',
        ]
        if font_family:
            mpl.rcParams["font.sans-serif"] = [effective_family, "DejaVu Sans"]
        else:
            mpl.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        if font_bold:
            font_rules.append("font-weight: bold;")
        mpl.rcParams["font.size"] = max(7, min(14, font_size - 1))
        mpl.rcParams["font.weight"] = "bold" if font_bold else "normal"

        # Keep labels transparent (no rectangular box); add tiny padding in outline mode
        # so the bold 2px outline around edge glyphs never clips.
        label_padding_rule = "QLabel { padding: 1px 3px; }" if outline_enabled else ""
        backdrop_text_rule = (
            "#practiceBottomBackdrop QLabel, #practiceBottomBackdrop QCheckBox { color: #f0f4f8; }"
            if (not outline_enabled and QColor(text).lightness() < 160)
            else ""
        )

        stylesheet = f"""
        QWidget {{ {' '.join(font_rules)} }}
        {label_padding_rule}
        #practiceBottomBackdrop {{ background-color: rgba(18, 20, 30, 0.85); border-radius: 6px; }}
        {backdrop_text_rule}
        QDialog {{ background-color: {colors['background']}; }}
        QFrame#pitchPipePopup {{ background-color: {colors['background']}; border: 1px solid {border}; border-radius: 6px; }}
        QGroupBox {{ background: transparent; border: 1px solid {border}; border-radius: 6px; margin-top: 8px; padding-top: 8px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 10px; color: {text}; padding: 0 4px; }}
        QPushButton, QToolButton {{ background-color: {colors['surface']}; color: {text}; border: 1px solid {border}; border-radius: 4px; padding: 6px 10px; }}
        QPushButton:hover, QToolButton:hover {{ background-color: {hover}; }}
        QPushButton:disabled {{ color: {border}; background-color: {colors['surface']}; }}
        QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit, QListWidget {{
            background-color: {colors['surface']}; color: {text}; border: 1px solid {border}; border-radius: 3px; padding: 4px;
            selection-background-color: {colors['accent']};
        }}
        QComboBox QAbstractItemView {{ background-color: {colors['surface']}; color: {text}; selection-background-color: {colors['accent']}; }}
        QProgressBar {{ background-color: {colors['surface']}; color: {text}; border: 1px solid {border}; border-radius: 3px; }}
        QProgressBar::chunk {{ background-color: {colors['accent']}; border-radius: 2px; }}
        QTabWidget::pane {{ border: 1px solid {border}; }}
        QTabBar::tab {{ background: {colors['surface']}; color: {text}; border: 1px solid {border}; padding: 7px 12px; }}
        QTabBar::tab:selected {{ background: {hover}; border-bottom-color: {colors['accent']}; }}
        QSlider::groove:horizontal {{ height: 5px; background: {border}; }}
        QSlider::handle:horizontal {{ width: 14px; margin: -5px 0; border-radius: 7px; background: {colors['accent']}; }}
        QCheckBox {{ spacing: 6px; }}
        QToolTip {{ background-color: {colors['surface']}; color: {text}; border: 1px solid {border}; }}
        QMenuBar {{ background-color: {colors['surface']}; color: {text}; border-bottom: 1px solid {border}; }}
        QMenuBar::item:selected {{ background-color: {hover}; }}
        QMenu {{ background-color: {colors['surface']}; color: {text}; border: 1px solid {border}; }}
        QMenu::item:selected {{ background-color: {colors['accent']}; }}
        QSplitter::handle {{ background-color: {border}; width: 5px; height: 5px; }}
        QSplitter::handle:hover {{ background-color: {colors['accent']}; }}
        QScrollArea {{ background: transparent; border: none; }}
        """
        application = QApplication.instance()
        if application is not None:
            style, _ = install_outlined_text_support(application)
            if style is not None:
                style.configure(outline_enabled, outline_fill, outline_stroke)
            app_font = QFont(effective_family, font_size)
            app_font.setPointSize(font_size)
            app_font.setBold(font_bold)
            application.setFont(app_font)
            application.setStyleSheet(stylesheet)
            for top_widget in application.topLevelWidgets():
                top_widget.update()
        if hasattr(self, "brightness_warning_label"):
            warn_color = "#b45309" if QColor(colors["background"]).lightness() > 127 else "#ff9f1c"
            if outline_enabled:
                self.brightness_warning_label.setStyleSheet("font-size: 11px;")
            else:
                self.brightness_warning_label.setStyleSheet(f"color: {warn_color}; font-size: 11px;")
        if hasattr(self, "resonance_display"):
            self._update_live_practice_row_heights()
        if hasattr(self, "resonance_meter"):
            self._apply_meter_theme()
        if hasattr(self, "background_pixmap"):
            self._update_background_palette()

    def _get_text_outline_spec(self):
        contrast_mode = str(self.settings.get("font_contrast_mode", "default"))
        if contrast_mode == "white_on_black":
            return True, "#ffffff", "#000000"
        if contrast_mode == "black_on_white":
            return True, "#000000", "#ffffff"
        return False, self.theme_colors["text"], None

    def _apply_matplotlib_text_style(self, axis):
        outline_enabled, fill_hex, outline_hex = self._get_text_outline_spec()
        effects = (
            [patheffects.withStroke(linewidth=2.6, foreground=outline_hex)]
            if outline_enabled and outline_hex is not None
            else []
        )
        axis.tick_params(
            axis="both",
            color=self.theme_colors["text"],
            labelcolor=fill_hex,
        )
        for text_artist in (axis.title, axis.xaxis.label, axis.yaxis.label):
            text_artist.set_color(fill_hex)
            text_artist.set_path_effects(effects)
        for tick in list(axis.xaxis.majorTicks) + list(axis.yaxis.majorTicks):
            for label in (tick.label1, tick.label2):
                label.set_color(fill_hex)
                label.set_path_effects(effects)
        for label in list(axis.get_xticklabels()) + list(axis.get_yticklabels()):
            label.set_color(fill_hex)
            label.set_path_effects(effects)
        for text_obj in axis.texts:
            text_obj.set_color(fill_hex)
            text_obj.set_path_effects(effects)
        legend = axis.get_legend()
        if legend is not None:
            for txt in legend.get_texts():
                txt.set_color(fill_hex)
                txt.set_path_effects(effects)
            if legend.get_title() is not None:
                legend.get_title().set_color(fill_hex)
                legend.get_title().set_path_effects(effects)

    def _normalize_diagram_opacity(self):
        try:
            opacity = int(
                self.settings.get(
                    "diagram_background_opacity",
                    DEFAULT_SETTINGS["diagram_background_opacity"],
                )
            )
        except (TypeError, ValueError):
            QMessageBox.warning(
                self,
                "Invalid Diagram Opacity",
                "Diagram opacity must be a number from 0 to 100. The default will be used.",
            )
            opacity = DEFAULT_SETTINGS["diagram_background_opacity"]
        self.settings["diagram_background_opacity"] = int(
            np.clip(opacity, 0, 100)
        )
        self.diagram_background_alpha = (
            self.settings["diagram_background_opacity"] / 100.0
        )

    def _diagram_background_rgba(self, color_name):
        color = QColor(self.theme_colors[color_name])
        return (
            color.redF(),
            color.greenF(),
            color.blueF(),
            self.diagram_background_alpha,
        )

    def _apply_meter_theme(self):
        colors = self.theme_colors
        explicit_enabled, fill_hex, outline_hex = self._get_text_outline_spec()
        has_wallpaper = bool(
            hasattr(self, "background_pixmap") and not self.background_pixmap.isNull()
        )
        if explicit_enabled:
            meter_outline = outline_hex
            crisp_meter = False
            bottom_outline = outline_hex
            bold_bottom = True
        else:
            meter_outline = (
                DEFAULT_DARK_OUTLINE if QColor(fill_hex).lightness() >= 128 else None
            )
            crisp_meter = True
            bottom_outline = DEFAULT_DARK_OUTLINE
            bold_bottom = False

        for meter in (
            self.resonance_meter,
            self.weight_meter,
            self.melody_meter,
            self.input_level_meter,
        ):
            meter.set_theme(
                colors["surface"],
                fill_hex,
                colors["accent"],
                text_outline_color=meter_outline,
                crisp_outline=crisp_meter,
            )
        if hasattr(self, "breathiness_meter"):
            self.breathiness_meter.set_theme(
                text_outline_color=bottom_outline,
                bold_outline=bold_bottom,
            )
        for lbl in getattr(self, "_bottom_outlined_labels", ()):
            lbl.set_text_outline(bottom_outline, bold=bold_bottom)
        self.vowel_space_plot.set_theme(
            colors["surface"],
            fill_hex,
            colors["accent"],
            self.diagram_background_alpha,
            text_outline_color=outline_hex,
            font_family=str(self.settings.get("font_family") or "").strip(),
            font_size=int(round(float(self.settings.get("font_size", 10)))),
            font_bold=bool(self.settings.get("font_bold", False)),
            has_wallpaper=has_wallpaper,
        )
        if hasattr(self, "drills_tab_widget"):
            self.drills_tab_widget.set_theme(
                colors["surface"],
                fill_hex,
                colors["accent"],
                opacity=self.diagram_background_alpha,
                text_outline_color=outline_hex,
            )

    def _apply_background_image(self):
        image_path = self.settings.get("background_image_path", "")
        if image_path:
            pixmap = QPixmap(image_path)
            if pixmap.isNull():
                QMessageBox.warning(
                    self,
                    "Background Image",
                    f"Could not load the selected background image:\n{image_path}",
                )
                self.settings["background_image_path"] = ""
                self.background_pixmap = QPixmap()
            else:
                self.background_pixmap = pixmap
        else:
            self.background_pixmap = QPixmap()
        self._update_background_palette()
        if getattr(self, "_ui_ready", False):
            self._apply_meter_theme()
            self._rebuild_plots()

    def _update_background_palette(self):
        bg_key = (
            self.width(),
            self.height(),
            self.background_pixmap.cacheKey() if not self.background_pixmap.isNull() else 0,
            self.theme_colors.get("background"),
        )
        if bg_key == getattr(self, "_cached_bg_key", None):
            return
        self._cached_bg_key = bg_key
        palette = self.palette()
        if self.background_pixmap.isNull():
            self._cached_bg_pixmap = QPixmap()
            background = QBrush(QColor(self.theme_colors["background"]))
        else:
            scaled = self.background_pixmap.scaled(
                self.size(), Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation
            )
            x_offset = max(0, (scaled.width() - self.width()) // 2)
            y_offset = max(0, (scaled.height() - self.height()) // 2)
            cropped = scaled.copy(
                x_offset, y_offset, self.width(), self.height()
            )
            self._cached_bg_pixmap = cropped
            background = QBrush(cropped)
        palette.setBrush(QPalette.Window, background)
        self.setPalette(palette)

    def _apply_meter_targets(self):
        show_t = self.settings["show_target_zones"]
        profile = self._active_target_profile()
        self.resonance_meter.set_target_zone(
            self.settings["target_res_min"], self.settings["target_res_max"],
            visible=show_t and profile.get("resonance") is not None,
        )
        self.weight_meter.set_target_zone(
            self.settings["target_weight_min"],
            self.settings["target_weight_max"],
            visible=show_t and profile.get("weight") is not None,
        )
        self.melody_meter.set_target_zone(
            self.settings["target_melody_min"],
            self.settings["target_melody_max"],
            visible=show_t,
        )

    def _resize_history_deque(self, dq, target_len):
        old = list(dq)
        if len(old) < target_len:
            padded = [np.nan] * (target_len - len(old)) + old
        else:
            padded = old[-target_len:]
        return deque(padded, maxlen=target_len)

    def _apply_history_settings(self):
        self.display_seconds = int(self.settings["display_seconds"])
        self.display_samples = self.sample_rate * self.display_seconds
        self.max_samples = self.sample_rate * max(self.save_seconds, self.display_seconds)

        self.pitch_points = max(
            2, int(round(self.display_seconds * 1000 / self.update_interval_ms))
        )
        self.pitch_times = np.linspace(0, self.display_seconds, self.pitch_points)
        self.pitch_history = self._resize_history_deque(self.pitch_history, self.pitch_points)
        self.f1_history = self._resize_history_deque(self.f1_history, self.pitch_points)
        self.f2_history = self._resize_history_deque(self.f2_history, self.pitch_points)
        self.f3_history = self._resize_history_deque(self.f3_history, self.pitch_points)
        self.brightness_raw_hz_history = self._resize_history_deque(
            self.brightness_raw_hz_history, self.pitch_points
        )
        self.brightness_smooth_hz_history = self._resize_history_deque(
            self.brightness_smooth_hz_history, self.pitch_points
        )
        self.brightness_raw_pct_history = self._resize_history_deque(
            self.brightness_raw_pct_history, self.pitch_points
        )
        self.brightness_smooth_pct_history = self._resize_history_deque(
            self.brightness_smooth_pct_history, self.pitch_points
        )
        b_valid_old = list(self.brightness_valid_history)
        if len(b_valid_old) < self.pitch_points:
            b_valid_old = [None] * (self.pitch_points - len(b_valid_old)) + b_valid_old
        else:
            b_valid_old = b_valid_old[-self.pitch_points:]
        self.brightness_valid_history = deque(b_valid_old, maxlen=self.pitch_points)

        trail_points = max(
            1, int(round(float(self.settings["trail_seconds"]) * 1000 / self.update_interval_ms))
        )
        self.scatter_history = deque(self.scatter_history, maxlen=trail_points)
        if hasattr(self, "spec_ring_buffer"):
            self.spec_ring_buffer.reconfigure(
                sample_rate=self.sample_rate,
                display_seconds=self.display_seconds,
                n_fft=self.spec_n_fft,
                hop_length=self.hop_length,
                max_freq=self.max_freq,
            )
            self.max_freq_bin = self.spec_ring_buffer.n_freq_bins

    def _load_settings(self):
        settings = dict(DEFAULT_SETTINGS)
        self._saved_ref_mode_explicit = False
        if os.path.exists(self.settings_path):
            try:
                with open(self.settings_path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                if not isinstance(saved, dict):
                    raise ValueError("Settings file must contain a JSON object.")
                self._saved_ref_mode_explicit = "brightness_ref_mode" in saved
                settings.update(saved)
            except (OSError, ValueError, TypeError) as exc:
                print(f"Settings could not be loaded; defaults are in use: {exc}")
        settings["appearance_presets"] = normalize_appearance_presets(
            settings.get("appearance_presets", [])
        )
        return settings

    def _save_settings(self):
        atomic_write_json(self.settings_path, self.settings)

    def _active_target_profile(self):
        active_name = self.settings.get("active_target_profile")
        for profile in self.settings.get("target_profiles", []):
            if profile.get("name") == active_name:
                return profile
        return {}

    def _apply_target_profile_values(self, profile_name):
        profiles = self.settings.get("target_profiles", [])
        profile = next(
            (item for item in profiles if item.get("name") == profile_name), None
        )
        if profile is None:
            return
        self.settings["active_target_profile"] = profile_name
        for profile_key, setting_prefix in (
            ("pitch", "target_pitch"),
            ("resonance", "target_res"),
            ("weight", "target_weight"),
        ):
            bounds = profile.get(profile_key)
            if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                self.settings[setting_prefix + "_min"] = bounds[0]
                self.settings[setting_prefix + "_max"] = bounds[1]

    def _sync_active_profile_from_settings(self):
        profile_name = self.settings.get("active_target_profile")
        for profile in self.settings.get("target_profiles", []):
            if profile.get("name") != profile_name:
                continue
            for key, lower, upper in (
                ("pitch", "target_pitch_min", "target_pitch_max"),
                ("resonance", "target_res_min", "target_res_max"),
                ("weight", "target_weight_min", "target_weight_max"),
            ):
                if profile.get(key) is not None:
                    profile[key] = [
                        float(self.settings[lower]), float(self.settings[upper])
                    ]
            self.settings["target_profiles"] = [
                validate_target_profile(item)
                for item in self.settings["target_profiles"]
            ]
            return

    def open_target_profiles(self):
        dialog = TargetProfilesDialog(
            self.settings.get("target_profiles", []),
            self.settings.get("active_target_profile", "Default"),
            self.settings,
            self,
        )
        accepted = dialog.exec_() == QDialog.Accepted
        self.settings["target_profiles_dialog_width"] = dialog.width()
        self.settings["target_profiles_dialog_height"] = dialog.height()
        if not accepted:
            self._save_settings()
            return
        self.settings["target_profiles"] = dialog.get_profiles()
        self._apply_target_profile_values(dialog.get_active_name())
        self._save_settings()
        self._refresh_target_profile_controls()
        self._apply_meter_targets()
        self._rebuild_plots()
        self._update_2d_plot()
        self._plot_selected_formant_analysis()
        self.refresh_repeatability()

    def _refresh_target_profile_controls(self):
        profiles = self.settings.get("target_profiles", [])
        for combo_name in ("active_profile_combo", "toolbar_target_profile_combo"):
            combo = getattr(self, combo_name, None)
            if combo is None:
                continue
            combo.blockSignals(True)
            combo.clear()
            combo.addItems([profile["name"] for profile in profiles])
            combo.setCurrentText(self.settings.get("active_target_profile", "Default"))
            combo.blockSignals(False)
        active = self._active_target_profile()
        summary = []
        for key, label in (
            ("pitch", "Pitch"), ("resonance", "Resonance"),
            ("weight", "Weight proxy"), ("hnr", "HNR"), ("cpp", "CPP"),
            ("consistency", "Consistency"), ("target_percentage", "Time in target"),
        ):
            bounds = active.get(key)
            if bounds:
                summary.append(f"{label}: {bounds[0]:g}–{bounds[1]:g}")
            else:
                summary.append(f"{label}: unset")
        if hasattr(self, "target_profile_summary"):
            self.target_profile_summary.setText("  |  ".join(summary))

    def _on_active_target_profile_changed(self, profile_name):
        if not profile_name:
            return
        self._apply_target_profile_values(profile_name)
        if hasattr(self, "toolbar_target_profile_combo"):
            self.toolbar_target_profile_combo.blockSignals(True)
            self.toolbar_target_profile_combo.setCurrentText(profile_name)
            self.toolbar_target_profile_combo.blockSignals(False)
        if self.settings.get("pitch_pipe_hz") is None and hasattr(self, "pitch_pipe_popup"):
            self._sync_pitch_pipe_to_target_midpoint(save=False)
        self._save_settings()
        if hasattr(self, "resonance_meter"):
            self._apply_meter_targets()
            self._rebuild_plots()
            self._update_2d_plot()
        if hasattr(self, "drills_tab_widget"):
            self.drills_tab_widget.sync_settings(self.settings)
        self.refresh_repeatability()

    def _update_advanced_tab_visibility(self):
        if not hasattr(self, "tabs") or not hasattr(self, "advanced_tab_widget"):
            return
        index = self.tabs.indexOf(self.advanced_tab_widget)
        if self.settings.get("show_advanced_analysis", True) and index < 0:
            idx = self.tabs.addTab(self.advanced_tab_widget, "Advanced Analysis")
            self.tabs.setTabToolTip(idx, "Advanced Analysis (Ctrl+5)")
        elif not self.settings.get("show_advanced_analysis", True) and index >= 0:
            self.tabs.removeTab(index)

    def _load_baselines(self):
        """Load the selected named profile, migrating legacy baseline.json once."""
        store_path = getattr(self, "baselines_path", None)
        if not store_path:
            path = getattr(self, "baseline_path", None)
            if not path or not os.path.exists(path):
                return {}
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    data = json.load(handle)
                if not isinstance(data, dict):
                    raise ValueError("Calibration file must contain a JSON object.")
                if "baseline_resonance" in data and "vowel_a" not in data:
                    return {"vowel_a": {
                        "pitch": data.get("baseline_pitch"),
                        "centroid": data.get("baseline_resonance"),
                        "weight": data.get("baseline_weight"),
                        "f1": None, "f2": None,
                    }}
                return {
                    key: value for key, value in data.items()
                    if key in ("vowel_a", "vowel_i", "vowel_u", "speaking")
                    and isinstance(value, dict)
                }
            except (OSError, ValueError, TypeError) as exc:
                print(f"Calibration could not be loaded: {exc}")
                return {}

        self.baseline_store = load_profile_store(
            store_path, getattr(self, "baseline_path", None)
        )
        preferred_id = self.settings.get("active_baseline_profile_id")
        active = get_profile(self.baseline_store, preferred_id)
        if active is None:
            active = get_profile(self.baseline_store)
        signature = getattr(self, "input_device_signature", None)
        matched = select_matching_profile(self.baseline_store, signature)
        if self.settings.get("auto_switch_calibration_profile", True) and matched:
            active = matched
        self.baseline_store = set_active_profile(
            self.baseline_store, active["id"]
        )
        active = get_profile(self.baseline_store)
        self.active_baseline_profile_id = active["id"]
        self._set_baseline_profile_status(active, signature)
        save_profile_store(store_path, self.baseline_store)
        return dict(active["baselines"])

    def _set_baseline_profile_status(self, profile, signature=None):
        signature = signature if signature is not None else getattr(
            self, "input_device_signature", None
        )
        if not signature or not signature.get("device_name"):
            status = "device identity unavailable"
        elif not profile.get("device_signature"):
            status = "not assigned to current microphone"
        elif profile.get("device_signature") == signature:
            status = "matched"
        else:
            status = "microphone mismatch"
        self.settings["active_baseline_profile_id"] = profile.get("id")
        self.settings["active_baseline_profile_name"] = profile.get("name")
        self.settings["baseline_profile_match_status"] = status
        self._refresh_baseline_profile_controls()

    def _save_baselines(self):
        profile = get_profile(
            self.baseline_store, getattr(self, "active_baseline_profile_id", None)
        )
        if profile is None:
            raise ValueError("No active calibration profile is available to save.")
        profile["baselines"] = dict(self.baselines)
        profile["updated_utc"] = datetime.now(timezone.utc).isoformat()
        self.baseline_store = save_profile_store(
            self.baselines_path, self.baseline_store
        )
        self._set_baseline_profile_status(
            get_profile(self.baseline_store, profile["id"])
        )

    def _refresh_baseline_profile_controls(self):
        if not hasattr(self, "baseline_profile_combo"):
            return
        profiles = getattr(self, "baseline_store", {}).get("profiles", [])
        self.baseline_profile_combo.blockSignals(True)
        self.baseline_profile_combo.clear()
        for profile in profiles:
            self.baseline_profile_combo.addItem(profile["name"], profile["id"])
        index = self.baseline_profile_combo.findData(
            getattr(self, "active_baseline_profile_id", None)
        )
        if index >= 0:
            self.baseline_profile_combo.setCurrentIndex(index)
        self.baseline_profile_combo.blockSignals(False)
        status = self.settings.get("baseline_profile_match_status", "unknown")
        show_warning = status not in ("matched",)
        if hasattr(self, "baseline_profile_mismatch_label"):
            message = (
                "Calibration profile matches the selected microphone."
                if status == "matched" else
                f"Microphone calibration status: {status}. Measurements may not be comparable."
            )
            self.baseline_profile_mismatch_label.setText(message)
            self.baseline_profile_mismatch_label.setToolTip(message)
            self.baseline_profile_mismatch_label.setVisible(show_warning)
            self.calibrate_new_mic_profile_button.setVisible(show_warning)
            if hasattr(self, "mic_profile_status_row_widget"):
                self.mic_profile_status_row_widget.setVisible(show_warning)

    def _activate_baseline_profile(self, profile_id):
        if not profile_id or not hasattr(self, "baseline_store"):
            return
        self.baseline_store = set_active_profile(self.baseline_store, profile_id)
        self.active_baseline_profile_id = profile_id
        profile = get_profile(self.baseline_store, profile_id)
        self.baselines = dict(profile["baselines"])
        if (
            hasattr(self, "ref_mode_combo")
            and self._has_multi_vowel_calibration(self.baselines)
            and self.ref_mode_combo.currentText() == "Ref: Speaking"
        ):
            self.ref_mode_combo.blockSignals(True)
            self.ref_mode_combo.setCurrentText("Ref: Auto (Vowel-Aware)")
            self.ref_mode_combo.blockSignals(False)
            self.settings["brightness_ref_mode"] = "Ref: Auto (Vowel-Aware)"
        self._set_baseline_profile_status(profile)
        self.baseline_store = save_profile_store(
            self.baselines_path, self.baseline_store
        )
        self._save_settings()
        self.vowel_space_plot.set_baselines(self.baselines)
        self._refresh_baseline_marker()
        self._update_2d_plot()
        self._set_brightness_readout(self._baseline_status_text())
        self._set_weight_readout(self._weight_status_text())
        self._refresh_brightness_compatibility_warning()
        if hasattr(self, "drills_tab_widget"):
            self.drills_tab_widget.sync_baselines(self.baselines)

    def _on_baseline_profile_changed(self, index):
        profile_id = self.baseline_profile_combo.itemData(index)
        if profile_id:
            self._activate_baseline_profile(profile_id)

    def _create_baseline_profile(self, checked=False, name=None):
        if name is None:
            name, accepted = QInputDialog.getText(
                self, "Create Calibration Profile", "Profile name:"
            )
            if not accepted:
                return
        clean_name = str(name).strip()
        if not clean_name:
            return
        if any(
            item["name"].casefold() == clean_name.casefold()
            for item in self.baseline_store["profiles"]
        ):
            QMessageBox.warning(
                self, "Duplicate Name", "Calibration profile names must be unique."
            )
            return
        profile = make_profile(
            clean_name, {}, getattr(self, "input_device_signature", None)
        )
        self.baseline_store["profiles"].append(profile)
        self.baseline_store = set_active_profile(
            self.baseline_store, profile["id"]
        )
        self.active_baseline_profile_id = profile["id"]
        self.baselines = {}
        self._set_baseline_profile_status(profile)
        self._save_baselines()
        self.open_calibration_wizard()

    def _rename_baseline_profile(self, checked=False):
        profile = get_profile(self.baseline_store, self.active_baseline_profile_id)
        if not profile:
            return
        name, accepted = QInputDialog.getText(
            self, "Rename Calibration Profile", "Profile name:",
            text=profile["name"],
        )
        if not accepted:
            return
        try:
            self.baseline_store = rename_baseline_profile(
                self.baseline_store, profile["id"], name
            )
            self.baseline_store = save_profile_store(
                self.baselines_path, self.baseline_store
            )
            self._set_baseline_profile_status(
                get_profile(self.baseline_store, profile["id"])
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Rename Profile", str(exc))

    def _duplicate_baseline_profile(self, checked=False):
        profile = get_profile(self.baseline_store, self.active_baseline_profile_id)
        if not profile:
            return
        name, accepted = QInputDialog.getText(
            self, "Duplicate Calibration Profile", "New profile name:",
            text=f"{profile['name']} Copy",
        )
        if not accepted:
            return
        try:
            self.baseline_store, profile_id = duplicate_baseline_profile(
                self.baseline_store, profile["id"], name
            )
            self.baseline_store = set_active_profile(self.baseline_store, profile_id)
            self.active_baseline_profile_id = profile_id
            self.baselines = dict(get_profile(self.baseline_store, profile_id)["baselines"])
            self._set_baseline_profile_status(get_profile(self.baseline_store, profile_id))
            self.baseline_store = save_profile_store(
                self.baselines_path, self.baseline_store
            )
            self._refresh_baseline_profile_controls()
            self._save_settings()
        except ValueError as exc:
            QMessageBox.warning(self, "Duplicate Profile", str(exc))

    def _delete_baseline_profile(self, checked=False):
        profile = get_profile(self.baseline_store, self.active_baseline_profile_id)
        if not profile:
            return
        answer = QMessageBox.question(
            self, "Delete Calibration Profile",
            f"Delete calibration profile {profile['name']!r}?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        try:
            self.baseline_store = delete_baseline_profile(
                self.baseline_store, profile["id"]
            )
            self.baseline_store = save_profile_store(
                self.baselines_path, self.baseline_store
            )
            self._activate_baseline_profile(self.baseline_store["active_profile_id"])
        except ValueError as exc:
            QMessageBox.warning(self, "Delete Profile", str(exc))

    def _assign_baseline_profile(self, checked=False):
        profile = get_profile(self.baseline_store, self.active_baseline_profile_id)
        if not profile or not self.input_device_signature.get("device_name"):
            QMessageBox.warning(
                self, "Assign Microphone",
                "The current microphone identity is unavailable.",
            )
            return
        self.baseline_store = assign_profile_to_device(
            self.baseline_store, profile["id"], self.input_device_signature
        )
        self.baseline_store = save_profile_store(
            self.baselines_path, self.baseline_store
        )
        self._set_baseline_profile_status(
            get_profile(self.baseline_store, profile["id"])
        )
        self._save_settings()

    def _handle_input_device_profile_change(self):
        signature = self._selected_input_device_signature()
        self.input_device_signature = signature
        active = get_profile(self.baseline_store, self.active_baseline_profile_id)
        matched = select_matching_profile(self.baseline_store, signature)
        if matched and self.settings.get("auto_switch_calibration_profile", True):
            self._activate_baseline_profile(matched["id"])
            return
        if active:
            self._set_baseline_profile_status(active, signature)

    def _calibrate_new_profile_for_current_mic(self, checked=False):
        self._create_baseline_profile(name=None)

    def reload_state_after_restore(self):
        """Reload settings, calibration/target profiles, prompts, log, and UI after backup restore."""
        if getattr(self, "recording", False):
            self.stop_recording()
            self.recording = False
            if hasattr(self, "record_button"):
                self.record_button.setText("Start Recording")
        self.stop_playback()

        self.settings = self._load_settings()
        self.input_device_signature = self._selected_input_device_signature()
        self.baselines = self._load_baselines()
        self.reading_prompts_store = load_reading_prompts(self.reading_prompts_path)
        try:
            self.practice_log = load_practice_log(self.practice_log_path)
        except (OSError, ValueError):
            self.practice_log = {"schema_version": 1, "days": {}}
        self._pending_practice_deltas.clear()
        timer = getattr(getattr(self, "drills_tab_widget", None), "session_timer", None)
        self._last_calendar_voiced_seconds = float(timer.voiced_seconds) if timer is not None else 0.0

        self._normalize_diagram_opacity()
        self._apply_prompt_position()
        self._rebuild_reading_prompt_combo()
        self._apply_theme()
        self._apply_background_image()
        self._apply_meter_theme()
        self._apply_window_geometry(apply_state=True)

        self.vad_rms_threshold = float(
            np.clip(self.settings["noise_gate_threshold"], 0.001, 0.05)
        )
        self.settings["noise_gate_threshold"] = self.vad_rms_threshold
        self.noise_gate_slider.blockSignals(True)
        self.noise_gate_slider.setValue(int(round(self.vad_rms_threshold * 1000)))
        self.noise_gate_slider.blockSignals(False)
        self._update_noise_gate_label(int(round(self.vad_rms_threshold * 1000)))
        self.input_level_meter.set_gate_threshold(self.vad_rms_threshold)

        self._refresh_target_profile_controls()
        self._refresh_baseline_profile_controls()
        self._apply_meter_targets()
        self.vowel_space_plot.set_baselines(self.baselines)
        self._refresh_baseline_marker()
        self._set_brightness_readout(self._baseline_status_text())
        self._set_weight_readout(self._weight_status_text())
        self._refresh_brightness_compatibility_warning()
        self._rebuild_plots()
        self._update_2d_plot()
        self._update_advanced_tab_visibility()
        if hasattr(self, "drills_tab_widget"):
            self.drills_tab_widget.sync_settings(self.settings)
            self.drills_tab_widget.sync_baselines(self.baselines)
        self.refresh_recordings_list()

    def _get_display_baseline_pitch(self):
        """Return baseline pitch for the 2D plot crosshair based on active reference mode."""
        mode_map = {
            "Ref: Speaking": "speaking",
            "Ref: /a/ (ah)": "vowel_a",
            "Ref: /i/ (ee)": "vowel_i",
            "Ref: /u/ (oo)": "vowel_u",
        }
        selected_key = mode_map.get(self.ref_mode_combo.currentText()) if hasattr(self, "ref_mode_combo") else None
        order = (
            [selected_key, "speaking", "vowel_a", "vowel_i", "vowel_u"]
            if selected_key
            else ["speaking", "vowel_a", "vowel_i", "vowel_u"]
        )
        for key in order:
            if key and key in self.baselines and self.baselines[key].get("pitch") is not None:
                return float(self.baselines[key]["pitch"])
        return None

    def _match_vowel_baseline(self, f1, f2, baselines=None):
        """Return only an unambiguous calibrated vowel match."""
        baselines = self.baselines if baselines is None else baselines
        if not (np.isfinite(f1) and np.isfinite(f2) and f1 > 0 and f2 > 0):
            return None, None

        classification = classify_vowel_reference(f1, f2, baselines)
        key_by_label = {"/a/": "vowel_a", "/i/": "vowel_i", "/u/": "vowel_u"}
        key = key_by_label.get(classification["label"])
        entry = baselines.get(key) if key else None
        if not isinstance(entry, dict) or not entry.get("centroid"):
            return None, None
        return entry, classification["label"]

    def _resolve_baseline(
        self, f1=np.nan, f2=np.nan, force_auto=False, baselines=None
    ):
        """Return (baseline_dict, short_tag) strictly without comparing unrelated vowels."""
        baselines = self.baselines if baselines is None else baselines
        if not baselines:
            return None, None
        mode = "Ref: Auto (Vowel-Aware)" if force_auto else self.ref_mode_combo.currentText()
        analysis_mode = self.settings.get("brightness_mode", BRIGHTNESS_MODE_VOICED)
        resolved = resolve_brightness_reference(
            mode,
            baselines,
            f1_hz=f1,
            f2_hz=f2,
            formant_valid=bool(np.isfinite(f1) and np.isfinite(f2) and f1 > 0 and f2 > 0),
            analysis_mode=analysis_mode,
        )
        return resolved.get("entry"), resolved.get("tag")

    def _has_multi_vowel_calibration(self, baselines=None):
        baselines = self.baselines if baselines is None else baselines
        if not isinstance(baselines, dict):
            return False
        count = 0
        for key in ("vowel_a", "vowel_i", "vowel_u"):
            entry = baselines.get(key)
            if not isinstance(entry, dict):
                continue
            f1, f2 = entry.get("f1"), entry.get("f2")
            try:
                if f1 is not None and f2 is not None and np.isfinite(float(f1)) and np.isfinite(float(f2)) and float(f1) > 0 and float(f2) > 0:
                    count += 1
            except (TypeError, ValueError):
                continue
        return count >= 2

    def _effective_resonance_metric(self):
        pref = str(self.settings.get("resonance_metric", "delta_f"))
        if pref == "centroid" or not HAS_PARSELMOUTH:
            return "centroid"
        if isinstance(self.baselines, dict) and self.baselines:
            has_df = any(
                entry_delta_f(v) is not None
                for v in self.baselines.values()
                if isinstance(v, dict)
            )
            if not has_df:
                return "centroid"
        return "delta_f"

    def _update_brightness_subtitle(self):
        if not hasattr(self, "brightness_subtitle_label"):
            return
        text = (
            "Formant-spacing resonance (ΔF) relative to your calibrated reference."
            if self._effective_resonance_metric() == "delta_f"
            else "Spectral brightness estimate relative to your calibrated reference."
        )
        self.brightness_subtitle_label.setText(text)
        self.brightness_subtitle_label.setToolTip(text)

    @staticmethod
    def _set_label_if_changed(label, text, tooltip=None):
        if label.text() != text:
            label.setText(text)
        tip = tooltip if tooltip is not None else text
        if label.toolTip() != tip:
            label.setToolTip(tip)

    def _set_brightness_readout(self, text, tooltip=None):
        self._set_label_if_changed(self.resonance_display, text, tooltip)

    def _set_brightness_quality(self, text, tooltip=None):
        self._set_label_if_changed(self.brightness_quality_label, text, tooltip)

    def _set_brightness_diagnostics(self, text, tooltip=None):
        self._set_label_if_changed(self.brightness_diagnostics_label, text, tooltip)

    def _set_weight_readout(self, text, tooltip=None):
        self._set_label_if_changed(self.weight_display, text, tooltip)

    def _set_melody_readout(self, text, tooltip=None):
        self._set_label_if_changed(self.melody_display, text, tooltip)

    def _update_live_practice_row_heights(self):
        if not hasattr(self, "resonance_display"):
            return
        line_h = max(14, self.resonance_display.fontMetrics().lineSpacing())
        single_h = max(20, line_h + 4)
        two_line_h = max(36, 2 * line_h + 4)
        meter_h = max(30, single_h + 4)
        sub_h = max(18, self.brightness_subtitle_label.fontMetrics().lineSpacing() + 2)

        self.resonance_display.setFixedSize(230, two_line_h)
        self.resonance_meter.setFixedHeight(meter_h)
        self.brightness_subtitle_label.setFixedHeight(sub_h)
        self.brightness_quality_label.setFixedHeight(sub_h)
        self.brightness_diagnostics_label.setFixedHeight(single_h)
        self.brightness_warning_label.setFixedHeight(sub_h)

        self.weight_meter.setFixedHeight(meter_h)
        self.weight_display.setFixedSize(230, meter_h)
        self.breathiness_meter.setFixedHeight(meter_h)
        self.melody_meter.setFixedHeight(meter_h)
        self.melody_display.setFixedSize(230, meter_h)

        self.pitch_display.setFixedHeight(single_h)
        self.formant_display.setFixedHeight(single_h)
        self.confidence_display.setFixedHeight(single_h)
        self.baseline_profile_mismatch_label.setFixedHeight(single_h)

        gate_w = max(
            132,
            self.noise_gate_value_label.fontMetrics().horizontalAdvance(
                "0.050 RMS (-60 dBFS)"
            )
            + 10,
        )
        self.noise_gate_value_label.setFixedSize(gate_w, single_h)

    def _apply_practice_splitter_sizes(self):
        if not hasattr(self, "practice_main_splitter") or not hasattr(
            self, "bottom_backdrop_frame"
        ):
            return
        total = self.practice_main_splitter.height()
        if total <= 0:
            total = max(400, self.height() - 110)
        needed_bottom = self.bottom_backdrop_frame.sizeHint().height() + 4
        if total >= 500:
            max_bottom = max(120, total - 260)
        else:
            max_bottom = max(120, int(total * 0.48))
        bottom_h = max(120, min(needed_bottom, max_bottom))
        top_h = max(120, total - bottom_h)
        self.practice_main_splitter.setSizes([top_h, bottom_h])

    def _baseline_status_text(self):
        prefix = "Resonance" if self._effective_resonance_metric() == "delta_f" else "Brightness"
        if not self.baselines:
            return f"{prefix}: --\nRun Calibration Wizard"
        calibrated = [
            tag for key, tag in (
                ("vowel_a", "/a/"), ("vowel_i", "/i/"), ("vowel_u", "/u/"), ("speaking", "spk")
            )
            if key in self.baselines
        ]
        return f"{prefix}: --\nCalibrated: {', '.join(calibrated)}"

    def _weight_status_text(self):
        has_weight = any(
            v.get("weight") is not None or v.get("h1_h2_star") is not None
            for v in self.baselines.values()
        )
        if not has_weight:
            return "Weight Est.: Run Calibration Wizard"
        return "Weight Est.: --"

    def init_ui(self):
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        # --- Tab 1: Live Practice ---
        practice_tab = QWidget()
        self.practice_layout = QVBoxLayout(practice_tab)

        prompt_header = QHBoxLayout()
        prompt_header.addWidget(self.reading_prompt_toggle)
        self.reading_prompt_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.reading_prompt_combo.setMinimumContentsLength(12)
        prompt_header.addWidget(self.reading_prompt_combo, stretch=1)
        self.reading_prompts_widget = QWidget()
        reading_prompts_layout = QVBoxLayout(self.reading_prompts_widget)
        reading_prompts_layout.setContentsMargins(0, 0, 0, 0)
        reading_prompts_layout.addLayout(prompt_header)
        prompt_layout = QVBoxLayout(self.reading_prompt_panel)
        prompt_layout.setContentsMargins(0, 0, 0, 0)
        prompt_actions_row = QHBoxLayout()
        prompt_actions_row.setContentsMargins(0, 0, 0, 0)
        prompt_actions_row.addWidget(self.prompt_add_button)
        prompt_actions_row.addWidget(self.prompt_edit_button)
        prompt_actions_row.addWidget(self.prompt_delete_button)
        prompt_actions_row.addWidget(self.prompt_clear_button)
        prompt_actions_row.addStretch(1)
        prompt_layout.addLayout(prompt_actions_row)
        prompt_layout.addWidget(self.reading_prompt_text)
        reading_prompts_layout.addWidget(self.reading_prompt_panel)
        self.practice_layout.addWidget(self.reading_prompts_widget)
        self.reading_prompt_panel.setVisible(False)

        self.practice_plot_splitter = QSplitter(Qt.Horizontal)
        self.practice_plot_splitter.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding
        )
        self.practice_plot_splitter.setChildrenCollapsible(False)
        self.practice_plot_splitter.addWidget(self.live_plots)
        self.practice_plot_splitter.addWidget(self.vowel_space_plot)
        self.practice_plot_splitter.setStretchFactor(0, 3)
        self.practice_plot_splitter.setStretchFactor(1, 1)

        bottom_panel = QWidget()
        bottom_panel.setObjectName("practiceBottomPanel")
        bottom_panel.setAutoFillBackground(False)
        bottom_panel.setStyleSheet("#practiceBottomPanel { background: transparent; }")
        bottom_outer_layout = QVBoxLayout(bottom_panel)
        bottom_outer_layout.setContentsMargins(0, 0, 0, 0)

        self.bottom_backdrop_frame = QFrame()
        self.bottom_backdrop_frame.setObjectName("practiceBottomBackdrop")
        self.bottom_backdrop_frame.setAttribute(Qt.WA_StyledBackground, True)
        bottom_layout = QVBoxLayout(self.bottom_backdrop_frame)
        bottom_layout.setContentsMargins(8, 6, 8, 6)
        bottom_layout.setSpacing(4)
        bottom_outer_layout.addWidget(self.bottom_backdrop_frame)

        self.noise_gate_widget = QWidget()
        self.noise_gate_widget.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        noise_gate_layout = QHBoxLayout(self.noise_gate_widget)
        noise_gate_layout.setContentsMargins(0, 0, 0, 0)
        lbl_noise_gate = OutlinedLabel("Noise Gate:")
        lbl_noise_gate.setFixedWidth(96)
        lbl_noise_gate.setWordWrap(False)
        lbl_noise_gate.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        noise_gate_layout.addWidget(lbl_noise_gate)
        self.noise_gate_slider.setToolTip(
            "Adjust the RMS level required for a segment to count as speech."
        )
        noise_gate_layout.addWidget(self.noise_gate_slider, stretch=1)
        self.noise_gate_value_label.setWordWrap(False)
        self.noise_gate_value_label.setSizePolicy(
            QSizePolicy.Fixed, QSizePolicy.Fixed
        )
        self.noise_gate_value_label.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        noise_gate_layout.addWidget(self.noise_gate_value_label)
        noise_gate_layout.addWidget(self.input_level_meter, stretch=1)
        bottom_layout.addWidget(self.noise_gate_widget)

        # Brightness meter bar + dedicated controls/diagnostics
        self.meter_widget = QWidget()
        self.meter_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        meter_vbox = QVBoxLayout(self.meter_widget)
        meter_vbox.setContentsMargins(0, 0, 0, 0)
        meter_vbox.setSpacing(2)

        meter_layout = QHBoxLayout()
        meter_layout.setContentsMargins(0, 0, 0, 0)
        lbl_bright = OutlinedLabel("Brightness:")
        lbl_bright.setStyleSheet("font-weight: bold;")
        lbl_bright.setFixedWidth(96)
        lbl_bright.setWordWrap(False)
        lbl_bright.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        self.resonance_display.setWordWrap(False)
        self.resonance_display.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        self.resonance_display.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        meter_layout.addWidget(lbl_bright)
        meter_layout.addWidget(self.resonance_meter, stretch=1)
        meter_layout.addWidget(self.resonance_display)
        meter_vbox.addLayout(meter_layout)

        self.brightness_subtitle_label.setWordWrap(False)
        self.brightness_subtitle_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Fixed
        )
        self.brightness_quality_label.setWordWrap(False)
        self.brightness_quality_label.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
        self.brightness_quality_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Fixed
        )
        self.brightness_diagnostics_label.setWordWrap(False)
        self.brightness_diagnostics_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Fixed
        )
        self.brightness_warning_label.setWordWrap(False)
        self.brightness_warning_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Fixed
        )

        brightness_info_row_1 = QHBoxLayout()
        brightness_info_row_1.setContentsMargins(0, 0, 0, 0)
        brightness_info_row_1.setSpacing(8)
        brightness_info_row_1.addWidget(self.brightness_subtitle_label, stretch=1)
        brightness_info_row_1.addWidget(self.brightness_quality_label, stretch=1)
        meter_vbox.addLayout(brightness_info_row_1)

        self.brightness_controls_row_widget = QWidget()
        self.brightness_controls_row_widget.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        brightness_info_row_2 = QHBoxLayout(self.brightness_controls_row_widget)
        brightness_info_row_2.setContentsMargins(0, 0, 0, 0)
        brightness_info_row_2.addWidget(self.resonance_metric_combo)
        brightness_info_row_2.addWidget(self.brightness_mode_combo)
        brightness_info_row_2.addWidget(self.brightness_graph_scale_combo)
        brightness_info_row_2.addWidget(self.brightness_diagnostics_checkbox)
        brightness_info_row_2.addWidget(self.brightness_check_button)
        brightness_info_row_2.addStretch(1)
        meter_vbox.addWidget(self.brightness_controls_row_widget)
        meter_vbox.addWidget(self.brightness_diagnostics_label)
        meter_vbox.addWidget(self.brightness_warning_label)

        bottom_layout.addWidget(self.meter_widget)
        self.meter_widget.setVisible(self.settings["show_meter"])
        self._refresh_brightness_compatibility_warning()

        # Vocal Weight Estimate meter bar
        self.weight_meter_widget = QWidget()
        self.weight_meter_widget.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        weight_layout = QHBoxLayout(self.weight_meter_widget)
        weight_layout.setContentsMargins(0, 0, 0, 0)
        lbl_weight = OutlinedLabel("Weight Est.:")
        lbl_weight.setFixedWidth(96)
        lbl_weight.setWordWrap(False)
        lbl_weight.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        lbl_weight.setToolTip(
            "Uses calibrated formant-corrected H1*-H2* when available; "
            "older baselines retain the previous spectral-tilt estimate."
        )
        self.weight_display.setWordWrap(False)
        self.weight_display.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        self.weight_display.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        weight_layout.addWidget(lbl_weight)
        weight_layout.addWidget(self.weight_meter, stretch=1)
        weight_layout.addWidget(self.weight_display)
        bottom_layout.addWidget(self.weight_meter_widget)
        self.weight_meter_widget.setVisible(self.settings["show_weight_meter"])

        # Breathiness estimate combines harmonicity with relative input level.
        self.breathiness_meter_widget = QWidget()
        self.breathiness_meter_widget.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        breathiness_layout = QHBoxLayout(self.breathiness_meter_widget)
        breathiness_layout.setContentsMargins(0, 0, 0, 0)
        lbl_breathiness = OutlinedLabel("Breathiness:")
        lbl_breathiness.setFixedWidth(96)
        lbl_breathiness.setWordWrap(False)
        lbl_breathiness.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        breathiness_layout.addWidget(lbl_breathiness)
        breathiness_layout.addWidget(self.breathiness_meter, stretch=1)
        bottom_layout.addWidget(self.breathiness_meter_widget)

        # Melody / Intonation meter bar
        self.melody_meter_widget = QWidget()
        self.melody_meter_widget.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        melody_layout = QHBoxLayout(self.melody_meter_widget)
        melody_layout.setContentsMargins(0, 0, 0, 0)
        lbl_melody = OutlinedLabel("Melody:")
        lbl_melody.setFixedWidth(96)
        lbl_melody.setWordWrap(False)
        lbl_melody.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        self.melody_display.setWordWrap(False)
        self.melody_display.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        self.melody_display.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        melody_layout.addWidget(lbl_melody)
        melody_layout.addWidget(self.melody_meter, stretch=1)
        melody_layout.addWidget(self.melody_display)
        bottom_layout.addWidget(self.melody_meter_widget)
        self.melody_meter_widget.setVisible(self.settings["show_melody_meter"])

        # Controls + Live Readouts
        self.pitch_display.setWordWrap(False)
        self.pitch_display.setAlignment(Qt.AlignCenter)
        self.pitch_display.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.formant_display.setWordWrap(False)
        self.formant_display.setAlignment(Qt.AlignCenter)
        self.formant_display.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.confidence_display.setWordWrap(False)
        self.confidence_display.setAlignment(Qt.AlignCenter)
        self.confidence_display.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.confidence_display.setToolTip(
            "CPP is a single-frame cepstral peak-prominence estimate, not standardized CPPS "
            "or a confidence probability. H1*-H2* is formant-corrected when reliable "
            "formants are available; otherwise the raw H1-H2 value is shown."
        )
        self.ref_mode_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.ref_mode_combo.setMinimumContentsLength(12)
        self.manual_record_timer_label.setWordWrap(False)
        self.echo_status_label.setWordWrap(False)

        self.control_buttons_row_1_widget = QWidget()
        self.control_buttons_row_1_widget.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        control_buttons_row_1 = QHBoxLayout(self.control_buttons_row_1_widget)
        control_buttons_row_1.setContentsMargins(0, 0, 0, 0)
        control_buttons_row_1.setSpacing(6)
        control_buttons_row_1.addWidget(self.record_button)
        control_buttons_row_1.addWidget(self.capture_mode_combo)
        control_buttons_row_1.addWidget(self.manual_record_timer_label)
        control_buttons_row_1.addWidget(self.replay_last_button)
        control_buttons_row_1.addWidget(self.dont_save_checkbox)
        control_buttons_row_1.addWidget(self.echo_practice_checkbox)
        control_buttons_row_1.addWidget(self.echo_status_label)
        pitch_pipe_group = QHBoxLayout()
        pitch_pipe_group.setSpacing(1)
        pitch_pipe_group.addWidget(self.pitch_pipe_button)
        pitch_pipe_group.addWidget(self.pitch_pipe_options_button)
        control_buttons_row_1.addLayout(pitch_pipe_group)
        control_buttons_row_1.addStretch(1)

        self.control_buttons_row_2_widget = QWidget()
        self.control_buttons_row_2_widget.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        control_buttons_row_2 = QHBoxLayout(self.control_buttons_row_2_widget)
        control_buttons_row_2.setContentsMargins(0, 0, 0, 0)
        control_buttons_row_2.setSpacing(6)
        control_buttons_row_2.addWidget(self.calibrate_button)
        lbl_mic = OutlinedLabel("Mic:")
        control_buttons_row_2.addWidget(lbl_mic)
        control_buttons_row_2.addWidget(self.baseline_profile_combo)
        control_buttons_row_2.addWidget(self.baseline_profile_actions_button)
        lbl_target = OutlinedLabel("Target:")
        control_buttons_row_2.addWidget(lbl_target)
        control_buttons_row_2.addWidget(self.toolbar_target_profile_combo)
        control_buttons_row_2.addWidget(self.ref_mode_combo)
        control_buttons_row_2.addStretch(1)

        self._bottom_outlined_labels = (
            self.pitch_display,
            self.formant_display,
            self.confidence_display,
            self.resonance_display,
            self.weight_display,
            self.melody_display,
            self.brightness_subtitle_label,
            self.brightness_quality_label,
            self.brightness_diagnostics_label,
            self.brightness_warning_label,
            self.baseline_profile_mismatch_label,
            self.noise_gate_value_label,
            lbl_noise_gate,
            lbl_bright,
            lbl_weight,
            lbl_breathiness,
            lbl_melody,
            lbl_mic,
            lbl_target,
        )

        self.mic_profile_status_row_widget = QWidget()
        self.mic_profile_status_row_widget.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        mic_profile_status_row = QHBoxLayout(self.mic_profile_status_row_widget)
        mic_profile_status_row.setContentsMargins(0, 0, 0, 0)
        self.baseline_profile_mismatch_label.setWordWrap(False)
        self.baseline_profile_mismatch_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Fixed
        )
        mic_profile_status_row.addWidget(self.baseline_profile_mismatch_label, 1)
        mic_profile_status_row.addWidget(self.calibrate_new_mic_profile_button)
        self.mic_profile_status_row_widget.setVisible(
            not self.baseline_profile_mismatch_label.isHidden()
        )

        self.control_readouts_row_widget = QWidget()
        self.control_readouts_row_widget.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        control_readouts_row = QHBoxLayout(self.control_readouts_row_widget)
        control_readouts_row.setContentsMargins(0, 0, 0, 0)
        control_readouts_row.addWidget(self.pitch_display, stretch=1)
        control_readouts_row.addWidget(self.formant_display, stretch=1)
        control_readouts_row.addWidget(self.confidence_display, stretch=1)

        bottom_layout.addWidget(self.control_buttons_row_1_widget)
        bottom_layout.addWidget(self.control_buttons_row_2_widget)
        bottom_layout.addWidget(self.mic_profile_status_row_widget)
        bottom_layout.addWidget(self.control_readouts_row_widget)
        bottom_layout.addStretch(1)

        self.practice_bottom_panel = bottom_panel
        self.practice_bottom_scroll = _wrap_tab_scrollable(bottom_panel)
        self.practice_main_splitter = QSplitter(Qt.Vertical)
        self.practice_main_splitter.setChildrenCollapsible(False)
        self.practice_main_splitter.addWidget(self.practice_plot_splitter)
        self.practice_main_splitter.addWidget(self.practice_bottom_scroll)
        self.practice_main_splitter.setStretchFactor(0, 3)
        self.practice_main_splitter.setStretchFactor(1, 1)
        self.practice_layout.addWidget(self.practice_main_splitter, stretch=1)
        self._apply_prompt_position()
        self._update_live_practice_row_heights()

        self.tabs.addTab(_wrap_tab_scrollable(practice_tab), "Live Practice")
        self.tabs.setTabToolTip(0, "Live Practice (Ctrl+1)")

        # --- Tab 2: Past Recordings ---
        rec_tab = QWidget()
        rec_layout = QVBoxLayout(rec_tab)
        self.rec_status_label.setWordWrap(True)
        rec_layout.addWidget(self.rec_status_label)

        filter_row = QHBoxLayout()
        filter_row.addWidget(self.rec_search_edit, stretch=1)
        filter_row.addWidget(self.rec_fav_filter_checkbox)
        filter_row.addWidget(self.rec_source_filter_combo)
        filter_row.addWidget(self.rec_date_filter_combo)
        rec_layout.addLayout(filter_row)
        rec_layout.addWidget(self.rec_tag_chips_widget)

        contour_group = QGroupBox("Phrase-Level Pitch Contour (Click to Seek / Drag to Loop)")
        contour_layout = QVBoxLayout(contour_group)
        contour_layout.addWidget(self.rec_canvas)

        details_group = QGroupBox("Selected Clip Details")
        details_layout = QVBoxLayout(details_group)
        details_layout.addWidget(self.rec_details_label)
        flags_row = QHBoxLayout()
        flags_row.addWidget(self.favorite_checkbox)
        flags_row.addWidget(self.exclude_trends_checkbox, stretch=1)
        flags_row.addWidget(self.derive_profile_button)
        details_layout.addLayout(flags_row)
        preset_tags_row = QHBoxLayout()
        preset_tags_row.addWidget(QLabel("Tags:"))
        for tag_name in PRESET_TAGS:
            preset_tags_row.addWidget(self.preset_tag_checkboxes[tag_name])
        preset_tags_row.addWidget(self.clip_tags_edit, stretch=1)
        preset_tags_row.addWidget(self.clip_tags_apply_button)
        details_layout.addLayout(preset_tags_row)
        details_layout.addWidget(self.notes_edit)
        details_layout.addWidget(self.save_notes_button)

        self.recordings_splitter = QSplitter(Qt.Vertical)
        self.recordings_splitter.setChildrenCollapsible(False)
        self.recordings_splitter.addWidget(self.recordings_list)
        self.recordings_splitter.addWidget(contour_group)
        self.recordings_splitter.addWidget(details_group)
        self.recordings_splitter.setStretchFactor(0, 2)
        self.recordings_splitter.setStretchFactor(1, 2)
        self.recordings_splitter.setStretchFactor(2, 1)
        rec_layout.addWidget(self.recordings_splitter, stretch=1)

        self.ab_status_label.setWordWrap(True)
        rec_layout.addWidget(self.ab_status_label)
        rec_btn_row_1 = QHBoxLayout()
        rec_btn_row_1.addWidget(self.rec_play_button)
        rec_btn_row_1.addWidget(self.rec_stop_button)
        rec_btn_row_1.addWidget(self.rec_speed_button)
        rec_btn_row_1.addWidget(self.rec_loop_checkbox)
        rec_btn_row_1.addWidget(self.rec_clear_region_button)
        rec_btn_row_1.addWidget(self.rec_playback_pos_label)
        rec_btn_row_1.addWidget(self.ab_set_a_button)
        rec_btn_row_1.addWidget(self.ab_set_b_button)
        rec_btn_row_1.addWidget(self.ab_compare_button)
        rec_btn_row_1.addStretch(1)

        rec_btn_row_2 = QHBoxLayout()
        rec_btn_row_2.addWidget(self.import_audio_button)
        rec_btn_row_2.addWidget(self.trim_clip_button)
        rec_btn_row_2.addWidget(self.batch_reanalyze_button)
        rec_btn_row_2.addWidget(self.batch_export_csv_button)
        rec_btn_row_2.addWidget(self.export_csv_button)
        rec_btn_row_2.addWidget(self.export_json_button)
        rec_btn_row_2.addWidget(self.rec_delete_button)
        rec_btn_row_2.addWidget(self.rec_refresh_button)
        rec_btn_row_2.addStretch(1)

        progress_row = QHBoxLayout()
        progress_row.addWidget(self.library_progress_bar, stretch=1)
        progress_row.addWidget(self.library_cancel_button)

        rec_layout.addLayout(rec_btn_row_1)
        rec_layout.addLayout(rec_btn_row_2)
        rec_layout.addLayout(progress_row)

        self.tabs.addTab(_wrap_tab_scrollable(rec_tab), "Past Recordings")
        self.tabs.setTabToolTip(1, "Past Recordings (Ctrl+2)")

        trends_tab = QWidget()
        trends_layout = QVBoxLayout(trends_tab)
        trends_controls_row_1 = QHBoxLayout()
        self.trends_mode_combo = QComboBox()
        self.trends_mode_combo.addItem("Voiced Brightness", BRIGHTNESS_MODE_VOICED)
        self.trends_mode_combo.addItem("Whole-Speech Brightness", BRIGHTNESS_MODE_WHOLE_SPEECH)
        self.trends_ref_combo = QComboBox()
        self.trends_ref_combo.addItem("Reference: All Compatible", "all")
        self.trends_ref_combo.addItem("Reference: Speaking", "speaking")
        self.trends_ref_combo.addItem("Reference: /a/", "/a/")
        self.trends_ref_combo.addItem("Reference: /i/", "/i/")
        self.trends_ref_combo.addItem("Reference: /u/", "/u/")
        self.trends_strict_checkbox = QCheckBox("Match current methodology && band only")
        self.trends_strict_checkbox.setChecked(True)
        trends_refresh_button = QPushButton("Refresh Trends")
        self.trends_filter_status = QLabel("")
        self.trends_filter_status.setWordWrap(True)
        trends_controls_row_1.addWidget(QLabel("Brightness Mode:"))
        trends_controls_row_1.addWidget(self.trends_mode_combo)
        trends_controls_row_1.addWidget(self.trends_ref_combo)
        trends_controls_row_1.addWidget(trends_refresh_button)
        trends_controls_row_1.addStretch(1)

        trends_controls_row_2 = QHBoxLayout()
        trends_controls_row_2.addWidget(self.trends_strict_checkbox)
        trends_controls_row_2.addWidget(self.trends_filter_status, stretch=1)

        trends_refresh_button.clicked.connect(self.refresh_trends)
        self.trends_mode_combo.currentIndexChanged.connect(lambda _: self.refresh_trends())
        self.trends_ref_combo.currentIndexChanged.connect(lambda _: self.refresh_trends())
        self.trends_strict_checkbox.toggled.connect(lambda _: self.refresh_trends())
        trends_layout.addLayout(trends_controls_row_1)
        trends_layout.addLayout(trends_controls_row_2)
        trends_layout.addWidget(self.trends_canvas, stretch=3)
        self.practice_calendar_summary = QLabel()
        trends_layout.addWidget(self.practice_calendar_summary)
        self.calendar_canvas.setMinimumHeight(110)
        self.calendar_canvas.mpl_connect(
            "motion_notify_event", self._on_calendar_hover
        )
        trends_layout.addWidget(self.calendar_canvas, stretch=1)
        self.tabs.addTab(_wrap_tab_scrollable(trends_tab), "Progress && Trends")
        self.tabs.setTabToolTip(2, "Progress & Trends (Ctrl+3)")

        self.tabs.addTab(_wrap_tab_scrollable(self.drills_tab_widget), "Drills")
        self.tabs.setTabToolTip(3, "Guided Drills (Ctrl+4)")

        self.advanced_tab_widget = self._build_advanced_analysis_tab()
        if self.settings.get("show_advanced_analysis", True):
            idx = self.tabs.addTab(self.advanced_tab_widget, "Advanced Analysis")
            self.tabs.setTabToolTip(idx, "Advanced Analysis (Ctrl+5)")

        self._rebuild_plots()
        self._clear_clip_contour("Select a recording to view its pitch contour")

    def _build_advanced_analysis_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        sections = QTabWidget()
        layout.addWidget(sections)

        # Speech segmentation
        segmentation_tab = QWidget()
        segmentation_layout = QVBoxLayout(segmentation_tab)
        self.segmentation_status = QLabel(
            "Select an analyzed recording. Speech activity uses level and voicing; "
            "vowel candidates require stable voiced formants."
        )
        self.segmentation_status.setWordWrap(True)
        self.reanalyze_button = QPushButton("Re-analyze Selected Recording")
        self.segmentation_list = QListWidget()
        self.vowel_segment_details = QLabel("Vowel segment details will appear here.")
        self.vowel_segment_details.setWordWrap(True)
        segmentation_layout.addWidget(self.segmentation_status)
        segmentation_layout.addWidget(self.reanalyze_button)
        segmentation_layout.addWidget(self.segmentation_list, stretch=1)
        segmentation_layout.addWidget(self.vowel_segment_details)
        sections.addTab(_wrap_tab_scrollable(segmentation_tab), "1. Speech Segmentation")

        # Continuous formant tracks
        formant_tab = QWidget()
        formant_layout = QVBoxLayout(formant_tab)
        self.formant_track_combo = QComboBox()
        self.formant_track_combo.addItems(["F1", "F2", "F3"])
        self.show_raw_formant_checkbox = QCheckBox("Raw")
        self.show_raw_formant_checkbox.setChecked(True)
        self.show_smoothed_formant_checkbox = QCheckBox("Smoothed")
        self.show_smoothed_formant_checkbox.setChecked(True)
        self.show_bandwidth_checkbox = QCheckBox("Bandwidth")
        self.show_reliability_checkbox = QCheckBox("Reliability")
        self.show_reliability_checkbox.setChecked(True)
        self.show_vowel_boundaries_checkbox = QCheckBox("Vowel boundaries")
        self.show_vowel_boundaries_checkbox.setChecked(True)
        self.show_voicing_regions_checkbox = QCheckBox("Voiced/unvoiced regions")
        self.show_voicing_regions_checkbox.setChecked(True)

        formant_controls_row_1 = QHBoxLayout()
        for control in (
            self.formant_track_combo, self.show_raw_formant_checkbox,
            self.show_smoothed_formant_checkbox, self.show_bandwidth_checkbox,
        ):
            formant_controls_row_1.addWidget(control)
        formant_controls_row_1.addStretch(1)

        formant_controls_row_2 = QHBoxLayout()
        for control in (
            self.show_reliability_checkbox, self.show_vowel_boundaries_checkbox,
            self.show_voicing_regions_checkbox,
        ):
            formant_controls_row_2.addWidget(control)
        formant_controls_row_2.addStretch(1)

        formant_layout.addLayout(formant_controls_row_1)
        formant_layout.addLayout(formant_controls_row_2)
        self.formant_track_status = QLabel(
            "Praat formant tracks may be missing in unvoiced, noisy or weakly voiced frames."
        )
        self.formant_track_status.setWordWrap(True)
        formant_layout.addWidget(self.formant_track_status)
        self.formant_track_figure = Figure(figsize=(9, 4))
        self.formant_track_canvas = FigureCanvas(self.formant_track_figure)
        _configure_transparent_canvas(self.formant_track_canvas)
        self.formant_track_canvas.setMinimumSize(180, 140)
        formant_layout.addWidget(self.formant_track_canvas, stretch=1)
        sections.addTab(_wrap_tab_scrollable(formant_tab), "2. Formant Tracking")

        # Vowel transitions
        transition_tab = QWidget()
        transition_layout = QVBoxLayout(transition_tab)
        self.transition_status = QLabel(
            "Formant movement across a vowel is expected during articulation; it is not "
            "automatically treated as resonance instability."
        )
        self.transition_status.setWordWrap(True)
        self.vowel_trajectory_figure = Figure(figsize=(8, 4))
        self.vowel_trajectory_canvas = FigureCanvas(self.vowel_trajectory_figure)
        _configure_transparent_canvas(self.vowel_trajectory_canvas)
        self.vowel_trajectory_canvas.setMinimumSize(180, 140)
        self.vowel_trajectory_canvas.setToolTip(
            "F1/F2 trajectory for accepted and unclassified candidate vowel regions."
        )
        self.transition_details = QLabel("Select a candidate segment to inspect its trajectory.")
        self.transition_details.setWordWrap(True)
        transition_layout.addWidget(self.transition_status)
        transition_layout.addWidget(self.vowel_trajectory_canvas, stretch=1)
        transition_layout.addWidget(self.transition_details)
        sections.addTab(_wrap_tab_scrollable(transition_tab), "3. Vowel Transitions")

        # Recording comparison
        compare_tab = QWidget()
        compare_layout = QVBoxLayout(compare_tab)
        self.comparison_metric_combo = QComboBox()
        self.comparison_metric_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.comparison_metric_combo.setMinimumContentsLength(12)
        self.comparison_metric_combo.addItem("Pitch (Hz)", "f0_hz")
        self.comparison_metric_combo.addItem("F1 (Hz)", "f1_hz")
        self.comparison_metric_combo.addItem("F2 (Hz)", "f2_hz")
        self.comparison_metric_combo.addItem("F3 (Hz)", "f3_hz")
        self.comparison_metric_combo.addItem("Voiced Brightness (Hz)", "brightness_voiced_hz")
        self.comparison_metric_combo.addItem("Whole-Speech Brightness (Hz)", "brightness_whole_speech_hz")
        self.comparison_metric_combo.addItem("Brightness Shift (%)", "brightness_relative_pct")
        self.comparison_metric_combo.addItem("High/Low Energy Ratio (dB)", "spectral_high_low_ratio_db")
        self.comparison_metric_combo.addItem("Spectral Slope (dB/kHz)", "spectral_slope_db_per_khz")
        self.comparison_metric_combo.addItem("Weight proxy shift (dB)", "weight_shift_db")
        self.comparison_metric_combo.addItem("HNR (dB)", "hnr_db")
        self.comparison_metric_combo.addItem("CPP (dB)", "cpp_db")
        self.comparison_metric_combo.addItem("Consistency variation (%)", "consistency_variation_pct")
        self.comparison_metric_combo.addItem("Target-zone membership", "target_zone")
        self.comparison_metric_combo.addItem("Measurement validity", "validity")
        self.alignment_mode_combo = QComboBox()
        self.alignment_mode_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.alignment_mode_combo.setMinimumContentsLength(12)
        self.alignment_mode_combo.addItems([
            "Original timeline", "Manual anchors", "Automatic (MFCC-DTW)"
        ])
        self.auto_align_button = QPushButton("Find Automatic Alignment")
        self.aligned_play_button = QPushButton("Play Aligned A/B")
        self.aligned_play_button.setToolTip(
            "Alternates corresponding A/B segments; B is time-stretched between the chosen anchors."
        )

        compare_controls_row_1 = QHBoxLayout()
        compare_controls_row_1.addWidget(QLabel("Metric:"))
        compare_controls_row_1.addWidget(self.comparison_metric_combo, stretch=1)
        compare_controls_row_1.addWidget(QLabel("Timeline:"))
        compare_controls_row_1.addWidget(self.alignment_mode_combo, stretch=1)

        compare_controls_row_2 = QHBoxLayout()
        compare_controls_row_2.addWidget(self.auto_align_button)
        compare_controls_row_2.addWidget(self.aligned_play_button)
        compare_controls_row_2.addStretch(1)

        compare_layout.addLayout(compare_controls_row_1)
        compare_layout.addLayout(compare_controls_row_2)

        anchor_controls = QHBoxLayout()
        self.anchor_a_spin = QDoubleSpinBox()
        self.anchor_b_spin = QDoubleSpinBox()
        for spin in (self.anchor_a_spin, self.anchor_b_spin):
            spin.setRange(0, 3600)
            spin.setDecimals(2)
            spin.setSingleStep(0.1)
            spin.setSuffix(" s")
        self.add_anchor_button = QPushButton("Add Anchor Pair")
        self.remove_anchor_button = QPushButton("Remove Selected Anchor")
        self.anchor_list = QListWidget()
        self.anchor_list.setMinimumHeight(60)
        self.alignment_status = QLabel("Set A and B in Past Recordings to compare.")
        self.alignment_status.setWordWrap(True)
        anchor_controls.addWidget(QLabel("A time:"))
        anchor_controls.addWidget(self.anchor_a_spin)
        anchor_controls.addWidget(QLabel("B time:"))
        anchor_controls.addWidget(self.anchor_b_spin)
        anchor_controls.addWidget(self.add_anchor_button)
        anchor_controls.addWidget(self.remove_anchor_button)
        compare_layout.addLayout(anchor_controls)
        compare_layout.addWidget(self.alignment_status)
        self.comparison_figure = Figure(figsize=(9, 4))
        self.comparison_canvas = FigureCanvas(self.comparison_figure)
        _configure_transparent_canvas(self.comparison_canvas)
        self.comparison_canvas.setMinimumSize(180, 140)
        self.comparison_splitter = QSplitter(Qt.Vertical)
        self.comparison_splitter.setChildrenCollapsible(False)
        self.comparison_splitter.addWidget(self.anchor_list)
        self.comparison_splitter.addWidget(self.comparison_canvas)
        self.comparison_splitter.setStretchFactor(0, 1)
        self.comparison_splitter.setStretchFactor(1, 3)
        compare_layout.addWidget(self.comparison_splitter, stretch=1)
        sections.addTab(_wrap_tab_scrollable(compare_tab), "4. Recording Comparison")

        # Target profiles
        targets_tab = QWidget()
        targets_layout = QVBoxLayout(targets_tab)
        targets_intro = QLabel(
            "Target profiles are independent of calibration references. Unset profile "
            "ranges remain optional."
        )
        targets_intro.setWordWrap(True)
        targets_layout.addWidget(targets_intro)
        target_row = QHBoxLayout()
        self.active_profile_combo = QComboBox()
        self.active_profile_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.active_profile_combo.setMinimumContentsLength(12)
        self.active_profile_combo.addItems(
            [profile["name"] for profile in self.settings.get("target_profiles", [])]
        )
        self.active_profile_combo.setCurrentText(
            self.settings.get("active_target_profile", "Default")
        )
        self.manage_profiles_button = QPushButton("Manage Target Profiles...")
        target_row.addWidget(QLabel("Active profile:"))
        target_row.addWidget(self.active_profile_combo, 1)
        target_row.addWidget(self.manage_profiles_button)
        targets_layout.addLayout(target_row)
        self.target_profile_summary = QLabel()
        self.target_profile_summary.setWordWrap(True)
        targets_layout.addWidget(self.target_profile_summary)
        targets_layout.addStretch(1)
        sections.addTab(_wrap_tab_scrollable(targets_tab), "5. Target Profiles")

        # Session repeatability
        repeatability_tab = QWidget()
        repeatability_layout = QVBoxLayout(repeatability_tab)
        repeatability_header = QHBoxLayout()
        self.repeatability_session_combo = QComboBox()
        self.repeatability_session_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.repeatability_session_combo.setMinimumContentsLength(12)
        self.repeatability_refresh_button = QPushButton("Refresh Session Analytics")
        repeatability_header.addWidget(QLabel("Session group:"))
        repeatability_header.addWidget(self.repeatability_session_combo, 1)
        repeatability_header.addWidget(self.repeatability_refresh_button)
        repeatability_layout.addLayout(repeatability_header)
        self.repeatability_summary = QPlainTextEdit()
        self.repeatability_summary.setReadOnly(True)
        self.repeatability_summary.setPlaceholderText(
            "Session medians and between-session variability will appear here."
        )
        repeatability_layout.addWidget(self.repeatability_summary, stretch=1)
        sections.addTab(_wrap_tab_scrollable(repeatability_tab), "6. Session Repeatability")

        coupling_tab = QWidget()
        coupling_layout = QVBoxLayout(coupling_tab)
        coupling_controls = QHBoxLayout()
        self.coupling_scope_combo = QComboBox()
        self.coupling_scope_combo.addItem("Selected Clip", "selected")
        self.coupling_scope_combo.addItem("Filtered Clips", "filtered")
        self.coupling_scope_combo.addItem("Current Session Clips", "session")
        self.coupling_include_excluded_checkbox = QCheckBox(
            "Include clips excluded from trends"
        )
        self.coupling_refresh_button = QPushButton("Refresh Coupling")
        coupling_controls.addWidget(QLabel("Scope:"))
        coupling_controls.addWidget(self.coupling_scope_combo)
        coupling_controls.addWidget(self.coupling_include_excluded_checkbox)
        coupling_controls.addWidget(self.coupling_refresh_button)
        coupling_controls.addStretch(1)
        coupling_layout.addLayout(coupling_controls)
        self.coupling_status_label = QLabel(
            "Corrected H1*-H2* requires a valid formant profile; loudness requires "
            "valid voiced pitch. Correlation is descriptive only."
        )
        self.coupling_status_label.setWordWrap(True)
        coupling_layout.addWidget(self.coupling_status_label)
        self.coupling_figure = Figure(figsize=(10, 4))
        self.coupling_axes = self.coupling_figure.subplots(1, 2)
        self.coupling_canvas = FigureCanvas(self.coupling_figure)
        _configure_transparent_canvas(self.coupling_canvas)
        self.coupling_canvas.setMinimumHeight(220)
        coupling_layout.addWidget(self.coupling_canvas, stretch=1)
        sections.addTab(_wrap_tab_scrollable(coupling_tab), "7. Pitch Coupling")

        # Personal Perceptual Brightness Validation
        self.brightness_comparison_widget = BrightnessComparisonWidget(
            recordings_dir=self.recordings_dir,
            get_settings=lambda: self.settings,
            get_baselines=lambda: self.baselines,
            analyze_clip_fn=self._analyze_clip,
            p_audio=self.p,
            play_clip_fn=self._play_comparison_clips,
            on_recording_saved=self.refresh_recordings_list,
            sample_rate_fn=lambda: self.sample_rate,
        )
        self.advanced_sections = sections
        self.brightness_comparison_tab = _wrap_tab_scrollable(
            self.brightness_comparison_widget
        )
        sections.addTab(self.brightness_comparison_tab, "8. Brightness Comparison")

        return tab

    def _apply_prompt_position(self):
        self.practice_layout.removeWidget(self.reading_prompts_widget)
        if self.settings.get("reading_prompt_position", "Top") == "Bottom":
            self.practice_layout.addWidget(self.reading_prompts_widget)
        else:
            self.practice_layout.insertWidget(0, self.reading_prompts_widget)

    def _capture_tier2_practice_delta(self):
        timer = getattr(getattr(self, "drills_tab_widget", None), "session_timer", None)
        if timer is None:
            return
        current = float(timer.voiced_seconds)
        if current < self._last_calendar_voiced_seconds:
            self._last_calendar_voiced_seconds = 0.0
        delta = max(0.0, current - self._last_calendar_voiced_seconds)
        self._last_calendar_voiced_seconds = current
        if delta <= 0:
            return
        day = datetime.now().date().isoformat()
        self._pending_practice_deltas[day] = (
            self._pending_practice_deltas.get(day, 0.0) + delta
        )

    def _flush_practice_log(self):
        dirty = False
        if self._pending_practice_deltas:
            for day, seconds in self._pending_practice_deltas.items():
                self.practice_log = add_practice(
                    self.practice_log,
                    day,
                    voiced_seconds=seconds,
                    session_id=self.practice_session_id,
                )
            self._pending_practice_deltas.clear()
            dirty = True
        if not dirty:
            return
        try:
            self.practice_log = save_practice_log(
                self.practice_log_path, self.practice_log
            )
        except (OSError, ValueError) as exc:
            self.recent_processing_errors.append(f"Practice calendar save: {exc}")
        self._refresh_practice_calendar()

    def _record_practice_clip(self, source):
        if source not in ("vad", "manual"):
            return
        self.practice_log = add_practice(
            self.practice_log,
            datetime.now().date(),
            clip_count=1,
            session_id=self.practice_session_id,
        )
        try:
            self.practice_log = save_practice_log(
                self.practice_log_path, self.practice_log
            )
        except (OSError, ValueError) as exc:
            self.recent_processing_errors.append(f"Practice calendar save: {exc}")
        self._refresh_practice_calendar()

    def _refresh_practice_calendar(self):
        if not hasattr(self, "calendar_figure"):
            return
        updated = backfill_missing_days(
            self.practice_log,
            getattr(self, "_all_recording_entries", []),
        )
        if updated != self.practice_log:
            self.practice_log = updated
            try:
                self.practice_log = save_practice_log(
                    self.practice_log_path, self.practice_log
                )
            except (OSError, ValueError) as exc:
                self.recent_processing_errors.append(
                    f"Practice calendar backfill: {exc}"
                )
        summary = calendar_summary(self.practice_log)
        self.practice_calendar_summary.setText(
            f"Current Streak: {summary['current_streak_days']} day(s)   |   "
            f"Longest Streak: {summary['longest_streak_days']} day(s)   |   "
            f"7-Day Voiced: {summary['voiced_minutes_7d']:.1f} min   |   "
            f"30-Day Voiced: {summary['voiced_minutes_30d']:.1f} min"
        )
        self.calendar_figure.set_facecolor(self._diagram_background_rgba("background"))
        text_color = self.theme_colors["text"]
        border_color = self.theme_colors["border"]
        activity = summary["activity"]
        axis = self.calendar_axis
        axis.clear()
        axis.set_facecolor(self._diagram_background_rgba("surface"))
        values = [item["voiced_seconds"] / 60.0 for item in activity]
        peak = max(values, default=0.0)
        colors = [
            "#4cc9f0" if value > 0 else "#33404d"
            for value in values
        ]
        bars = axis.bar(range(len(activity)), values, color=colors, width=0.8)
        axis.set_ylim(0, max(1.0, peak * 1.15))
        axis.set_ylabel("Voiced min/day", color=text_color)
        axis.set_title("Practice activity — last 12 weeks", color=text_color)
        axis.grid(True, axis="y", alpha=0.2, color=border_color)
        axis.set_xticks(list(range(0, len(activity), 7)))
        axis.set_xticklabels(
            [activity[index]["date"][5:] for index in range(0, len(activity), 7)],
            rotation=0,
        )
        axis.set_xlim(-0.7, len(activity) - 0.3)
        axis.tick_params(axis="both", labelsize=8, colors=text_color)
        for spine in axis.spines.values():
            spine.set_color(border_color)
        self._apply_matplotlib_text_style(axis)
        self._calendar_bars = list(zip(bars, activity))
        self.calendar_canvas.draw_idle()

    def _on_calendar_hover(self, event):
        if event.inaxes is None or event.xdata is None:
            self.calendar_canvas.setToolTip("")
            return
        for bar, item in getattr(self, "_calendar_bars", []):
            contains, _ = bar.contains(event)
            if contains:
                self.calendar_canvas.setToolTip(
                    f"{item['date']}: {item['voiced_seconds'] / 60.0:.1f} voiced min, "
                    f"{item['clip_count']} clips, {item['session_count']} sessions"
                )
                return
        self.calendar_canvas.setToolTip("")

    def _rebuild_plots(self):
        active_profile = self._active_target_profile()
        show_pitch_targets = bool(
            self.settings["show_target_zones"]
            and active_profile.get("pitch") is not None
        )
        show_res_targets = bool(
            self.settings["show_target_zones"]
            and active_profile.get("resonance") is not None
        )
        font_family = str(self.settings.get("font_family") or "").strip()
        try:
            font_size = int(round(float(self.settings.get("font_size", 10))))
        except (TypeError, ValueError):
            font_size = 10
        font_size = max(8, min(20, font_size))
        font_bold = bool(self.settings.get("font_bold", False))

        has_wallpaper = bool(
            hasattr(self, "background_pixmap") and not self.background_pixmap.isNull()
        )
        self.live_plots.configure_layout(
            settings=self.settings,
            theme_colors=self.theme_colors,
            display_seconds=self.display_seconds,
            max_freq=self.max_freq,
            has_parselmouth=HAS_PARSELMOUTH,
            show_pitch_targets=show_pitch_targets,
            show_res_targets=show_res_targets,
            metric_mode=self._effective_resonance_metric(),
            base_pitch_hz=self._get_display_baseline_pitch(),
            outline_spec=self._get_text_outline_spec(),
            font_spec={
                "family": font_family,
                "size": font_size,
                "bold": font_bold,
            },
            opacity=self.diagram_background_alpha,
            has_wallpaper=has_wallpaper,
        )
        self.vowel_space_plot.setVisible(
            bool(self.settings.get("show_vowel_space", True))
        )
        self.live_plots.update_spectrogram(
            self.spec_ring_buffer.buffer, self.display_seconds, self.max_freq
        )
        self.live_plots.update_formants(
            self.pitch_times, self.f1_history, self.f2_history, self.f3_history
        )
        self.live_plots.update_pitch(self.pitch_times, self.pitch_history)
        self._update_brightness_graph_lines()
        self._update_2d_plot()

        if hasattr(self, "rec_figure") and hasattr(self, "rec_ax"):
            self.rec_figure.set_facecolor(self._diagram_background_rgba("background"))
            self.rec_ax.set_facecolor(self._diagram_background_rgba("surface"))
            for spine in self.rec_ax.spines.values():
                spine.set_color(self.theme_colors["border"])
            self._apply_matplotlib_text_style(self.rec_ax)
            self.rec_canvas.draw_idle()

    def _refresh_brightness_compatibility_warning(self):
        if not hasattr(self, "brightness_warning_label"):
            return
        cfg = {
            "fmin_hz": self.settings.get("brightness_min_hz", DEFAULT_BRIGHTNESS_MIN_HZ),
            "fmax_hz": self.settings.get("brightness_max_hz", DEFAULT_BRIGHTNESS_MAX_HZ),
            "methodology_version": BRIGHTNESS_METHODOLOGY_VERSION,
        }
        compat = check_baseline_compatibility(
            self.baselines,
            current_device_name=self._selected_input_device_name(),
            current_sample_rate=self.sample_rate,
            current_config=cfg,
        )
        if compat["warnings"]:
            warn_text = "Baseline notice: " + " | ".join(compat["warnings"])
            self.brightness_warning_label.setText(warn_text)
            self.brightness_warning_label.setToolTip(warn_text)
            self.brightness_warning_label.setVisible(True)
        else:
            self.brightness_warning_label.clear()
            self.brightness_warning_label.setToolTip("")
            self.brightness_warning_label.setVisible(False)

    def _on_resonance_metric_changed(self):
        metric = self.resonance_metric_combo.currentData()
        if metric not in ("delta_f", "centroid"):
            return
        self.settings["resonance_metric"] = metric
        self._save_settings()
        self.brightness_hz_smooth.clear()
        self.brightness_pct_smooth.clear()
        self.res_shift_smooth.clear()
        self.resonance_smoother.reset()
        self._last_brightness_ref_tag = None
        self._update_brightness_subtitle()
        self._set_brightness_readout(self._baseline_status_text())
        self._rebuild_plots()

    def _on_brightness_mode_changed(self):
        mode = self.brightness_mode_combo.currentData()
        if mode not in (BRIGHTNESS_MODE_VOICED, BRIGHTNESS_MODE_WHOLE_SPEECH):
            return
        self.settings["brightness_mode"] = mode
        self._save_settings()
        self.brightness_hz_smooth.clear()
        self.brightness_pct_smooth.clear()
        self.res_shift_smooth.clear()
        self.resonance_smoother.reset()
        self._last_brightness_ref_tag = None
        self._pending_ref_tag = None
        self._pending_ref_count = 0
        self._rebuild_plots()

    def _on_brightness_graph_scale_changed(self):
        scale = self.brightness_graph_scale_combo.currentData()
        if scale not in ("relative", "absolute"):
            return
        self.settings["brightness_graph_scale"] = scale
        self._save_settings()
        self._rebuild_plots()

    def _on_brightness_diagnostics_toggled(self, checked):
        self.settings["show_brightness_diagnostics"] = bool(checked)
        self.brightness_diagnostics_label.setVisible(bool(checked))
        self._save_settings()

    def _open_brightness_comparison_tab(self):
        if not self.settings.get("show_advanced_analysis", True):
            self.settings["show_advanced_analysis"] = True
            self._update_advanced_tab_visibility()
        self.tabs.setCurrentWidget(self.advanced_tab_widget)
        if hasattr(self, "advanced_sections") and hasattr(self, "brightness_comparison_tab"):
            self.advanced_sections.setCurrentWidget(self.brightness_comparison_tab)

    def _play_comparison_clips(self, path_a, path_b=False):
        if path_b and isinstance(path_b, str) and os.path.exists(path_b):
            self.ab_queue = [path_b]
            self._start_recording_playback(path_a, preserve_queue=True)
        else:
            self.ab_queue.clear()
            self._start_recording_playback(path_a)

    def open_calibration_wizard(self):
        # Stop live recording/playback so the wizard has exclusive mic access
        was_recording = self.recording
        if was_recording:
            self.toggle_recording()
        self.stop_playback()
        if not self._configure_input_sample_rate():
            return

        dev_info = {
            "input_device_index": self.settings.get("input_device_index"),
            "input_device_name": self._selected_input_device_name(),
            "sample_rate": self.sample_rate,
        }
        dlg = CalibrationWizard(
            self.p,
            self.sample_rate,
            self.chunk_size,
            self.settings,
            self.baselines,
            self,
            device_info=dev_info,
        )
        accepted = dlg.exec_() == QDialog.Accepted
        self.settings["calibration_wizard_width"] = dlg.width()
        self.settings["calibration_wizard_height"] = dlg.height()
        if accepted:
            self.baselines = dlg.get_baselines()
            eff_ceil = dlg.get_effective_formant_ceiling()
            if eff_ceil is not None:
                self.settings["formant_ceiling"] = int(round(eff_ceil))
            active_prof = get_profile(
                self.baseline_store, getattr(self, "active_baseline_profile_id", None)
            )
            sig = getattr(self, "input_device_signature", None)
            if (
                active_prof is not None
                and not active_prof.get("device_signature")
                and isinstance(sig, dict)
                and sig.get("device_name")
            ):
                self.baseline_store = assign_profile_to_device(
                    self.baseline_store, active_prof["id"], sig
                )
            self._save_baselines()
            self.vowel_space_plot.set_baselines(self.baselines)
            self.res_shift_smooth.clear()
            self.brightness_hz_smooth.clear()
            self.brightness_pct_smooth.clear()
            self.resonance_smoother.reset()
            self.weight_shift_smooth.clear()
            self.scatter_history.clear()
            self._last_brightness_ref_tag = None
            self._pending_ref_tag = None
            self._pending_ref_count = 0
            if (
                hasattr(self, "ref_mode_combo")
                and self._has_multi_vowel_calibration(self.baselines)
                and self.ref_mode_combo.currentText() == "Ref: Speaking"
            ):
                self.ref_mode_combo.blockSignals(True)
                self.ref_mode_combo.setCurrentText("Ref: Auto (Vowel-Aware)")
                self.ref_mode_combo.blockSignals(False)
                self.settings["brightness_ref_mode"] = "Ref: Auto (Vowel-Aware)"
            self._refresh_baseline_marker()
            self._update_2d_plot()
            self._update_brightness_subtitle()
            self._set_brightness_readout(self._baseline_status_text())
            self._set_weight_readout(self._weight_status_text())
            self._refresh_brightness_compatibility_warning()
            if hasattr(self, "drills_tab_widget"):
                self.drills_tab_widget.sync_baselines(self.baselines)
            self._rebuild_plots()
        self._save_settings()

    def _on_ref_mode_changed(self):
        if hasattr(self, "ref_mode_combo"):
            self.settings["brightness_ref_mode"] = self.ref_mode_combo.currentText()
        self.res_shift_smooth.clear()
        self.brightness_pct_smooth.clear()
        self.resonance_smoother.reset()
        self._last_brightness_ref_tag = None
        self._pending_ref_tag = None
        self._pending_ref_count = 0
        self.weight_shift_smooth.clear()
        self._refresh_baseline_marker()
        self.canvas.draw_idle()
        self._save_settings()

    def _get_audio_devices(self):
        devices = []
        if self.p is None:
            return devices
        for index in range(self.p.get_device_count()):
            info = self.p.get_device_info_by_index(index)
            host_api_name = ""
            try:
                host_api_name = str(
                    self.p.get_host_api_info_by_index(int(info.get("hostApi", 0))).get(
                        "name", ""
                    )
                )
            except (OSError, ValueError, TypeError):
                host_api_name = ""
            devices.append(
                {
                    "index": index,
                    "name": str(info.get("name", f"Device {index}")),
                    "host_api_name": host_api_name,
                    "input_channels": int(info.get("maxInputChannels", 0)),
                    "output_channels": int(info.get("maxOutputChannels", 0)),
                    "default_sample_rate_hz": int(info.get("defaultSampleRate", 0)),
                }
            )
        return devices

    def open_settings(self, checked=False, initial_tab=0):
        try:
            audio_devices = self._get_audio_devices()
        except Exception as exc:
            self.recent_processing_errors.append(f"Audio device enumeration: {exc}")
            QMessageBox.warning(
                self, "Audio Devices", f"Could not enumerate audio devices:\n{exc}"
            )
            audio_devices = []

        dlg = SettingsDialog(
            self.settings,
            self,
            audio_devices=audio_devices,
            recent_errors=list(self.recent_processing_errors),
            initial_tab=initial_tab,
        )
        if dlg.exec_() == QDialog.Accepted:
            if getattr(dlg, "_restored_after_import", False):
                return
            old_input_device = self.settings.get("input_device_index")
            old_output_device = self.settings.get("output_device_index")
            self.settings = dlg.get_settings()
            self._sync_active_profile_from_settings()
            self._apply_target_profile_values(self.settings.get("active_target_profile"))
            self._handle_input_device_profile_change()
            self._normalize_diagram_opacity()
            self._apply_prompt_position()
            self._apply_theme()
            self._apply_background_image()
            self._apply_meter_theme()
            self._apply_window_geometry(apply_state=True)
            self.vad_rms_threshold = float(
                np.clip(self.settings["noise_gate_threshold"], 0.001, 0.05)
            )
            self.settings["noise_gate_threshold"] = self.vad_rms_threshold
            self.noise_gate_slider.setValue(
                int(round(self.vad_rms_threshold * 1000))
            )
            self.input_level_meter.set_gate_threshold(self.vad_rms_threshold)
            if self.settings.get("pitch_pipe_hz") is None:
                self._sync_pitch_pipe_to_target_midpoint(save=False)
            self._save_settings()

            new_output_device = self.settings.get("output_device_index")
            new_input_device = self.settings.get("input_device_index")
            if new_output_device != old_output_device:
                self.stop_playback()
            if new_input_device != old_input_device and self.recording:
                self._cancel_echo_playback()
                self.stop_recording()
                self.recording = False
                if self.start_recording():
                    self.recording = True
                    self.record_button.setText("Stop Recording")
                    if self.echo_practice_enabled:
                        self._set_echo_state(
                            ECHO_STATE_PAUSED_PIPE
                            if self._is_pitch_pipe_active()
                            else ECHO_STATE_LISTENING
                        )
                else:
                    self.record_button.setText("Start Recording")
                    if self.echo_practice_enabled:
                        self._set_echo_state(ECHO_STATE_IDLE)

            self.resonance_meter.set_range(self.settings["resonance_range"])
            self.weight_meter.set_range(self.settings["weight_range"])
            self.melody_meter.set_range(self.settings["melody_max"])
            self._apply_meter_targets()
            self.meter_widget.setVisible(self.settings["show_meter"])
            self.weight_meter_widget.setVisible(self.settings["show_weight_meter"])
            self.melody_meter_widget.setVisible(self.settings["show_melody_meter"])
            self.res_shift_smooth = deque(
                self.res_shift_smooth, maxlen=self.settings["resonance_smoothing"]
            )
            b_smooth = max(
                1,
                int(
                    self.settings.get(
                        "brightness_smoothing", DEFAULT_SETTINGS["brightness_smoothing"]
                    )
                ),
            )
            self.brightness_hz_smooth = deque(self.brightness_hz_smooth, maxlen=b_smooth)
            self.brightness_pct_smooth = deque(self.brightness_pct_smooth, maxlen=b_smooth)
            self.resonance_smoother.set_median_window(max(5, min(7, b_smooth)))
            self._update_brightness_subtitle()
            b_mode_idx = self.brightness_mode_combo.findData(
                self.settings.get("brightness_mode", BRIGHTNESS_MODE_VOICED)
            )
            self.brightness_mode_combo.blockSignals(True)
            self.brightness_mode_combo.setCurrentIndex(max(0, b_mode_idx))
            self.brightness_mode_combo.blockSignals(False)
            self.brightness_diagnostics_checkbox.setChecked(
                bool(self.settings.get("show_brightness_diagnostics", False))
            )
            self.brightness_diagnostics_label.setVisible(
                bool(self.settings.get("show_brightness_diagnostics", False))
            )
            self._refresh_brightness_compatibility_warning()
            self.weight_shift_smooth = deque(
                self.weight_shift_smooth, maxlen=self.settings["resonance_smoothing"]
            )
            self._apply_history_settings()
            self._rebuild_plots()
            self._on_recording_selected(self.recordings_list.currentItem(), None)
            self.refresh_trends()
            self._update_advanced_tab_visibility()
            self._refresh_target_profile_controls()
            if hasattr(self, "drills_tab_widget"):
                self.drills_tab_widget.sync_settings(self.settings)
        else:
            self.settings["settings_dialog_width"] = dlg.width()
            self.settings["settings_dialog_height"] = dlg.height()
            self._save_settings()

    def create_connections(self):
        self.record_button.clicked.connect(self.toggle_recording)
        self.baseline_profile_combo.currentIndexChanged.connect(
            self._on_baseline_profile_changed
        )
        self.calibrate_new_mic_profile_button.clicked.connect(
            self._calibrate_new_profile_for_current_mic
        )
        self.toolbar_target_profile_combo.currentTextChanged.connect(
            self._on_active_target_profile_changed
        )
        self.capture_mode_combo.currentIndexChanged.connect(self._on_capture_mode_changed)
        self.replay_last_button.clicked.connect(self.replay_last_clip)
        self.dont_save_checkbox.toggled.connect(self._update_save_mode)
        self.echo_practice_checkbox.toggled.connect(self._on_echo_practice_toggled)
        self.drills_tab_widget.start_stop_requested.connect(self.toggle_recording)
        self.drills_tab_widget.open_calibration_requested.connect(self.open_calibration_wizard)
        self.pitch_pipe_button.clicked.connect(self.play_pitch_pipe)
        self.pitch_pipe_options_button.clicked.connect(self._toggle_pitch_pipe_popup)
        self.pitch_pipe_popup.frequency_changed.connect(self._on_pitch_pipe_frequency_changed)
        self.pitch_pipe_popup.mode_changed.connect(self._on_pitch_pipe_mode_changed)
        self.pitch_pipe_popup.timbre_changed.connect(self._on_pitch_pipe_timbre_changed)
        self.pitch_pipe_popup.glide_toggled.connect(self._on_pitch_pipe_glide_toggled)
        self.pitch_pipe_popup.play_requested.connect(self.play_pitch_pipe)
        self.pitch_pipe_popup.hold_started.connect(self._start_pitch_pipe_hold)
        self.pitch_pipe_popup.hold_stopped.connect(self._stop_pitch_pipe)
        self.pitch_pipe_popup.glide_preview_requested.connect(self.play_pitch_pipe_glide_preview)
        self.pitch_pipe_popup.target_midpoint_requested.connect(
            lambda: self._sync_pitch_pipe_to_target_midpoint(save=True)
        )
        self.pitch_pipe_popup.escape_pressed.connect(self.stop_playback)
        self.noise_gate_slider.valueChanged.connect(self._on_noise_gate_changed)
        self.reading_prompt_toggle.toggled.connect(self._toggle_reading_prompts)
        self.reading_prompt_combo.currentIndexChanged.connect(
            self._select_reading_prompt
        )
        self.reading_prompt_text.textChanged.connect(self._on_reading_prompt_text_changed)
        self.prompt_add_button.clicked.connect(self._add_custom_prompt)
        self.prompt_edit_button.clicked.connect(self._edit_custom_prompt)
        self.prompt_delete_button.clicked.connect(self._delete_custom_prompt)
        self.prompt_clear_button.clicked.connect(self._clear_reading_prompt_slot)
        self.calibrate_button.clicked.connect(self.open_calibration_wizard)
        self.ref_mode_combo.currentIndexChanged.connect(self._on_ref_mode_changed)
        self.resonance_metric_combo.currentIndexChanged.connect(self._on_resonance_metric_changed)
        self.brightness_mode_combo.currentIndexChanged.connect(self._on_brightness_mode_changed)
        self.brightness_graph_scale_combo.currentIndexChanged.connect(
            self._on_brightness_graph_scale_changed
        )
        self.brightness_diagnostics_checkbox.toggled.connect(
            self._on_brightness_diagnostics_toggled
        )
        self.brightness_check_button.clicked.connect(self._open_brightness_comparison_tab)

        self.rec_play_button.clicked.connect(self.play_selected_recording)
        self.rec_stop_button.clicked.connect(self.stop_playback)
        self.rec_speed_button.toggled.connect(self._on_playback_speed_toggled)
        self.rec_loop_checkbox.toggled.connect(self._on_loop_region_toggled)
        self.rec_clear_region_button.clicked.connect(self.clear_loop_region)
        self.rec_delete_button.clicked.connect(self.delete_selected_recording)
        self.rec_refresh_button.clicked.connect(self.refresh_recordings_list)
        self.save_notes_button.clicked.connect(self._save_selected_notes)
        self.favorite_checkbox.toggled.connect(self._save_favorite)
        self.exclude_trends_checkbox.toggled.connect(self._save_exclude_from_trends)
        for tag_cb in self.preset_tag_checkboxes.values():
            tag_cb.toggled.connect(self._on_preset_tag_toggled)
        self.clip_tags_apply_button.clicked.connect(self._save_clip_tags_from_input)
        self.derive_profile_button.clicked.connect(self._open_derive_target_profile_dialog)
        self.import_audio_button.clicked.connect(self._open_import_audio_dialog)
        self.trim_clip_button.clicked.connect(self._open_trim_clip_dialog)
        self.batch_reanalyze_button.clicked.connect(self._start_batch_reanalyze)
        self.batch_export_csv_button.clicked.connect(self._batch_export_summary_csv)
        self.library_cancel_button.clicked.connect(self._cancel_library_worker)
        self.rec_search_edit.textChanged.connect(lambda _: self._apply_recordings_filter())
        self.rec_fav_filter_checkbox.toggled.connect(lambda _: self._apply_recordings_filter())
        self.rec_source_filter_combo.currentIndexChanged.connect(lambda _: self._apply_recordings_filter())
        self.rec_date_filter_combo.currentIndexChanged.connect(lambda _: self._apply_recordings_filter())
        self.recordings_list.itemSelectionChanged.connect(self._on_recordings_selection_changed)
        self.rec_canvas.mpl_connect("button_press_event", lambda ev: self._on_plot_mouse_press(ev, "rec"))
        self.rec_canvas.mpl_connect("motion_notify_event", lambda ev: self._on_plot_mouse_move(ev, "rec"))
        self.rec_canvas.mpl_connect("button_release_event", lambda ev: self._on_plot_mouse_release(ev, "rec"))
        self.formant_track_canvas.mpl_connect("button_press_event", lambda ev: self._on_plot_mouse_press(ev, "formant"))
        self.formant_track_canvas.mpl_connect("motion_notify_event", lambda ev: self._on_plot_mouse_move(ev, "formant"))
        self.formant_track_canvas.mpl_connect("button_release_event", lambda ev: self._on_plot_mouse_release(ev, "formant"))
        self.ab_set_a_button.clicked.connect(lambda: self._set_ab_clip("A"))
        self.ab_set_b_button.clicked.connect(lambda: self._set_ab_clip("B"))
        self.ab_compare_button.clicked.connect(self.play_ab_compare)
        self.export_csv_button.clicked.connect(lambda: self._export_selected("csv"))
        self.export_json_button.clicked.connect(lambda: self._export_selected("json"))
        self.recordings_list.itemDoubleClicked.connect(lambda _: self.play_selected_recording())
        self.recordings_list.currentItemChanged.connect(self._on_recording_selected)
        self.reanalyze_button.clicked.connect(self._reanalyze_selected_recording)
        self.formant_track_combo.currentIndexChanged.connect(
            lambda _: self._plot_selected_formant_analysis()
        )
        for checkbox in (
            self.show_raw_formant_checkbox, self.show_smoothed_formant_checkbox,
            self.show_bandwidth_checkbox, self.show_reliability_checkbox,
            self.show_vowel_boundaries_checkbox, self.show_voicing_regions_checkbox,
        ):
            checkbox.toggled.connect(self._plot_selected_formant_analysis)
        self.segmentation_list.currentRowChanged.connect(self._on_vowel_segment_selected)
        self.comparison_metric_combo.currentIndexChanged.connect(
            lambda _: self._plot_advanced_comparison()
        )
        self.alignment_mode_combo.currentIndexChanged.connect(
            lambda _: self._plot_advanced_comparison()
        )
        self.auto_align_button.clicked.connect(self._start_automatic_alignment)
        self.aligned_play_button.clicked.connect(self._start_aligned_playback)
        self.add_anchor_button.clicked.connect(self._add_manual_alignment_anchor)
        self.remove_anchor_button.clicked.connect(self._remove_manual_alignment_anchor)
        self.anchor_list.currentRowChanged.connect(self._select_alignment_anchor)
        self.active_profile_combo.currentTextChanged.connect(
            self._on_active_target_profile_changed
        )
        self.manage_profiles_button.clicked.connect(self.open_target_profiles)
        self.repeatability_refresh_button.clicked.connect(self.refresh_repeatability)
        self.repeatability_session_combo.currentIndexChanged.connect(
            lambda _: self.refresh_repeatability()
        )
        self.coupling_scope_combo.currentIndexChanged.connect(
            lambda _: self._plot_coupling()
        )
        self.coupling_include_excluded_checkbox.toggled.connect(
            lambda _: self._plot_coupling()
        )

    def _toggle_reading_prompts(self, expanded):
        self.reading_prompt_panel.setVisible(expanded)
        self.reading_prompt_toggle.setArrowType(
            Qt.DownArrow if expanded else Qt.RightArrow
        )

    def _on_noise_gate_changed(self, value):
        self.vad_rms_threshold = value / 1000.0
        self.settings["noise_gate_threshold"] = self.vad_rms_threshold
        self._update_noise_gate_label(value)
        self.input_level_meter.set_gate_threshold(self.vad_rms_threshold)
        self.noise_gate_save_timer.start()

    def _update_noise_gate_label(self, value):
        threshold = value / 1000.0
        level_dbfs = 20.0 * np.log10(threshold)
        self.noise_gate_value_label.setText(
            f"{threshold:.3f} RMS ({level_dbfs:.0f} dBFS)"
        )

    def _rebuild_reading_prompt_combo(self, select_key=None):
        target_key = select_key or self._active_reading_prompt or "everyday_keys"
        self._updating_reading_prompt_ui = True
        try:
            self.reading_prompt_combo.blockSignals(True)
            self.reading_prompt_combo.clear()
            for key, title, default_text in READING_PROMPTS:
                self.reading_prompt_combo.addItem(title, key)
            for entry in self.reading_prompts_store.get("custom_prompts", []):
                self.reading_prompt_combo.addItem(entry["title"], entry["id"])

            idx = self.reading_prompt_combo.findData(target_key)
            if idx < 0:
                idx = 0
            self.reading_prompt_combo.setCurrentIndex(idx)
            self.reading_prompt_combo.blockSignals(False)

            active_key = self.reading_prompt_combo.currentData()
            self._active_reading_prompt = active_key
            self.reading_prompts_store["active_key"] = active_key
            self.reading_prompt_text.setPlainText(self._get_reading_prompt_text(active_key))
            self._update_reading_prompt_controls(active_key)
        finally:
            self._updating_reading_prompt_ui = False

    def _get_reading_prompt_text(self, key):
        for builtin_key, _, default_text in READING_PROMPTS:
            if builtin_key == key:
                if key in PERSISTED_SLOT_KEYS:
                    return self.reading_prompts_store["slots"].get(key, "")
                return default_text
        for entry in self.reading_prompts_store.get("custom_prompts", []):
            if entry.get("id") == key:
                return entry.get("text", "")
        return ""

    def _set_reading_prompt_text_in_store(self, key, text):
        if key in PERSISTED_SLOT_KEYS:
            self.reading_prompts_store["slots"][key] = str(text)
            return True
        for entry in self.reading_prompts_store.get("custom_prompts", []):
            if entry.get("id") == key:
                entry["text"] = str(text)
                return True
        return False

    def _update_reading_prompt_controls(self, key):
        is_readonly = key in BUILTIN_READONLY_PROMPT_KEYS
        is_slot = key in PERSISTED_SLOT_KEYS
        is_custom = not is_readonly and not is_slot and key is not None
        self.reading_prompt_text.setReadOnly(is_readonly)
        self.prompt_edit_button.setEnabled(is_custom)
        self.prompt_delete_button.setEnabled(is_custom)
        self.prompt_clear_button.setEnabled(is_slot)

    def _persist_reading_prompts(self):
        if self.reading_prompts_save_timer.isActive():
            self.reading_prompts_save_timer.stop()
        if self._active_reading_prompt is not None:
            self._set_reading_prompt_text_in_store(
                self._active_reading_prompt, self.reading_prompt_text.toPlainText()
            )
            self.reading_prompts_store["active_key"] = self._active_reading_prompt
        try:
            save_reading_prompts(self.reading_prompts_path, self.reading_prompts_store)
        except OSError as exc:
            self.recent_processing_errors.append(f"Reading prompts save: {exc}")

    def _on_reading_prompt_text_changed(self):
        if self._updating_reading_prompt_ui:
            return
        if self._active_reading_prompt in BUILTIN_READONLY_PROMPT_KEYS:
            return
        self._set_reading_prompt_text_in_store(
            self._active_reading_prompt, self.reading_prompt_text.toPlainText()
        )
        self.reading_prompts_save_timer.start()

    def _select_reading_prompt(self, index):
        if self._updating_reading_prompt_ui:
            return
        if (
            self._active_reading_prompt is not None
            and self._active_reading_prompt not in BUILTIN_READONLY_PROMPT_KEYS
        ):
            self._set_reading_prompt_text_in_store(
                self._active_reading_prompt, self.reading_prompt_text.toPlainText()
            )
        key = self.reading_prompt_combo.itemData(index)
        self._active_reading_prompt = key
        self.reading_prompts_store["active_key"] = key
        self._updating_reading_prompt_ui = True
        try:
            self.reading_prompt_text.setPlainText(self._get_reading_prompt_text(key))
            self._update_reading_prompt_controls(key)
        finally:
            self._updating_reading_prompt_ui = False
        self._persist_reading_prompts()

    def _add_custom_prompt(self):
        dlg = CustomPromptDialog(
            title="", body="", window_title="Add Custom Reading Prompt", parent=self
        )
        if dlg.exec_() != QDialog.Accepted:
            return
        title, body = dlg.get_prompt()
        prompt_id = f"custom_{uuid.uuid4().hex[:10]}"
        self.reading_prompts_store["custom_prompts"].append(
            {"id": prompt_id, "title": title, "text": body}
        )
        self._rebuild_reading_prompt_combo(select_key=prompt_id)
        self._persist_reading_prompts()

    def _edit_custom_prompt(self):
        key = self._active_reading_prompt
        entry = next(
            (item for item in self.reading_prompts_store.get("custom_prompts", []) if item.get("id") == key),
            None,
        )
        if entry is None:
            return
        dlg = CustomPromptDialog(
            title=entry.get("title", ""),
            body=self.reading_prompt_text.toPlainText(),
            window_title="Edit Custom Reading Prompt",
            parent=self,
        )
        if dlg.exec_() != QDialog.Accepted:
            return
        title, body = dlg.get_prompt()
        entry["title"] = title
        entry["text"] = body
        self._rebuild_reading_prompt_combo(select_key=key)
        self._persist_reading_prompts()

    def _delete_custom_prompt(self):
        key = self._active_reading_prompt
        entry = next(
            (item for item in self.reading_prompts_store.get("custom_prompts", []) if item.get("id") == key),
            None,
        )
        if entry is None:
            return
        answer = QMessageBox.question(
            self,
            "Delete Custom Prompt",
            f"Delete custom reading prompt \"{entry.get('title', 'Untitled')}\"?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self.reading_prompts_store["custom_prompts"] = [
            item
            for item in self.reading_prompts_store.get("custom_prompts", [])
            if item.get("id") != key
        ]
        self._rebuild_reading_prompt_combo(select_key="everyday_keys")
        self._persist_reading_prompts()

    def _clear_reading_prompt_slot(self):
        key = self._active_reading_prompt
        if key not in PERSISTED_SLOT_KEYS:
            return
        self._updating_reading_prompt_ui = True
        try:
            self.reading_prompts_store["slots"][key] = ""
            self.reading_prompt_text.clear()
        finally:
            self._updating_reading_prompt_ui = False
        self._persist_reading_prompts()

    def _on_capture_mode_changed(self):
        mode = self.capture_mode_combo.currentData()
        if mode not in ("vad", "manual"):
            return
        self.capture_mode = mode
        self.settings["capture_mode"] = mode
        self._save_settings()
        if not self.recording:
            self.manual_record_timer_label.setVisible(False)

    def _update_manual_record_timer_label(self):
        if self.capture_mode != "manual" or not self.recording:
            self.manual_record_timer_label.setVisible(False)
            return
        max_s = max(15, int(self.settings.get("manual_record_max_seconds", 60)))
        elapsed_s = self._manual_record_samples / float(max(1, self.sample_rate))
        self.manual_record_timer_label.setText(f"REC {elapsed_s:04.1f}s / {max_s}s")
        self.manual_record_timer_label.setVisible(True)

    def toggle_recording(self):
        if not self.recording:
            self.stop_playback(stop_pitch_pipe=False)
            if self.start_recording():
                self.record_button.setText("Stop Recording")
                self.recording = True
                self.drills_tab_widget.set_recording_active(True)
                self._update_manual_record_timer_label()
                if self.echo_practice_enabled and self.capture_mode == "vad":
                    self._set_echo_state(
                        ECHO_STATE_PAUSED_PIPE
                        if self._is_pitch_pipe_active()
                        else ECHO_STATE_LISTENING
                    )
        else:
            self._cancel_echo_playback()
            self.record_button.setText("Start Recording")
            self.recording = False
            self.drills_tab_widget.set_recording_active(False)
            self.stop_recording()
            self.manual_record_timer_label.setVisible(False)
            self._set_echo_state(ECHO_STATE_IDLE)

    def _reset_vad(self):
        self.vad_pre_roll.clear()
        self.in_speech = False
        self.speech_chunks = []
        self.speech_samples = 0
        self.silence_samples = 0

    def _apply_sample_rate_change(self, sample_rate):
        sample_rate = int(sample_rate)
        if sample_rate <= 0 or sample_rate == self.sample_rate:
            return
        self.sample_rate = sample_rate
        self.max_segment_samples = self.sample_rate * 10
        self.min_segment_samples = int(self.sample_rate * 0.4)
        self.silence_end_samples = int(self.sample_rate * 0.7)
        self.tail_keep_samples = int(self.sample_rate * 0.15)
        pre_roll_chunks = max(
            1, int(0.25 * self.sample_rate / self.chunk_size)
        )
        self.vad_pre_roll = deque(maxlen=pre_roll_chunks)
        self._reset_vad()
        self._apply_history_settings()
        if hasattr(self, "spec_ring_buffer"):
            self.spec_ring_buffer.reset()
        self._rebuild_plots()

    def _configure_input_sample_rate(self):
        if self.p is None:
            msg = self._pyaudio_init_error or "Audio subsystem (PyAudio) is unavailable."
            self.recent_processing_errors.append(f"Microphone device configuration: {msg}")
            QMessageBox.warning(
                self,
                "Microphone Error",
                chromebook_microphone_help(f"Could not initialize audio input:\n{msg}"),
            )
            return False
        device_index = self.settings.get("input_device_index")
        try:
            _, device_info = resolve_input_device(self.p, device_index)
            if int(device_info.get("maxInputChannels", 0)) <= 0:
                raise ValueError("Selected audio device has no input channels.")
            sample_rate = int(device_info.get("defaultSampleRate", self.sample_rate))
            if sample_rate <= 0:
                raise ValueError("Selected audio device has an invalid sample rate.")
        except Exception as exc:
            self.recent_processing_errors.append(
                f"Microphone device configuration: {exc}"
            )
            QMessageBox.warning(
                self,
                "Microphone Error",
                chromebook_microphone_help(f"Could not use the selected input device:\n{exc}"),
            )
            return False

        self._apply_sample_rate_change(sample_rate)
        return True

    def _update_formant_lines(self, f1, f2, f3, update_display=True):
        self.f1_history.append(f1)
        self.f2_history.append(f2)
        self.f3_history.append(f3)

        self.live_plots.update_formants(
            self.pitch_times, self.f1_history, self.f2_history, self.f3_history
        )

        if update_display and HAS_PARSELMOUTH:
            s1 = f"{f1:.0f}" if np.isfinite(f1) else "--"
            s2 = f"{f2:.0f}" if np.isfinite(f2) else "--"
            s3 = f"{f3:.0f}" if np.isfinite(f3) else "--"
            txt = f"F1: {s1} | F2: {s2} | F3: {s3} Hz"
            if self.formant_display.text() != txt:
                self.formant_display.setText(txt)

    def _count_pitch_contours(self, semitones, min_excursion=1.0):
        """Count distinct rising and falling pitch movements (>= min_excursion st)."""
        if len(semitones) < 4:
            return 0, 0
        kernel = np.ones(3, dtype=np.float32) / 3.0
        smooth = np.convolve(semitones, kernel, mode="valid")

        rising = 0
        falling = 0
        direction = 0
        anchor = float(smooth[0])
        extreme = anchor

        for val in smooth[1:]:
            v = float(val)
            if direction == 0:
                if v - anchor >= min_excursion:
                    direction = 1
                    extreme = v
                    rising += 1
                elif anchor - v >= min_excursion:
                    direction = -1
                    extreme = v
                    falling += 1
            elif direction == 1:
                if v > extreme:
                    extreme = v
                elif extreme - v >= min_excursion:
                    direction = -1
                    extreme = v
                    falling += 1
            else:
                if v < extreme:
                    extreme = v
                elif v - extreme >= min_excursion:
                    direction = 1
                    extreme = v
                    rising += 1

        return rising, falling

    def _analyze_clip(self, samples, sample_rate=None, settings=None, baselines=None):
        """Compute summary statistics, vowel-aware resonance/weight, formants, and pitch contour."""
        sample_rate = self.sample_rate if sample_rate is None else sample_rate
        settings = self.settings if settings is None else settings
        baselines = self.baselines if baselines is None else baselines
        y = samples.astype(np.float32) / 32768.0
        duration = float(len(y) / sample_rate)
        frame_len = max(512, int(round(sample_rate * float(settings.get("analysis_frame_ms", 46)) / 1000.0)))
        hop_len = max(128, int(round(sample_rate * float(settings.get("analysis_hop_ms", 12)) / 1000.0)))

        if len(y) < frame_len:
            return {"duration": round(duration, 2)}

        p_min = settings["pitch_min"]
        p_max = settings["pitch_max"]
        tp_min = settings["target_pitch_min"]
        tp_max = settings["target_pitch_max"]
        tr_min = settings["target_res_min"]
        tr_max = settings["target_res_max"]
        active_profile = next(
            (
                profile for profile in settings.get("target_profiles", [])
                if profile.get("name") == settings.get("active_target_profile")
            ),
            {},
        )
        profile_ranges = {
            key: active_profile.get(key)
            for key in (
                "pitch", "resonance", "weight", "hnr", "cpp",
                "consistency", "target_percentage",
            )
        }

        track_data = analyze_speech(
            y,
            sample_rate,
            baselines=baselines,
            pitch_min=p_min,
            pitch_max=p_max,
            formant_ceiling=settings["formant_ceiling"],
            frame_length=frame_len,
            hop_length=hop_len,
            smoothing_frames=settings.get("formant_smoothing_frames", 3),
            minimum_formant_reliability=settings.get("minimum_formant_reliability", 0.35),
            speech_rms_threshold=settings.get("noise_gate_threshold", 0.012),
            formant_time_step=settings.get("formant_time_step_ms", 20) / 1000.0,
            formant_window_length=settings.get("formant_window_ms", 25) / 1000.0,
            formant_pre_emphasis=settings.get("formant_pre_emphasis_hz", 50),
            formant_count=settings.get("formant_count", 5),
        )
        rms_frames = np.asarray(track_data["rms"], dtype=np.float64)
        f0_frames = np.asarray([
            np.nan if value is None else value for value in track_data["pitch_hz"]
        ], dtype=np.float64)
        f1_frames = np.asarray([
            np.nan if value is None else value for value in track_data["raw"]["f1"]
        ], dtype=np.float64)
        f2_frames = np.asarray([
            np.nan if value is None else value for value in track_data["raw"]["f2"]
        ], dtype=np.float64)
        f3_frames = np.asarray([
            np.nan if value is None else value for value in track_data["raw"]["f3"]
        ], dtype=np.float64)
        b1_frames = np.asarray([
            np.nan if value is None else value for value in track_data["bandwidth_hz"]["f1"]
        ], dtype=np.float64)
        b2_frames = np.asarray([
            np.nan if value is None else value for value in track_data["bandwidth_hz"]["f2"]
        ], dtype=np.float64)
        b3_frames = np.asarray([
            np.nan if value is None else value for value in track_data["bandwidth_hz"]["f3"]
        ], dtype=np.float64)
        smoothed_formants = {
            name: np.asarray([np.nan if value is None else value for value in series], dtype=np.float64)
            for name, series in track_data["smoothed"].items()
        }
        hnr_frames = track_data.get("hnr_db", [None] * len(rms_frames))
        loudness_frames = track_data.get(
            "loudness_dbfs",
            [20.0 * np.log10(max(float(level), 1e-6)) for level in rms_frames],
        )

        fmin_hz = float(settings.get("brightness_min_hz", DEFAULT_BRIGHTNESS_MIN_HZ))
        fmax_hz = float(settings.get("brightness_max_hz", DEFAULT_BRIGHTNESS_MAX_HZ))
        noise_gate = float(settings.get("noise_gate_threshold", 0.012))
        brightness_mode = str(settings.get("brightness_mode", BRIGHTNESS_MODE_VOICED))
        if brightness_mode not in (BRIGHTNESS_MODE_VOICED, BRIGHTNESS_MODE_WHOLE_SPEECH):
            brightness_mode = BRIGHTNESS_MODE_VOICED
        noise_floor_dbfs = track_data.get("noise_floor_dbfs")

        voiced_times = []
        voiced_pitches = []
        contour_times = []
        contour_pitches = []
        res_shifts = []
        weight_shifts = []
        cpp_vals = []
        h1_h2_vals = []
        hnr_vals = []
        f1_vals, f2_vals, f3_vals = [], [], []
        b_voiced_vals = []
        b_whole_vals = []
        b_rel_auto_vals = []
        b_rel_spk_vals = []
        b_delta_vals = []
        b_hilo_vals = []
        b_slope_vals = []
        b_hiharm_vals = []
        b_vowel_counts = {}
        b_clipped_count = 0
        measurement_brightness_voiced = [None] * len(rms_frames)
        measurement_brightness_whole = [None] * len(rms_frames)
        measurement_brightness_rel = [None] * len(rms_frames)
        measurement_brightness_spk_rel = [None] * len(rms_frames)
        measurement_brightness_delta_hz = [None] * len(rms_frames)
        measurement_brightness_quality = [0.0] * len(rms_frames)
        measurement_brightness_valid = [False] * len(rms_frames)
        measurement_brightness_clipped = [False] * len(rms_frames)
        measurement_hilo_db = [None] * len(rms_frames)
        measurement_slope = [None] * len(rms_frames)
        measurement_hiharm = [None] * len(rms_frames)
        measurement_resonance = [None] * len(rms_frames)
        measurement_weight = [None] * len(rms_frames)
        measurement_cpp = [None] * len(rms_frames)
        measurement_h12 = [None] * len(rms_frames)
        measurement_h12_star = [None] * len(rms_frames)
        measurement_h12_star_valid = [False] * len(rms_frames)
        measurement_pitch_reliability = [0.0] * len(rms_frames)
        measurement_validity = [False] * len(rms_frames)
        target_zone = [None] * len(rms_frames)
        target_zones = {
            key: [None] * len(rms_frames)
            for key in ("pitch", "resonance", "weight", "hnr", "cpp", "consistency")
        }

        def in_profile_range(key, value):
            bounds = profile_ranges.get(key)
            if (
                not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or value is None or not np.isfinite(value)
            ):
                return None
            return bool(float(bounds[0]) <= float(value) <= float(bounds[1]))
        target_hits = 0
        target_total = 0

        n_frames = min(len(rms_frames), len(f0_frames))
        for i in range(n_frames):
            t_sec = float(track_data["times_s"][i])
            contour_times.append(round(t_sec, 3))

            f1, f2, f3 = f1_frames[i], f2_frames[i], f3_frames[i]
            b1, b2, b3 = b1_frames[i], b2_frames[i], b3_frames[i]
            formant_validity = track_data.get("valid_by_formant", {})
            f1_ok = bool(formant_validity.get("f1", track_data["valid"])[i])
            f2_ok = bool(formant_validity.get("f2", track_data["valid"])[i])
            f3_ok = bool(formant_validity.get("f3", track_data["valid"])[i])
            formant_ok = bool(track_data["valid"][i])
            start = i * hop_len
            frame = y[start : start + frame_len]

            pitch = None
            hnr_db = hnr_frames[i]
            loudness_dbfs = loudness_frames[i]
            voiced_flag = bool(track_data["voiced"][i])
            active_flag = bool(track_data["speech_active"][i])
            if voiced_flag and np.isfinite(f0_frames[i]) and f0_frames[i] > 0:
                pitch = float(f0_frames[i])
                contour_pitches.append(round(pitch, 1))
            else:
                contour_pitches.append(None)

            if len(frame) < frame_len:
                continue

            f_prof = (f1, b1, f2, b2, f3, b3) if formant_ok else None
            vb = compute_frame_brightness(
                frame, sample_rate, fmin_hz=fmin_hz, fmax_hz=fmax_hz,
                noise_gate_rms=noise_gate, pitch_hz=pitch, hnr_db=hnr_db,
                voiced=voiced_flag, speech_active=active_flag,
                mode=BRIGHTNESS_MODE_VOICED, noise_floor_dbfs=noise_floor_dbfs,
                formant_profile=f_prof,
            )
            wb = compute_frame_brightness(
                frame, sample_rate, fmin_hz=fmin_hz, fmax_hz=fmax_hz,
                noise_gate_rms=noise_gate, pitch_hz=pitch, hnr_db=hnr_db,
                voiced=voiced_flag, speech_active=active_flag,
                mode=BRIGHTNESS_MODE_WHOLE_SPEECH, noise_floor_dbfs=noise_floor_dbfs,
                formant_profile=f_prof,
            )
            if vb["clipped"]:
                b_clipped_count += 1
            measurement_brightness_clipped[i] = bool(vb["clipped"])
            if vb["valid"]:
                measurement_brightness_voiced[i] = round(vb["centroid_hz"], 1)
                b_voiced_vals.append(vb["centroid_hz"])
            if wb["valid"]:
                measurement_brightness_whole[i] = round(wb["centroid_hz"], 1)
                b_whole_vals.append(wb["centroid_hz"])

            active_b = vb if brightness_mode == BRIGHTNESS_MODE_VOICED else wb
            measurement_brightness_valid[i] = bool(active_b["valid"])
            measurement_brightness_quality[i] = float(active_b["quality"])
            if active_b["valid"]:
                measurement_hilo_db[i] = active_b["high_low_ratio_db"]
                measurement_slope[i] = active_b["spectral_slope_db_per_khz"]
                measurement_hiharm[i] = active_b["high_freq_harmonic_ratio"]
                if active_b["high_low_ratio_db"] is not None:
                    b_hilo_vals.append(active_b["high_low_ratio_db"])
                if active_b["spectral_slope_db_per_khz"] is not None:
                    b_slope_vals.append(active_b["spectral_slope_db_per_khz"])
                if active_b["high_freq_harmonic_ratio"] is not None:
                    b_hiharm_vals.append(active_b["high_freq_harmonic_ratio"])

                auto_ref = resolve_brightness_reference(
                    "Ref: Auto (Vowel-Aware)",
                    baselines or {},
                    f1_hz=f1,
                    f2_hz=f2,
                    formant_valid=formant_ok,
                    analysis_mode=brightness_mode,
                )
                spk_ref = resolve_brightness_reference(
                    "Ref: Speaking",
                    baselines or {},
                    analysis_mode=brightness_mode,
                )
                if auto_ref["reference_hz"] is not None:
                    rel_auto = compute_relative_brightness(
                        active_b["centroid_hz"], auto_ref["reference_hz"]
                    )
                    measurement_brightness_rel[i] = rel_auto["relative_pct"]
                    measurement_brightness_delta_hz[i] = rel_auto["delta_hz"]
                    if rel_auto["relative_pct"] is not None:
                        b_rel_auto_vals.append(rel_auto["relative_pct"])
                        b_delta_vals.append(rel_auto["delta_hz"])
                        b_vowel_counts[auto_ref["tag"]] = b_vowel_counts.get(auto_ref["tag"], 0) + 1
                if spk_ref["reference_hz"] is not None:
                    rel_spk = compute_relative_brightness(
                        active_b["centroid_hz"], spk_ref["reference_hz"]
                    )
                    measurement_brightness_spk_rel[i] = rel_spk["relative_pct"]
                    if rel_spk["relative_pct"] is not None:
                        b_rel_spk_vals.append(rel_spk["relative_pct"])
                    if measurement_brightness_delta_hz[i] is None and rel_spk["delta_hz"] is not None:
                        measurement_brightness_delta_hz[i] = rel_spk["delta_hz"]

            if not voiced_flag or pitch is None:
                continue

            _, weight_db, h1_h2_db, cpp_db = compute_voice_metrics(
                frame, pitch, sample_rate, fmin_hz=fmin_hz, fmax_hz=fmax_hz
            )
            periodicity = periodicity_from_hnr(hnr_db) if hnr_db is not None else None
            p_reliability, _ = pitch_reliability(
                pitch,
                periodicity=periodicity,
                rms_dbfs=loudness_dbfs,
                pitch_range=(p_min, p_max),
            )
            measurement_pitch_reliability[i] = p_reliability
            measurement_validity[i] = bool(
                p_reliability >= float(settings.get("minimum_pitch_reliability", 0.35))
            )
            if not measurement_validity[i]:
                continue
            voiced_times.append(t_sec)
            voiced_pitches.append(pitch)
            if f1_ok and np.isfinite(f1):
                f1_vals.append(float(f1))
            if f2_ok and np.isfinite(f2):
                f2_vals.append(float(f2))
            if f3_ok and np.isfinite(f3):
                f3_vals.append(float(f3))
            measurement_cpp[i] = cpp_db
            measurement_h12[i] = h1_h2_db
            if f_prof is not None:
                ch12 = compute_corrected_h1_h2(frame, pitch, sample_rate, f_prof)
                if ch12 is not None and np.isfinite(ch12):
                    measurement_h12_star[i] = round(float(ch12), 2)
                    measurement_h12_star_valid[i] = True
            if cpp_db is not None:
                cpp_vals.append(cpp_db)
            if h1_h2_db is not None:
                h1_h2_vals.append(h1_h2_db)
            if hnr_db is not None:
                hnr_vals.append(hnr_db)
            target_zones["hnr"][i] = in_profile_range("hnr", hnr_db)
            target_zones["cpp"][i] = in_profile_range("cpp", cpp_db)

            shift_pct = measurement_brightness_rel[i]
            if shift_pct is None:
                shift_pct = measurement_brightness_spk_rel[i]
            if shift_pct is not None:
                res_shifts.append(shift_pct)
            measurement_resonance[i] = shift_pct
            target_zones["resonance"][i] = in_profile_range("resonance", shift_pct)

            base_entry, _ = self._resolve_baseline(
                f1 if formant_ok else np.nan,
                f2 if formant_ok else np.nan,
                force_auto=True,
                baselines=baselines,
            )
            if base_entry is None and isinstance(baselines, dict):
                base_entry = baselines.get("speaking")
            if (
                measurement_validity[i]
                and weight_db is not None
                and base_entry is not None
                and base_entry.get("weight") is not None
            ):
                weight_shift = weight_db - float(base_entry["weight"])
                weight_shifts.append(weight_shift)
                measurement_weight[i] = weight_shift
            target_zones["weight"][i] = in_profile_range("weight", measurement_weight[i])

            target_zones["pitch"][i] = in_profile_range("pitch", pitch)
            active_pitch_range = profile_ranges.get("pitch") or (tp_min, tp_max)
            active_res_range = profile_ranges.get("resonance") or (tr_min, tr_max)
            in_pitch = active_pitch_range[0] <= pitch <= active_pitch_range[1]
            applicable_hits = []
            if profile_ranges.get("pitch") is not None:
                applicable_hits.append(target_zones["pitch"][i])
            if profile_ranges.get("resonance") is not None and shift_pct is not None:
                applicable_hits.append(
                    active_res_range[0] <= shift_pct <= active_res_range[1]
                )
            if applicable_hits:
                target_total += 1
                target_zone[i] = bool(all(applicable_hits))
                if target_zone[i]:
                    target_hits += 1
            elif not baselines and not any(
                profile_ranges.get(key) is not None for key in ("pitch", "resonance")
            ):
                target_zone[i] = bool(in_pitch)
                if target_zone[i]:
                    target_hits += 1
                target_total += 1

        stats = {
            "duration": round(duration, 2),
            "contour_times": contour_times,
            "contour_pitches": contour_pitches,
        }

        if voiced_pitches:
            vp = np.array(voiced_pitches, dtype=np.float32)
            vt = np.array(voiced_times, dtype=np.float32)
            med_p = float(np.median(vp))
            p10, p90 = np.percentile(vp, [10, 90])

            stats["avg_pitch"] = round(med_p, 1)
            stats["avg_note"] = librosa.hz_to_note(med_p)
            stats["pitch_p10"] = round(float(p10), 1)
            stats["pitch_p90"] = round(float(p90), 1)
            if p10 > 0:
                stats["pitch_range_st"] = round(float(12.0 * np.log2(p90 / p10)), 1)

            semitones = 12.0 * np.log2(vp / med_p)
            if len(vp) >= 3:
                stats["melody_st"] = round(float(np.std(semitones)), 2)

            rising_n, falling_n = self._count_pitch_contours(semitones)
            stats["rising_count"] = rising_n
            stats["falling_count"] = falling_n

            end_mask = vt >= (vt[-1] - 0.35)
            if np.sum(end_mask) >= 3:
                end_t = vt[end_mask]
                end_st = semitones[end_mask]
                if end_t[-1] - end_t[0] > 0.05:
                    slope = float(np.polyfit(end_t, end_st, 1)[0])
                    stats["final_slope_st_s"] = round(slope, 1)
                    if slope > 2.5:
                        stats["final_direction"] = "Rising"
                    elif slope < -2.5:
                        stats["final_direction"] = "Falling"
                    else:
                        stats["final_direction"] = "Flat"
                    stats["final_start_t"] = round(float(end_t[0]), 3)

        if f1_vals:
            stats["avg_f1"] = round(float(np.median(f1_vals)), 0)
        if f2_vals:
            stats["avg_f2"] = round(float(np.median(f2_vals)), 0)
        if f3_vals:
            stats["avg_f3"] = round(float(np.median(f3_vals)), 0)

        active_frame_total = max(1, int(sum(bool(x) for x in track_data["speech_active"])) or n_frames)
        if b_voiced_vals:
            vb_arr = np.asarray(b_voiced_vals, dtype=np.float64)
            vb_med = float(np.median(vb_arr))
            stats["brightness_voiced_median_hz"] = round(vb_med, 1)
            stats["brightness_voiced_mean_hz"] = round(float(np.mean(vb_arr)), 1)
            stats["brightness_voiced_mad_hz"] = round(float(np.median(np.abs(vb_arr - vb_med))), 1)
        if b_whole_vals:
            wb_arr = np.asarray(b_whole_vals, dtype=np.float64)
            wb_med = float(np.median(wb_arr))
            stats["brightness_whole_speech_median_hz"] = round(wb_med, 1)
            stats["brightness_whole_speech_mean_hz"] = round(float(np.mean(wb_arr)), 1)
            stats["brightness_whole_speech_mad_hz"] = round(float(np.median(np.abs(wb_arr - wb_med))), 1)

        if b_rel_auto_vals:
            r_arr = np.asarray(b_rel_auto_vals, dtype=np.float64)
            r_med = float(np.median(r_arr))
            stats["brightness_relative_median_pct"] = round(r_med, 1)
            stats["brightness_relative_mad_pct"] = round(float(np.median(np.abs(r_arr - r_med))), 1)
        if b_rel_spk_vals:
            stats["brightness_speaking_relative_median_pct"] = round(float(np.median(b_rel_spk_vals)), 1)
        if b_delta_vals:
            stats["brightness_delta_median_hz"] = round(float(np.median(b_delta_vals)), 1)

        if b_vowel_counts:
            stats["brightness_matched_vowel"] = max(
                b_vowel_counts.items(), key=lambda item: item[1]
            )[0]
            stats["brightness_vowel_counts"] = b_vowel_counts

        stats["brightness_voiced_valid_pct"] = round(100.0 * len(b_voiced_vals) / active_frame_total, 1)
        stats["brightness_whole_speech_valid_pct"] = round(100.0 * len(b_whole_vals) / active_frame_total, 1)
        stats["brightness_mode"] = brightness_mode
        stats["brightness_clipped_frames"] = int(b_clipped_count)
        stats["brightness_methodology"] = {
            "version": BRIGHTNESS_METHODOLOGY_VERSION,
            "fmin_hz": fmin_hz,
            "fmax_hz": fmax_hz,
            "effective_fmax_hz": min(fmax_hz, sample_rate * 0.475),
            "window": "hann",
            "weighting": "magnitude",
            "dc_removed": True,
            "pre_emphasis": False,
            "mode": brightness_mode,
        }
        stats["brightness_diagnostics"] = {
            "high_low_ratio_db": round(float(np.median(b_hilo_vals)), 2) if b_hilo_vals else None,
            "spectral_slope_db_per_khz": round(float(np.median(b_slope_vals)), 2) if b_slope_vals else None,
            "high_freq_harmonic_ratio": round(float(np.median(b_hiharm_vals)), 3) if b_hiharm_vals else None,
        }
        matched_tag = stats.get("brightness_matched_vowel")
        ref_key_for_pitch = {"/a/": "vowel_a", "/i/": "vowel_i", "/u/": "vowel_u"}.get(matched_tag, "speaking")
        ref_pitch_hz = (
            (baselines or {}).get(ref_key_for_pitch, {}).get("pitch")
            if isinstance(baselines, dict) else None
        )
        stats["brightness_pitch_comparability"] = check_pitch_comparability(
            stats.get("avg_pitch"), ref_pitch_hz, fmin_hz=fmin_hz
        )

        if b_rel_auto_vals:
            stats["avg_res_pct"] = stats["brightness_relative_median_pct"]
        elif b_rel_spk_vals:
            stats["avg_res_pct"] = stats["brightness_speaking_relative_median_pct"]
        elif res_shifts:
            stats["avg_res_pct"] = round(float(np.median(res_shifts)), 1)
        if weight_shifts:
            stats["avg_weight_db"] = round(float(np.mean(weight_shifts)), 1)
        if cpp_vals:
            stats["avg_cpp_db"] = round(float(np.mean(cpp_vals)), 1)
        if h1_h2_vals:
            stats["avg_h1_h2_db"] = round(float(np.mean(h1_h2_vals)), 1)
        if hnr_vals:
            stats["avg_hnr_db"] = round(float(np.mean(hnr_vals)), 1)
        consistency = resonance_consistency(
            measurement_resonance,
            *(profile_ranges.get("resonance") or (tr_min, tr_max)),
            window_size=max(2, int(settings.get("consistency_window_s", 3) * sample_rate / hop_len)),
            total_frame_count=len(measurement_resonance),
        )
        drift = resonance_drift(measurement_resonance, track_data["times_s"])
        vowel_results = []
        for index, (f1, f2) in enumerate(zip(f1_frames, f2_frames)):
            if track_data["valid"][index] and measurement_validity[index]:
                vowel_results.append(
                    classify_vowel_reference(f1, f2, baselines or {})
                )
            else:
                vowel_results.append({
                    "label": None,
                    "reliability": 0.0,
                    "distance": None,
                    "reason": "Unreliable formant frame",
                })
        rolling_consistency = [None] * len(measurement_resonance)
        consistency_window = max(
            2, int(settings.get("consistency_window_s", 3) * sample_rate / hop_len)
        )
        for index in range(len(measurement_resonance)):
            left = max(0, index - consistency_window + 1)
            valid_window = [
                float(value) for value in measurement_resonance[left:index + 1]
                if value is not None and np.isfinite(value)
            ]
            if valid_window:
                median_value = float(np.median(valid_window))
                rolling_consistency[index] = float(
                    np.median(np.abs(np.asarray(valid_window) - median_value))
                )
            target_zones["consistency"][index] = in_profile_range(
                "consistency", rolling_consistency[index]
            )
        profile_target_percentages = {}
        for key, values in target_zones.items():
            if profile_ranges.get(key) is None:
                continue
            available = [value for value in values if value is not None]
            if available:
                profile_target_percentages[key] = round(
                    100.0 * sum(bool(value) for value in available) / len(available), 1
                )
        for index in range(len(target_zone)):
            active_results = [
                target_zones[key][index]
                for key in target_zones
                if profile_ranges.get(key) is not None
                and target_zones[key][index] is not None
            ]
            target_zone[index] = bool(all(active_results)) if active_results else None
        target_total = sum(value is not None for value in target_zone)
        target_hits = sum(value is True for value in target_zone)
        if target_total:
            stats["target_pct"] = round(100.0 * target_hits / target_total, 1)
        stats["profile_target_percentages"] = profile_target_percentages
        target_percentage_range = profile_ranges.get("target_percentage")
        if (
            stats.get("target_pct") is not None
            and isinstance(target_percentage_range, (list, tuple))
        ):
            stats["target_percentage_met"] = bool(
                target_percentage_range[0] <= stats["target_pct"] <= target_percentage_range[1]
            )
        stats["active_target_profile"] = settings.get("active_target_profile")
        stats["target_profile_ranges"] = profile_ranges
        stats["analysis_schema_version"] = 2
        stats["analysis_sample_rate"] = sample_rate
        stats["analysis_processing_signature"] = self._processing_signature(settings)
        stats["analysis_processing_settings"] = copy.deepcopy(settings)
        stats["analysis_calibration_version"] = hashlib.sha256(
            json.dumps(baselines, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        stats["consistency"] = {
            "valid_frame_count": consistency["valid_frame_count"],
            "usable_frame_percentage": consistency["usable_frame_percentage"],
            "median_resonance_shift_pct": consistency["median_resonance_shift_pct"],
            "median_absolute_deviation_pct": consistency["median_absolute_deviation_pct"],
            "median_deviation_pct": consistency["consistency_median_deviation"],
            "variation_pct": consistency["consistency_variation"],
            "target_percentage": consistency["target_percentage"],
            "rolling_values": consistency["rolling_values"],
        }
        stats["drift"] = drift
        stats["speech_analysis"] = {
            "available": track_data["available"],
            "speech_regions": track_data["speech_regions"],
            "vowel_segments": track_data["vowel_segments"],
            "tracking_discontinuities": track_data["discontinuities"],
            "frame_count": len(track_data["times_s"]),
            "valid_formant_frame_count": int(sum(track_data["valid"])),
            "valid_formant_frame_count_by_formant": {
                name: int(sum(values))
                for name, values in track_data.get("valid_by_formant", {}).items()
            },
            "formant_error": track_data.get("formant_error"),
            "noise_floor_dbfs": track_data.get("noise_floor_dbfs"),
            "limitations": (
                "Praat Burg formants are estimates; noisy audio, consonants, weak voicing, "
                "and unusual vocal-tract configurations can produce missing or incorrect tracks. "
                "Vowel labels are only assigned near calibrated references."
            ),
        }
        stats["formant_tracks"] = {
            key: track_data[key]
            for key in (
                "times_s", "raw", "smoothed", "bandwidth_hz",
                "formant_reliability", "formant_reliability_by_formant",
                "formant_rejection_reasons_by_formant", "valid_by_formant",
                "valid", "voiced", "speech_active",
                "pitch_harmonic_score_db", "pitch_harmonic_margin_db",
                "pitch_harmonic_candidate_hz", "pitch_rejection_reason",
                "speech_regions", "vowel_segments", "discontinuities",
                "hop_seconds",
            )
        }
        stats["noise_floor_dbfs"] = track_data.get("noise_floor_dbfs")
        voiced_indices = np.flatnonzero(np.asarray(track_data["voiced"], dtype=bool))
        voiced_ratio = len(voiced_indices) / max(1, len(track_data["voiced"]))
        valid_voiced_count = sum(
            bool(measurement_validity[index]) for index in voiced_indices
        )
        stats["valid_frame_percentage"] = round(
            100.0 * valid_voiced_count / max(1, len(voiced_indices)), 1
        )
        stats["voiced_frame_percentage"] = round(100.0 * voiced_ratio, 1)
        median_level = (
            float(np.median(np.asarray(loudness_frames)[voiced_indices]))
            if voiced_indices.size else None
        )
        valid_hnr = [
            float(hnr_frames[index]) for index in voiced_indices
            if hnr_frames[index] is not None
        ]
        periodicity_values = [periodicity_from_hnr(value) for value in valid_hnr]
        periodicity_values = [value for value in periodicity_values if value is not None]
        voice_quality_score, voice_quality_reasons = voice_quality_reliability(
            voiced_ratio,
            rms_dbfs=median_level,
            periodicity=float(np.median(periodicity_values)) if periodicity_values else None,
        )
        stats["measurement_reliability"] = {
            "pitch_median": round(float(np.median(
                np.asarray(measurement_pitch_reliability)[voiced_indices]
            )), 3) if voiced_indices.size else None,
            "pitch_valid_percentage": stats["valid_frame_percentage"],
            "formant_median": round(float(np.median(
                np.asarray(track_data["formant_reliability"])[voiced_indices]
            )), 3) if voiced_indices.size else None,
            "formant_valid_percentage": round(
                100.0 * int(sum(track_data["valid"])) / max(1, len(voiced_indices)), 1
            ) if voiced_indices.size else None,
            "voice_quality_reliability": round(float(voice_quality_score), 3),
            "voice_quality_reasons": voice_quality_reasons,
            "voiced_frame_fraction": round(float(voiced_ratio), 3),
        }
        stats["measurement_frames"] = build_frame_measurements(
            track_data["times_s"],
            f0=np.where(np.asarray(track_data["voiced"], dtype=bool), f0_frames, np.nan),
            f1=f1_frames,
            f2=f2_frames,
            f3=f3_frames,
            bandwidths=(b1_frames, b2_frames, b3_frames),
            reliability=measurement_pitch_reliability,
            hnr_db=hnr_frames,
            cpp_db=measurement_cpp,
            h1_h2_db=measurement_h12,
            h1_h2_star_db=measurement_h12_star,
            h1_h2_star_valid=measurement_h12_star_valid,
            loudness_dbfs=loudness_frames,
            resonance_pct=measurement_resonance,
            brightness_voiced_hz=measurement_brightness_voiced,
            brightness_whole_speech_hz=measurement_brightness_whole,
            brightness_relative_pct=measurement_brightness_rel,
            brightness_speaking_relative_pct=measurement_brightness_spk_rel,
            brightness_delta_hz=measurement_brightness_delta_hz,
            brightness_quality=measurement_brightness_quality,
            brightness_valid=measurement_brightness_valid,
            brightness_clipped=measurement_brightness_clipped,
            spectral_high_low_ratio_db=measurement_hilo_db,
            spectral_slope_db_per_khz=measurement_slope,
            high_freq_harmonic_ratio=measurement_hiharm,
            weight_shift_db=measurement_weight,
            validity=measurement_validity,
            target_zone=target_zone,
            target_pitch=target_zones["pitch"],
            target_resonance=target_zones["resonance"],
            target_weight=target_zones["weight"],
            target_hnr=target_zones["hnr"],
            target_cpp=target_zones["cpp"],
            target_consistency=target_zones["consistency"],
            vowel=[result["label"] for result in vowel_results],
            vowel_classification_reliability=[
                result["reliability"] for result in vowel_results
            ],
            formant_reliability=track_data["formant_reliability"],
            formant_valid=track_data["valid"],
            raw_f1_hz=f1_frames,
            raw_f2_hz=f2_frames,
            raw_f3_hz=f3_frames,
            smoothed_f1_hz=smoothed_formants["f1"],
            smoothed_f2_hz=smoothed_formants["f2"],
            smoothed_f3_hz=smoothed_formants["f3"],
            voiced=track_data["voiced"],
            speech_active=track_data["speech_active"],
            zcr=track_data["zcr"],
            consistency_variation_pct=rolling_consistency,
        )

        return stats

    def _save_speech_segment(self, samples, allow_echo=True, source="vad"):
        if len(samples) < self.min_segment_samples:
            return False
        phrase_pcm = np.asarray(samples, dtype=np.int16).copy()
        self.last_phrase_audio = phrase_pcm
        self.last_phrase_sample_rate = int(self.sample_rate)
        self.replay_last_button.setEnabled(True)

        if self.dont_save_checkbox.isChecked():
            self._prefer_memory_replay = True
            self._last_phrase_wav_path = None
            if (
                allow_echo
                and source == "vad"
                and self.echo_practice_enabled
                and self.recording
                and not self._is_pitch_pipe_active()
            ):
                return self._trigger_echo_playback(phrase_pcm, self.sample_rate)
            return False

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        prefix = "man" if source == "manual" else "rec"
        wav_path = os.path.join(self.recordings_dir, f"{prefix}_{stamp}.wav")

        try:
            sf.write(
                wav_path,
                phrase_pcm,
                self.sample_rate,
                subtype="PCM_16",
            )
        except (OSError, RuntimeError) as exc:
            QMessageBox.warning(
                self, "Recording Error", f"Could not save audio clip:\n{exc}"
            )
            return False
        metadata = self._write_recording_metadata(
            wav_path,
            {
                "duration": round(len(phrase_pcm) / self.sample_rate, 2),
                "notes": "",
                "favorite": False,
                "tags": [],
                "source": source,
                "exclude_from_trends": False,
                "analysis_status": "pending",
                "session_id": self.practice_session_id,
                "active_target_profile": self.settings.get("active_target_profile"),
                "calibration_profile_id": self.active_baseline_profile_id,
                "calibration_profile_name": (
                    get_profile(
                        self.baseline_store, self.active_baseline_profile_id
                    ) or {}
                ).get("name"),
                "calibration_profile_match_status": self.settings.get(
                    "baseline_profile_match_status"
                ),
                "input_device_signature": self.input_device_signature,
                "sample_rate": self.sample_rate,
                "input_device_index": self.settings.get("input_device_index"),
                "input_device_name": self._selected_input_device_name(),
                "calibration_version": hashlib.sha256(
                    json.dumps(self.baselines, sort_keys=True, default=str).encode("utf-8")
                ).hexdigest(),
                "processing_signature": self._processing_signature(self.settings),
                "processing_settings": copy.deepcopy(self.settings),
            },
        )
        if metadata is None:
            self.refresh_recordings_list()
            return False

        self._record_practice_clip(source)
        self.last_recording_path = wav_path
        self._last_phrase_wav_path = wav_path
        self._prefer_memory_replay = False
        self.replay_last_button.setEnabled(True)
        worker = ClipAnalysisWorker(
            self,
            wav_path,
            phrase_pcm,
            self.sample_rate,
            copy.deepcopy(self.settings),
            copy.deepcopy(self.baselines),
        )
        worker.analysis_ready.connect(self._on_clip_analysis_ready)
        worker.analysis_failed.connect(self._on_clip_analysis_failed)
        worker.finished.connect(self._on_analysis_thread_finished)
        self.analysis_threads[wav_path] = worker
        worker.start()
        self.refresh_recordings_list()
        if (
            allow_echo
            and source == "vad"
            and self.echo_practice_enabled
            and self.recording
            and not self._is_pitch_pipe_active()
        ):
            return self._trigger_echo_playback(phrase_pcm, self.sample_rate)
        return False

    def _reanalyze_selected_recording(self):
        path = self.selected_recording_path
        if not path or not os.path.exists(path):
            self.segmentation_status.setText("Select an existing recording to re-analyze.")
            return
        if path in self.analysis_threads and self.analysis_threads[path].isRunning():
            self.segmentation_status.setText("Analysis is already running for this recording.")
            return
        try:
            samples, sample_rate = sf.read(path, dtype="int16", always_2d=True)
            samples = np.mean(samples.astype(np.float32), axis=1).astype(np.int16)
        except Exception as exc:
            QMessageBox.warning(self, "Re-analysis Error", f"Could not read recording:\n{exc}")
            return
        metadata = self._write_recording_metadata(
            path, {"analysis_status": "pending", "analysis_error": None}
        )
        if metadata is None:
            return
        worker = ClipAnalysisWorker(
            self,
            path,
            samples,
            sample_rate,
            copy.deepcopy(self.settings),
            copy.deepcopy(self.baselines),
        )
        worker.analysis_ready.connect(self._on_clip_analysis_ready)
        worker.analysis_failed.connect(self._on_clip_analysis_failed)
        worker.finished.connect(self._on_analysis_thread_finished)
        self.analysis_threads[path] = worker
        self.segmentation_status.setText("Re-analysis running in a background worker...")
        worker.start()
        self.refresh_recordings_list()

    def _on_analysis_thread_finished(self):
        finished_worker = self.sender()
        if finished_worker is None:
            return
        for path, worker in list(self.analysis_threads.items()):
            if worker is finished_worker:
                self.analysis_threads.pop(path, None)
                return

    def _on_clip_analysis_ready(self, path, stats):
        if not isinstance(stats, dict):
            self._on_clip_analysis_failed(path, "Analysis returned invalid statistics.")
            return
        updates = {**stats, "analysis_status": "complete"}
        if stats.get("analysis_processing_signature"):
            updates["processing_signature"] = stats["analysis_processing_signature"]
            updates["sample_rate"] = stats.get("analysis_sample_rate")
            updates["processing_settings"] = stats.get("analysis_processing_settings")
            updates["calibration_version"] = stats.get("analysis_calibration_version")
        metadata = self._write_recording_metadata(
            path, updates
        )
        if metadata is None:
            return
        self.refresh_recordings_list()
        self.rec_status_label.setText(f"Analysis complete: {os.path.basename(path)}")

    def _on_clip_analysis_failed(self, path, message):
        self.recent_processing_errors.append(
            f"Recording analysis ({os.path.basename(path)}): {message}"
        )
        self._write_recording_metadata(
            path,
            {
                "analysis_status": "failed",
                "analysis_error": message,
            },
        )
        self.rec_status_label.setText(
            f"Analysis failed for {os.path.basename(path)}: {message}"
        )
        self.refresh_recordings_list()

    def _process_vad_chunks(self, chunks):
        """Detect speech start/end, discard silence, and cap segments at 10 seconds."""
        for chunk in chunks:
            if self._echo_suppress_vad:
                break
            rms = float(np.sqrt(np.mean((chunk.astype(np.float32) / 32768.0) ** 2)))
            is_voiced = rms >= self.vad_rms_threshold

            if not self.in_speech:
                if is_voiced:
                    self.in_speech = True
                    self.speech_chunks = list(self.vad_pre_roll) + [chunk]
                    self.speech_samples = sum(len(c) for c in self.speech_chunks)
                    self.silence_samples = 0
                    self.vad_pre_roll.clear()
                else:
                    self.vad_pre_roll.append(chunk)
            else:
                self.speech_chunks.append(chunk)
                self.speech_samples += len(chunk)

                if is_voiced:
                    self.silence_samples = 0
                else:
                    self.silence_samples += len(chunk)

                if self.speech_samples >= self.max_segment_samples:
                    full = np.concatenate(self.speech_chunks)
                    self._save_speech_segment(
                        full[: self.max_segment_samples], allow_echo=False
                    )
                    remainder = full[self.max_segment_samples :]
                    if len(remainder) > 0:
                        self.speech_chunks = [remainder]
                        self.speech_samples = len(remainder)
                    else:
                        self.speech_chunks = []
                        self.speech_samples = 0
                    self.silence_samples = 0

                elif self.silence_samples >= self.silence_end_samples:
                    full = np.concatenate(self.speech_chunks)
                    trim = max(0, self.silence_samples - self.tail_keep_samples)
                    trimmed = full[:-trim] if trim > 0 else full
                    echo_started = self._save_speech_segment(trimmed, allow_echo=True)
                    self._reset_vad()
                    if echo_started or self._echo_suppress_vad:
                        break

    def _flush_vad(self):
        with self.audio_lock:
            pending = [] if self._echo_suppress_vad else list(self.vad_queue)
            self.vad_queue.clear()
        if pending:
            self._process_vad_chunks(pending)

        if self.in_speech and self.speech_chunks and not self._echo_suppress_vad:
            full = np.concatenate(self.speech_chunks)
            trim = max(0, self.silence_samples - self.tail_keep_samples)
            trimmed = full[:-trim] if trim > 0 else full
            self._save_speech_segment(trimmed, allow_echo=False)
        self._reset_vad()

    def _audio_callback(self, in_data, frame_count, time_info, status):
        chunk = np.frombuffer(in_data, dtype=np.int16).copy()
        n_samp = len(chunk)
        if n_samp > 0:
            if len(self._meter_scratch) != n_samp:
                self._meter_scratch = np.empty(n_samp, dtype=np.float32)
            np.multiply(chunk, 1.0 / 32768.0, out=self._meter_scratch, casting="unsafe")
            np.abs(self._meter_scratch, out=self._meter_scratch)
            chunk_peak = float(np.max(self._meter_scratch))
            np.square(self._meter_scratch, out=self._meter_scratch)
            chunk_sq_sum = float(np.sum(self._meter_scratch))
        else:
            chunk_peak = 0.0
            chunk_sq_sum = 0.0

        with self.audio_lock:
            self.audio_chunks.append(chunk)
            if n_samp > 0:
                self._spec_pending_chunks.append(chunk)
                self._spec_pending_samples += n_samp
                while (
                    len(self._spec_pending_chunks) > 1
                    and self._spec_pending_samples - len(self._spec_pending_chunks[0])
                    >= self.max_samples
                ):
                    removed_spec = self._spec_pending_chunks.popleft()
                    self._spec_pending_samples -= len(removed_spec)
            if self.capture_mode == "manual":
                max_samples = max(
                    self.sample_rate,
                    int(self.settings.get("manual_record_max_seconds", 60)) * self.sample_rate,
                )
                remaining = max_samples - self._manual_record_samples
                if remaining > 0 and n_samp > 0:
                    take = chunk[:remaining] if n_samp > remaining else chunk
                    self._manual_record_chunks.append(take)
                    self._manual_record_samples += len(take)
            elif not self._echo_suppress_vad:
                self.vad_queue.append(chunk)
            if chunk_peak > self._meter_pending_peak:
                self._meter_pending_peak = chunk_peak
            self._meter_pending_sq_sum += chunk_sq_sum
            self._meter_pending_samples += n_samp
            self.total_samples += n_samp
            while (
                len(self.audio_chunks) > 1
                and self.total_samples - len(self.audio_chunks[0]) >= self.max_samples
            ):
                removed = self.audio_chunks.popleft()
                self.total_samples -= len(removed)
        return (None, pyaudio.paContinue)

    def _build_live_dsp_config(self):
        return {
            "sample_rate": int(self.sample_rate),
            "display_seconds": int(self.display_seconds),
            "spec_n_fft": int(self.spec_n_fft),
            "hop_length": int(self.hop_length),
            "max_freq": float(self.max_freq),
            "analysis_frame_ms": float(self.settings.get("analysis_frame_ms", 46)),
            "pitch_min": float(self.settings["pitch_min"]),
            "pitch_max": float(self.settings["pitch_max"]),
            "noise_gate_rms": float(self.vad_rms_threshold),
            "formant_ceiling": float(self.settings["formant_ceiling"]),
            "formant_time_step_ms": float(self.settings.get("formant_time_step_ms", 20)),
            "formant_window_ms": float(self.settings.get("formant_window_ms", 25)),
            "formant_pre_emphasis_hz": float(self.settings.get("formant_pre_emphasis_hz", 50)),
            "formant_count": int(self.settings.get("formant_count", 5)),
            "minimum_pitch_reliability": float(self.settings.get("minimum_pitch_reliability", 0.35)),
            "minimum_formant_reliability": float(self.settings.get("minimum_formant_reliability", 0.35)),
            "brightness_min_hz": float(self.settings.get("brightness_min_hz", DEFAULT_BRIGHTNESS_MIN_HZ)),
            "brightness_max_hz": float(self.settings.get("brightness_max_hz", DEFAULT_BRIGHTNESS_MAX_HZ)),
            "brightness_mode": str(self.settings.get("brightness_mode", BRIGHTNESS_MODE_VOICED)),
        }

    def _start_live_dsp_worker(self):
        self._stop_live_dsp_worker()
        worker = LiveDspWorker(
            sample_rate=self.sample_rate,
            display_seconds=self.display_seconds,
            n_fft=self.spec_n_fft,
            hop_length=self.hop_length,
            max_freq=self.max_freq,
            parent=self,
        )
        worker.frame_ready.connect(self._on_live_dsp_frame)
        self.live_dsp_worker = worker
        worker.start()

    def _stop_live_dsp_worker(self):
        worker = getattr(self, "live_dsp_worker", None)
        self.live_dsp_worker = None
        if worker is not None:
            try:
                worker.frame_ready.disconnect(self._on_live_dsp_frame)
            except Exception:
                pass
            worker.stop()
            worker.wait(2000)

    def _on_live_dsp_frame(self, payload):
        if getattr(self, "_closed", False) or not self.recording:
            return
        if isinstance(payload, dict) and payload.get("spec_buffer") is not None:
            self.live_plots.update_spectrogram(
                payload["spec_buffer"], self.display_seconds, self.max_freq
            )
        if isinstance(payload, dict) and payload.get("status") != "spec_only":
            self._apply_live_dsp_result(payload)

    def start_recording(self):
        if not self._configure_input_sample_rate():
            return False

        with self.audio_lock:
            self.audio_chunks.clear()
            self.vad_queue.clear()
            self._spec_pending_chunks.clear()
            self._spec_pending_samples = 0
            self._manual_record_chunks = []
            self._manual_record_samples = 0
            self.total_samples = 0
            self._meter_pending_peak = 0.0
            self._meter_pending_sq_sum = 0.0
            self._meter_pending_samples = 0
            self._echo_suppress_vad = self._is_pitch_pipe_active()

        self._reset_vad()
        self.spec_ring_buffer.reset()
        self.live_plots.clear_spectrogram(self.display_seconds, self.max_freq)
        self.input_level_meter.reset()
        self._live_pitch_miss_ticks = 0
        self._live_formant_miss_ticks = 0
        self._live_brightness_miss_ticks = 0
        self.pitch_history = deque([np.nan] * self.pitch_points, maxlen=self.pitch_points)
        self.f1_history = deque([np.nan] * self.pitch_points, maxlen=self.pitch_points)
        self.f2_history = deque([np.nan] * self.pitch_points, maxlen=self.pitch_points)
        self.f3_history = deque([np.nan] * self.pitch_points, maxlen=self.pitch_points)
        self.brightness_raw_hz_history = deque([np.nan] * self.pitch_points, maxlen=self.pitch_points)
        self.brightness_smooth_hz_history = deque([np.nan] * self.pitch_points, maxlen=self.pitch_points)
        self.brightness_raw_pct_history = deque([np.nan] * self.pitch_points, maxlen=self.pitch_points)
        self.brightness_smooth_pct_history = deque([np.nan] * self.pitch_points, maxlen=self.pitch_points)
        self.brightness_valid_history = deque([None] * self.pitch_points, maxlen=self.pitch_points)
        self.live_plots.update_pitch(self.pitch_times, self.pitch_history)
        self.live_plots.update_formants(
            self.pitch_times, self.f1_history, self.f2_history, self.f3_history
        )
        self._update_brightness_graph_lines()
        self.res_shift_smooth.clear()
        self.brightness_hz_smooth.clear()
        self.brightness_pct_smooth.clear()
        self.resonance_smoother.reset()
        self.pitch_tracker.reset()
        self._last_brightness_ref_tag = None
        self._pending_ref_tag = None
        self._pending_ref_count = 0
        self.weight_shift_smooth.clear()
        self.scatter_history.clear()
        self.melody_meter.set_value(0.0, active=False)
        self._set_melody_readout("Melody: -- st")
        self._set_brightness_quality("Ref: --  |  Valid: --%  |  Quality: --")
        self._set_brightness_diagnostics(
            "Hi/Lo: -- dB  |  Slope: -- dB/kHz  |  Hi-Harm: --  |  F1/F2/F3: --"
        )
        self._set_voice_metric_display(None, None)
        self._update_2d_plot()

        self._start_live_dsp_worker()
        try:
            input_device_index = self.settings.get("input_device_index")
            self.stream, actual_rate, _ = open_input_stream_with_fallback(
                self.p,
                self.sample_rate,
                self.chunk_size,
                self._audio_callback,
                device_index=input_device_index,
                pyaudio_module=pyaudio,
            )
            if actual_rate != self.sample_rate:
                self._apply_sample_rate_change(actual_rate)
                if self.live_dsp_worker is not None:
                    self.live_dsp_worker.request_spec_reset(
                        self.sample_rate,
                        self.display_seconds,
                        self.spec_n_fft,
                        self.hop_length,
                        self.max_freq,
                    )
        except Exception as exc:
            self._stop_live_dsp_worker()
            self.recent_processing_errors.append(f"Microphone capture: {exc}")
            QMessageBox.warning(
                self,
                "Microphone Error",
                chromebook_microphone_help(f"Could not open input device:\n{exc}"),
            )
            self.stream = None
            return False

        self.timer.start(self.update_interval_ms)
        return True

    def stop_recording(self):
        self._cancel_echo_playback()
        self.timer.stop()
        if self.stream is not None:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
        self._stop_live_dsp_worker()
        if self.capture_mode == "manual":
            with self.audio_lock:
                manual_chunks = list(self._manual_record_chunks)
                self._manual_record_chunks = []
                self._manual_record_samples = 0
                self.vad_queue.clear()
                self._spec_pending_chunks.clear()
                self._spec_pending_samples = 0
            self._reset_vad()
            if manual_chunks:
                full_manual = np.concatenate(manual_chunks)
                self._save_speech_segment(full_manual, allow_echo=False, source="manual")
        else:
            with self.audio_lock:
                self._spec_pending_chunks.clear()
                self._spec_pending_samples = 0
            self._flush_vad()
        self.manual_record_timer_label.setVisible(False)
        self.input_level_meter.reset()
        self.resonance_smoother.reset()
        self.pitch_tracker.reset()
        self._live_pitch_miss_ticks = 0
        self._live_formant_miss_ticks = 0
        self._live_brightness_miss_ticks = 0
        self.pitch_display.setText("Pitch: -- Hz (--)")
        if HAS_PARSELMOUTH:
            self.formant_display.setText("F1: -- | F2: -- | F3: -- Hz")
        self._set_brightness_readout(self._baseline_status_text())
        self._set_brightness_quality("Ref: --  |  Valid: --%  |  Quality: --")
        self._set_brightness_diagnostics(
            "Hi/Lo: -- dB  |  Slope: -- dB/kHz  |  Hi-Harm: --  |  F1/F2/F3: --"
        )
        self._set_weight_readout(self._weight_status_text())
        self._set_melody_readout("Melody: -- st")
        self._set_voice_metric_display(None, None)
        self.resonance_meter.set_value(0.0, active=False)
        self.weight_meter.set_value(0.0, active=False)
        self.melody_meter.set_value(0.0, active=False)

    def update_audio_and_ui(self):
        frame_len = max(
            512,
            int(round(self.sample_rate * float(self.settings.get("analysis_frame_ms", 46)) / 1000.0)),
        )
        win_needed = max(
            frame_len,
            recommended_pitch_window_length(self.sample_rate, self.settings["pitch_min"]),
        )
        with self.audio_lock:
            recent_audio = self._get_recent_samples(win_needed)
            spec_chunks = list(self._spec_pending_chunks)
            self._spec_pending_chunks.clear()
            self._spec_pending_samples = 0
            vad_chunks = (
                []
                if (self._echo_suppress_vad or self.capture_mode == "manual")
                else list(self.vad_queue)
            )
            self.vad_queue.clear()
            m_peak = self._meter_pending_peak
            m_sq_sum = self._meter_pending_sq_sum
            m_samples = self._meter_pending_samples
            manual_samples = self._manual_record_samples
            self._meter_pending_peak = 0.0
            self._meter_pending_sq_sum = 0.0
            self._meter_pending_samples = 0

        if m_samples > 0:
            m_rms = float(np.sqrt(m_sq_sum / m_samples))
            self.input_level_meter.update_level(m_rms, m_peak, active=True)

        if self.capture_mode == "manual" and self.recording:
            self._update_manual_record_timer_label()
            max_samples = max(
                self.sample_rate,
                int(self.settings.get("manual_record_max_seconds", 60)) * self.sample_rate,
            )
            if manual_samples >= max_samples:
                self.toggle_recording()
                return

        if vad_chunks:
            self._process_vad_chunks(vad_chunks)

        if len(recent_audio) == 0 and not spec_chunks:
            return

        if self.live_dsp_worker is not None and self.live_dsp_worker.isRunning():
            self.live_dsp_worker.submit_frame(
                recent_audio,
                spec_chunks,
                self._build_live_dsp_config(),
            )
            return

        if len(recent_audio) > 0:
            self.update_pitch_resonance_weight(recent_audio)
        spec_input = (
            np.concatenate(spec_chunks)
            if len(spec_chunks) > 1
            else (spec_chunks[0] if spec_chunks else recent_audio)
        )
        self.plot_spectrogram(spec_input)
        self.canvas.draw_idle()

    # --- Echo Practice State Machine ---

    def _set_echo_state(self, state):
        self.echo_state = state
        if not hasattr(self, "echo_status_label"):
            return
        if not self.echo_practice_enabled:
            self.echo_status_label.setText("")
            self.echo_status_label.setVisible(False)
            return
        labels = {
            ECHO_STATE_IDLE: "Echo: Ready",
            ECHO_STATE_LISTENING: "Listening",
            ECHO_STATE_ECHOING: "Echoing…",
            ECHO_STATE_GUARD: "Re-arming…",
            ECHO_STATE_PAUSED_PIPE: "Paused (Pipe)",
        }
        self.echo_status_label.setText(labels.get(state, "Echo: Ready"))
        self.echo_status_label.setVisible(True)

    def _on_echo_practice_toggled(self, checked):
        self.echo_practice_enabled = bool(checked)
        self.settings["echo_practice_enabled"] = self.echo_practice_enabled
        self._save_settings()
        if not self.echo_practice_enabled:
            self._cancel_echo_playback()
            self._set_echo_state(ECHO_STATE_IDLE)
        elif self.recording:
            self._set_echo_state(
                ECHO_STATE_PAUSED_PIPE
                if self._is_pitch_pipe_active()
                else ECHO_STATE_LISTENING
            )
        else:
            self._set_echo_state(ECHO_STATE_IDLE)

    def _trigger_echo_playback(self, phrase_pcm, sample_rate):
        if (
            not self.echo_practice_enabled
            or not self.recording
            or self._is_pitch_pipe_active()
            or len(phrase_pcm) < self.min_segment_samples
        ):
            return False

        self.echo_guard_timer.stop()
        if self.echo_playback_thread is not None and self.echo_playback_thread.isRunning():
            self.echo_playback_thread.stop()
            self.echo_playback_thread.wait(2000)

        # Suppress mic VAD ingestion BEFORE starting speaker playback
        with self.audio_lock:
            self._echo_suppress_vad = True
            self.vad_queue.clear()
        self._reset_vad()
        self._set_echo_state(ECHO_STATE_ECHOING)
        self.rec_stop_button.setEnabled(True)

        echo_thread = PlaybackThread(
            self.p,
            phrase_pcm.copy(),
            int(sample_rate),
            self.chunk_size,
            output_device_index=self.settings.get("output_device_index"),
        )
        self.echo_playback_thread = echo_thread
        echo_thread.error_occurred.connect(self._on_echo_playback_error)
        echo_thread.finished.connect(self._on_echo_playback_finished)
        echo_thread.start()
        return True

    def _on_echo_playback_error(self, message):
        self.recent_processing_errors.append(f"Echo playback: {message}")

    def _on_echo_playback_finished(self):
        if self.sender() is not self.echo_playback_thread:
            return
        self.echo_playback_thread = None
        if not self.is_any_playback_active():
            self.rec_stop_button.setEnabled(False)
        if not self.recording or not self.echo_practice_enabled:
            with self.audio_lock:
                self.vad_queue.clear()
                self._echo_suppress_vad = self._is_pitch_pipe_active()
            self._reset_vad()
            self._set_echo_state(ECHO_STATE_IDLE)
            return

        with self.audio_lock:
            self.vad_queue.clear()
        self._reset_vad()
        self._set_echo_state(ECHO_STATE_GUARD)
        self.echo_guard_timer.start(self.echo_guard_ms)

    def _on_echo_guard_finished(self):
        with self.audio_lock:
            self.vad_queue.clear()
            self._echo_suppress_vad = self._is_pitch_pipe_active()
        self._reset_vad()
        if self.recording and self.echo_practice_enabled:
            self._set_echo_state(
                ECHO_STATE_PAUSED_PIPE
                if self._is_pitch_pipe_active()
                else ECHO_STATE_LISTENING
            )
        else:
            self._set_echo_state(ECHO_STATE_IDLE)

    def _cancel_echo_playback(self):
        self.echo_guard_timer.stop()
        if self.echo_playback_thread is not None:
            if self.echo_playback_thread.isRunning():
                self.echo_playback_thread.stop()
                self.echo_playback_thread.wait(2000)
            self.echo_playback_thread = None
        with self.audio_lock:
            self.vad_queue.clear()
            self._echo_suppress_vad = self._is_pitch_pipe_active()
        self._reset_vad()
        if not self.is_any_playback_active() and hasattr(self, "rec_stop_button"):
            self.rec_stop_button.setEnabled(False)
        if self.recording and self.echo_practice_enabled:
            self._set_echo_state(
                ECHO_STATE_PAUSED_PIPE
                if self._is_pitch_pipe_active()
                else ECHO_STATE_LISTENING
            )
        else:
            self._set_echo_state(ECHO_STATE_IDLE)

    def _get_recent_samples(self, num_samples):
        chunks = []
        collected = 0
        for arr in reversed(self.audio_chunks):
            chunks.append(arr)
            collected += len(arr)
            if collected >= num_samples:
                break
        if not chunks:
            return np.array([], dtype=np.int16)
        return np.concatenate(list(reversed(chunks)))[-num_samples:]

    def _set_voice_metric_display(
        self, cpp_db, h1_h2_db, corrected_h1_h2_db=None
    ):
        h12_value = (
            corrected_h1_h2_db if corrected_h1_h2_db is not None else h1_h2_db
        )
        h12_label = "H1*-H2*" if corrected_h1_h2_db is not None else "H1-H2"
        h12_str = f"{h12_value:+.1f} dB" if h12_value is not None else "-- dB"
        if cpp_db is None:
            txt = f"CPP estimate: -- dB  |  {h12_label}: {h12_str}"
        else:
            txt = f"CPP estimate: {cpp_db:.1f} dB  |  {h12_label}: {h12_str}"
        if self.confidence_display.text() != txt:
            self.confidence_display.setText(txt)
        if self.confidence_display.styleSheet():
            self.confidence_display.setStyleSheet("")

    def _update_melody_meter(self):
        """Compute pitch variance (standard deviation in semitones) over recent voiced frames."""
        voiced = np.array([p for p in self.pitch_history if np.isfinite(p) and p > 0])
        if len(voiced) < 5:
            self.melody_meter.set_value(0.0, active=False)
            self._set_melody_readout("Melody: -- st")
            return

        median_p = float(np.median(voiced))
        semitones = 12.0 * np.log2(voiced / median_p)
        melody_st = float(np.std(semitones))

        if melody_st < 1.5:
            m_label = "Monotone"
        elif melody_st <= 2.8:
            m_label = "Moderate"
        else:
            m_label = "Expressive"

        self._set_melody_readout(f"Melody: {melody_st:.1f} st ({m_label})")
        self.melody_meter.set_value(melody_st, active=True)

    def _is_in_2d_target(self, shift_pct, pitch_hz):
        if not self.settings["show_target_zones"]:
            return False
        profile = self._active_target_profile()
        pitch_target = profile.get("pitch")
        resonance_target = profile.get("resonance")
        if pitch_target is None or resonance_target is None:
            return False
        return (
            resonance_target[0] <= shift_pct <= resonance_target[1]
            and pitch_target[0] <= pitch_hz <= pitch_target[1]
        )

    def _update_2d_plot(self):
        self.live_plots.update_2d(self.scatter_history, self._is_in_2d_target)

    def _refresh_baseline_marker(self):
        self.live_plots.update_baseline_pitch(self._get_display_baseline_pitch())

    def _update_brightness_graph_lines(self, ref_hz=None):
        b_scale = self.settings.get("brightness_graph_scale", "relative")
        if b_scale == "relative":
            raw_vals = self.brightness_raw_pct_history
            smooth_vals = self.brightness_smooth_pct_history
        else:
            raw_vals = self.brightness_raw_hz_history
            smooth_vals = self.brightness_smooth_hz_history
        self.live_plots.update_brightness(
            self.pitch_times,
            raw_vals,
            smooth_vals,
            b_scale,
            ref_hz=ref_hz,
            fmin_b=float(self.settings.get("brightness_min_hz", DEFAULT_BRIGHTNESS_MIN_HZ)),
            fmax_b=float(self.settings.get("brightness_max_hz", DEFAULT_BRIGHTNESS_MAX_HZ)),
        )

    def _record_invalid_brightness_frame(self, active_speech=False, reason="Silence", clipped=False):
        self.brightness_raw_hz_history.append(np.nan)
        self.brightness_raw_pct_history.append(np.nan)
        self.brightness_valid_history.append(0 if active_speech else None)

        if clipped:
            self.brightness_smooth_hz_history.append(np.nan)
            self.brightness_smooth_pct_history.append(np.nan)
            self.brightness_hz_smooth.clear()
            self.brightness_pct_smooth.clear()
            self.res_shift_smooth.clear()
            self.resonance_smoother.reset()
            self._live_brightness_miss_ticks = self._live_display_hold_max_ticks + 1
            self.resonance_meter.set_value(0.0, active=False)
            prefix = "Resonance" if self._effective_resonance_metric() == "delta_f" else "Brightness"
            valid_items = [v for v in self.brightness_valid_history if v is not None]
            valid_pct_txt = (
                f"{100.0 * sum(valid_items) / len(valid_items):.0f}%"
                if valid_items else "--%"
            )
            self._set_brightness_readout(
                f"{prefix}: --\nCLIPPED",
                tooltip=f"{prefix}: -- Hz (CLIPPED) | Valid: {valid_pct_txt}",
            )
            self._set_brightness_quality(
                f"Ref: --  |  Valid: {valid_pct_txt}  |  Quality: Clipped"
            )
            self._set_brightness_diagnostics(
                "Hi/Lo: -- dB  |  Slope: -- dB/kHz  |  Hi-Harm: --  |  F1/F2/F3: --"
            )
            self._update_brightness_graph_lines(None)
            return

        self._live_brightness_miss_ticks += 1
        hold = self.resonance_smoother.on_non_vowel(is_silence=not active_speech)
        if hold["held"]:
            self.brightness_smooth_hz_history.append(hold["hz"])
            self.brightness_smooth_pct_history.append(hold["pct"])
            self.resonance_meter.set_value(hold["pct"], active=True)
            self._update_brightness_graph_lines(None)
            return

        self.brightness_smooth_hz_history.append(np.nan)
        self.brightness_smooth_pct_history.append(np.nan)
        if not active_speech:
            self.brightness_hz_smooth.clear()
            self.brightness_pct_smooth.clear()
            self.res_shift_smooth.clear()

        if self._live_brightness_miss_ticks > self._live_display_hold_max_ticks:
            self.resonance_meter.set_value(0.0, active=False)
            prefix = "Resonance" if self._effective_resonance_metric() == "delta_f" else "Brightness"
            valid_items = [v for v in self.brightness_valid_history if v is not None]
            valid_pct_txt = (
                f"{100.0 * sum(valid_items) / len(valid_items):.0f}%"
                if valid_items else "--%"
            )
            if active_speech:
                self._set_brightness_readout(
                    f"{prefix}: --\n{reason}",
                    tooltip=f"{prefix}: -- Hz ({reason}) | Valid: {valid_pct_txt}",
                )
            else:
                status_txt = self._baseline_status_text()
                self._set_brightness_readout(
                    status_txt, tooltip=status_txt.replace("\n", " | ")
                )
            self._set_brightness_quality(
                f"Ref: --  |  Valid: {valid_pct_txt}  |  Quality: {'Invalid' if active_speech else '--'}"
            )
            self._set_brightness_diagnostics(
                "Hi/Lo: -- dB  |  Slope: -- dB/kHz  |  Hi-Harm: --  |  F1/F2/F3: --"
            )
        self._update_brightness_graph_lines(None)

    def update_pitch_resonance_weight(self, recent_audio):
        """Synchronous live-frame analysis entry point (used by tests and fallback)."""
        payload = analyze_live_frame(recent_audio, self._build_live_dsp_config())
        self._apply_live_dsp_result(payload)

    def _apply_live_dsp_result(self, payload):
        if not isinstance(payload, dict):
            return
        status = payload.get("status")
        if status == "short":
            self.pitch_tracker.update(None)
            self._live_pitch_miss_ticks += 1
            self._live_formant_miss_ticks += 1
            self.pitch_history.append(np.nan)
            self.live_plots.update_pitch(self.pitch_times, self.pitch_history)
            hold_pitch_ui = self._live_pitch_miss_ticks <= self._live_display_hold_max_ticks
            hold_formant_ui = self._live_formant_miss_ticks <= self._live_display_hold_max_ticks
            self._update_formant_lines(np.nan, np.nan, np.nan, update_display=not hold_formant_ui)
            if not hold_formant_ui:
                self._set_label_if_changed(self.formant_display, "F1: -- | F2: -- | F3: -- Hz")
                self.vowel_space_plot.set_live_formants(None, None)
            if not hold_pitch_ui:
                self._set_label_if_changed(self.pitch_display, "Pitch: -- Hz (--)")
                self.breathiness_meter.set_metrics(None, None, active=False)
                self._set_voice_metric_display(None, None)
            self._record_invalid_brightness_frame(active_speech=False)
            if hasattr(self, "drills_tab_widget"):
                self.drills_tab_widget.on_live_frame({
                    "dt_s": self.update_interval_ms / 1000.0,
                    "paused": bool(self._echo_suppress_vad or self._is_pitch_pipe_active()),
                    "valid_voiced": False,
                })
                self._capture_tier2_practice_delta()
            return

        if status == "silence":
            self.pitch_tracker.update(None)
            self._live_pitch_miss_ticks += 1
            self._live_formant_miss_ticks += 1
            self.pitch_history.append(np.nan)
            self.live_plots.update_pitch(self.pitch_times, self.pitch_history)
            hold_pitch_ui = self._live_pitch_miss_ticks <= self._live_display_hold_max_ticks
            hold_formant_ui = self._live_formant_miss_ticks <= self._live_display_hold_max_ticks
            self._update_formant_lines(np.nan, np.nan, np.nan, update_display=not hold_formant_ui)
            if not hold_formant_ui:
                self._set_label_if_changed(self.formant_display, "F1: -- | F2: -- | F3: -- Hz")
                self.vowel_space_plot.set_live_formants(None, None)
            if not hold_pitch_ui:
                self._set_label_if_changed(self.pitch_display, "Pitch: -- Hz (--)")
                self.breathiness_meter.set_metrics(None, None, active=False)
                self._set_voice_metric_display(None, None)
                self.weight_meter.set_value(0.0, active=False)
            self._update_melody_meter()
            self._record_invalid_brightness_frame(active_speech=False)
            if hasattr(self, "drills_tab_widget"):
                self.drills_tab_widget.on_live_frame({
                    "dt_s": self.update_interval_ms / 1000.0,
                    "paused": bool(self._echo_suppress_vad or self._is_pitch_pipe_active()),
                    "valid_voiced": False,
                })
                self._capture_tier2_practice_delta()
            return

        if status != "ok":
            return

        # 1. Stateful live pitch smoothing & hold gating on UI thread
        cand_pitch = payload.get("cand_pitch")
        pitch_quality = payload.get("pitch_quality")
        hnr_db = payload.get("hnr_db")
        loudness_dbfs = payload.get("loudness_dbfs")
        weight_db = payload.get("weight_db")
        h1_h2_db = payload.get("h1_h2_db")
        cpp_db = payload.get("cpp_db")
        corrected_h1_h2_db = payload.get("corrected_h1_h2_db")
        b_res = payload.get("b_res") or {}

        pitch = None
        pitch_ok = False
        if cand_pitch is not None:
            min_pq = float(self.settings.get("minimum_pitch_reliability", 0.35))
            filtered_pitch = self.pitch_tracker.update(
                cand_pitch,
                voicing_confidence=pitch_quality,
                cpp_db=cpp_db,
                min_voicing_confidence=min_pq,
            )
            if filtered_pitch is not None:
                pitch = filtered_pitch
                pitch_ok = True
        else:
            self.pitch_tracker.update(None)

        if pitch_ok:
            self._live_pitch_miss_ticks = 0
            note = librosa.hz_to_note(pitch)
            self._set_label_if_changed(self.pitch_display, f"Pitch: {pitch:.1f} Hz ({note})")
            self.pitch_history.append(pitch)
            self.breathiness_meter.set_metrics(hnr_db, loudness_dbfs, active=True)
        else:
            self._live_pitch_miss_ticks += 1
            self.pitch_history.append(np.nan)
            if self._live_pitch_miss_ticks > self._live_display_hold_max_ticks:
                self._set_label_if_changed(self.pitch_display, "Pitch: -- Hz (unvoiced / ambiguous)")
                self.breathiness_meter.set_metrics(hnr_db, loudness_dbfs, active=False)
        self.live_plots.update_pitch(self.pitch_times, self.pitch_history)

        hold_pitch_ui = (not pitch_ok) and (self._live_pitch_miss_ticks <= self._live_display_hold_max_ticks)

        # 2. Formant lines & vowel space update
        f1 = payload.get("f1", np.nan)
        f2 = payload.get("f2", np.nan)
        f3 = payload.get("f3", np.nan)
        if not pitch_ok:
            corrected_h1_h2_db = None

        has_any_formant = bool(
            payload.get("voiced_for_formants")
            and HAS_PARSELMOUTH
            and (np.isfinite(f1) or np.isfinite(f2) or np.isfinite(f3))
        )
        if has_any_formant:
            self._live_formant_miss_ticks = 0
            self._update_formant_lines(f1, f2, f3, update_display=True)
            self.vowel_space_plot.set_live_formants(f1, f2)
            b_res["formant_context"] = {
                "f1_hz": float(f1) if np.isfinite(f1) else None,
                "f2_hz": float(f2) if np.isfinite(f2) else None,
                "f3_hz": float(f3) if np.isfinite(f3) else None,
            }
        else:
            f1 = f2 = f3 = np.nan
            self._live_formant_miss_ticks += 1
            hold_formant_ui = self._live_formant_miss_ticks <= self._live_display_hold_max_ticks
            self._update_formant_lines(np.nan, np.nan, np.nan, update_display=not hold_formant_ui)
            if not hold_formant_ui:
                self._set_label_if_changed(self.formant_display, "F1: -- | F2: -- | F3: -- Hz")
                self.vowel_space_plot.set_live_formants(None, None)

        if not hold_pitch_ui:
            self._set_voice_metric_display(cpp_db, h1_h2_db, corrected_h1_h2_db)
        self._update_melody_meter()

        fmin_hz = float(self.settings.get("brightness_min_hz", DEFAULT_BRIGHTNESS_MIN_HZ))
        b_mode = str(self.settings.get("brightness_mode", BRIGHTNESS_MODE_VOICED))
        live_brightness_pct = None
        live_brightness_valid = False
        metric = self._effective_resonance_metric()
        ref_mode = self.ref_mode_combo.currentText()

        if metric == "delta_f":
            live_delta_f = compute_delta_f(f1, f2, f3)
            nucleus_ok, nucleus_reason = check_vowel_nucleus(
                voiced=pitch_ok,
                zcr=b_res.get("zcr"),
                sibilant_ratio=b_res.get("sibilant_energy_ratio"),
                hnr_db=hnr_db,
                cpp_db=cpp_db,
                delta_f_hz=live_delta_f,
                prev_delta_f_hz=None,
            )
            if b_res.get("clipped"):
                self._record_invalid_brightness_frame(active_speech=True, reason="Signal clipped", clipped=True)
            elif not nucleus_ok:
                self._record_invalid_brightness_frame(active_speech=True, reason=nucleus_reason or "Consonant/unvoiced")
            elif live_delta_f is None:
                self._record_invalid_brightness_frame(active_speech=True, reason="Formants unavailable")
            elif self.resonance_smoother.is_delta_f_spike(live_delta_f):
                self._record_invalid_brightness_frame(active_speech=True, reason="Formant jump (>25%)")
            else:
                self._live_brightness_miss_ticks = 0
                resolved = resolve_resonance_reference(
                    ref_mode,
                    self.baselines,
                    f1_hz=f1,
                    f2_hz=f2,
                    f3_hz=f3,
                    formant_valid=True,
                )
                ref_tag = resolved.get("tag")
                ref_hz = resolved.get("reference_hz")
                base_entry = resolved.get("entry")

                if ref_mode != "Ref: Auto (Vowel-Aware)" and ref_tag != self._last_brightness_ref_tag:
                    self._last_brightness_ref_tag = ref_tag
                    self.brightness_pct_smooth.clear()
                    self.res_shift_smooth.clear()
                elif ref_mode == "Ref: Auto (Vowel-Aware)":
                    self._last_brightness_ref_tag = ref_tag

                raw_shift_pct = (
                    compute_resonance_shift_pct(live_delta_f, ref_hz)
                    if ref_hz is not None and ref_hz > 0
                    else None
                )
                smooth_hz, shift_pct = self.resonance_smoother.push_valid(
                    live_delta_f,
                    raw_shift_pct,
                    delta_f_hz=live_delta_f,
                )
                if smooth_hz is None:
                    smooth_hz = live_delta_f
                self.brightness_hz_smooth.append(live_delta_f)
                self.brightness_raw_hz_history.append(live_delta_f)
                self.brightness_smooth_hz_history.append(smooth_hz)
                self.brightness_valid_history.append(1)

                valid_items = [v for v in self.brightness_valid_history if v is not None]
                valid_pct_txt = (
                    f"{100.0 * sum(valid_items) / len(valid_items):.0f}%"
                    if valid_items else "--%"
                )

                q_label = b_res["quality_label"] if b_res.get("valid") else "OK"
                if raw_shift_pct is not None and shift_pct is not None and ref_hz is not None and ref_hz > 0:
                    self.brightness_pct_smooth.append(raw_shift_pct)
                    self.res_shift_smooth.append(raw_shift_pct)
                    live_brightness_pct = shift_pct
                    live_brightness_valid = True
                    delta_hz = smooth_hz - float(ref_hz)

                    self.brightness_raw_pct_history.append(raw_shift_pct)
                    self.brightness_smooth_pct_history.append(shift_pct)

                    label = (
                        "Brighter" if shift_pct > 3.0
                        else "Darker" if shift_pct < -3.0
                        else "Baseline"
                    )
                    self._set_brightness_readout(
                        f"{shift_pct:+.1f}% ({label}, vs {ref_tag})\n"
                        f"ΔF {smooth_hz:.0f} Hz | {q_label}",
                        tooltip=(
                            f"Shift: {shift_pct:+.1f}% ({label}, vs {ref_tag}) | "
                            f"ΔF raw: {live_delta_f:.0f} Hz | Smoothed: {smooth_hz:.0f} Hz "
                            f"({delta_hz:+.0f} Hz vs {ref_hz:.0f} Hz) | "
                            f"Valid: {valid_pct_txt} | Quality: {q_label}"
                        ),
                    )
                    self.resonance_meter.set_value(shift_pct, active=True)
                    self._set_brightness_quality(
                        f"Ref: {ref_tag} ({label})  |  Valid: {valid_pct_txt}  |  ΔF: {live_delta_f:.0f} Hz"
                    )

                    if pitch_ok:
                        r_max = float(self.settings["resonance_range"])
                        clamped_shift = float(np.clip(shift_pct, -r_max, r_max))
                        self.scatter_history.append((clamped_shift, pitch))
                        self._update_2d_plot()
                else:
                    self.brightness_raw_pct_history.append(np.nan)
                    self.brightness_smooth_pct_history.append(np.nan)
                    self.resonance_meter.set_value(0.0, active=False)
                    status_reason = resolved.get("status", "unavailable").replace("_", " ")
                    self._set_brightness_readout(
                        f"ΔF {smooth_hz:.0f} Hz (Rel: n/a)\n"
                        f"{status_reason} | {q_label}",
                        tooltip=(
                            f"ΔF raw: {live_delta_f:.0f} Hz | Smoothed: {smooth_hz:.0f} Hz | "
                            f"Rel: n/a ({status_reason}) | Valid: {valid_pct_txt} | Quality: {q_label}"
                        ),
                    )
                    self._set_brightness_quality(
                        f"Ref: {status_reason}  |  Valid: {valid_pct_txt}  |  ΔF: {live_delta_f:.0f} Hz"
                    )

                hilo = b_res.get("high_low_ratio_db")
                slope = b_res.get("spectral_slope_db_per_khz")
                hiharm = b_res.get("high_freq_harmonic_ratio")
                fc = b_res.get("formant_context") or {}
                diag_parts = [
                    f"ΔF raw/med: {live_delta_f:.0f}/{smooth_hz:.0f} Hz",
                    f"Valid: {valid_pct_txt}",
                    f"Hi/Lo: {hilo:+.1f} dB" if hilo is not None else "Hi/Lo: -- dB",
                    f"Slope: {slope:+.2f} dB/kHz" if slope is not None else "Slope: -- dB/kHz",
                    f"Hi-Harm: {hiharm * 100:.0f}%" if hiharm is not None else "Hi-Harm: --",
                    (
                        f"F1/F2/F3: {fc['f1_hz']:.0f}/{fc['f2_hz']:.0f}/{fc['f3_hz']:.0f}"
                        if fc.get("f1_hz") and fc.get("f2_hz") and fc.get("f3_hz")
                        else "F1/F2/F3: --"
                    ),
                ]
                self._set_brightness_diagnostics("  |  ".join(diag_parts))
                self._update_brightness_graph_lines(ref_hz)
        else:
            nucleus_ok = True
            nucleus_reason = None
            if b_mode == BRIGHTNESS_MODE_VOICED:
                nucleus_ok, nucleus_reason = check_vowel_nucleus(
                    voiced=pitch_ok,
                    zcr=b_res.get("zcr"),
                    sibilant_ratio=b_res.get("sibilant_energy_ratio"),
                    hnr_db=hnr_db,
                    cpp_db=cpp_db,
                )
            if not b_res.get("valid"):
                self._record_invalid_brightness_frame(
                    active_speech=True,
                    reason=b_res.get("rejection_reason") or "Invalid",
                    clipped=bool(b_res.get("clipped")),
                )
            elif not nucleus_ok:
                self._record_invalid_brightness_frame(
                    active_speech=True,
                    reason=nucleus_reason or "Consonant/unvoiced",
                )
            else:
                self._live_brightness_miss_ticks = 0
                raw_hz = float(b_res["centroid_hz"])
                self.brightness_hz_smooth.append(raw_hz)
                resolved = resolve_brightness_reference(
                    ref_mode,
                    self.baselines,
                    f1_hz=f1,
                    f2_hz=f2,
                    formant_valid=bool(np.isfinite(f1) and np.isfinite(f2)),
                    analysis_mode=b_mode,
                )
                ref_tag = resolved.get("tag")
                ref_hz = resolved.get("reference_hz")
                base_entry = resolved.get("entry")

                if ref_mode != "Ref: Auto (Vowel-Aware)" and ref_tag != self._last_brightness_ref_tag:
                    self._last_brightness_ref_tag = ref_tag
                    self.brightness_pct_smooth.clear()
                    self.res_shift_smooth.clear()
                elif ref_mode == "Ref: Auto (Vowel-Aware)":
                    self._last_brightness_ref_tag = ref_tag

                raw_shift_pct = (
                    float(compute_relative_brightness(raw_hz, ref_hz)["relative_pct"])
                    if ref_hz is not None and ref_hz > 0
                    else None
                )
                med_hz, shift_pct = self.resonance_smoother.push_valid(raw_hz, raw_shift_pct)
                if med_hz is None:
                    med_hz = raw_hz
                self.brightness_raw_hz_history.append(raw_hz)
                self.brightness_smooth_hz_history.append(med_hz)
                self.brightness_valid_history.append(1)

                valid_items = [v for v in self.brightness_valid_history if v is not None]
                valid_pct_txt = (
                    f"{100.0 * sum(valid_items) / len(valid_items):.0f}%"
                    if valid_items else "--%"
                )

                if raw_shift_pct is not None and shift_pct is not None and ref_hz is not None and ref_hz > 0:
                    self.brightness_pct_smooth.append(raw_shift_pct)
                    self.res_shift_smooth.append(raw_shift_pct)
                    live_brightness_pct = shift_pct
                    live_brightness_valid = True
                    delta_hz = med_hz - float(ref_hz)

                    self.brightness_raw_pct_history.append(raw_shift_pct)
                    self.brightness_smooth_pct_history.append(shift_pct)

                    label = (
                        "Brighter" if shift_pct > 3.0
                        else "Darker" if shift_pct < -3.0
                        else "Baseline"
                    )
                    pitch_comp = check_pitch_comparability(
                        pitch, base_entry.get("pitch") if base_entry else None, fmin_hz=fmin_hz
                    )
                    pitch_note = " | Pitch caution" if not pitch_comp["comparable"] else ""
                    self._set_brightness_readout(
                        f"{shift_pct:+.1f}% ({label}, vs {ref_tag})\n"
                        f"{med_hz:.0f} Hz | {b_res['quality_label']}",
                        tooltip=(
                            f"Shift: {shift_pct:+.1f}% ({label}, vs {ref_tag}, {delta_hz:+.0f} Hz) | "
                            f"Raw: {raw_hz:.0f} Hz | Med: {med_hz:.0f} Hz | "
                            f"Valid: {valid_pct_txt} | Quality: {b_res['quality_label']}{pitch_note}"
                        ),
                    )
                    self.resonance_meter.set_value(shift_pct, active=True)

                    self._set_brightness_quality(
                        f"Ref: {ref_tag} ({label})  |  Valid: {valid_pct_txt}  |  "
                        f"Quality: {b_res['quality_label']}{pitch_note}"
                    )

                    if pitch_ok:
                        r_max = float(self.settings["resonance_range"])
                        clamped_shift = float(np.clip(shift_pct, -r_max, r_max))
                        self.scatter_history.append((clamped_shift, pitch))
                        self._update_2d_plot()
                else:
                    self.brightness_raw_pct_history.append(np.nan)
                    self.brightness_smooth_pct_history.append(np.nan)
                    self.resonance_meter.set_value(0.0, active=False)
                    status_reason = resolved.get("status", "unavailable").replace("_", " ")
                    self._set_brightness_readout(
                        f"{med_hz:.0f} Hz (Rel: n/a)\n"
                        f"{status_reason} | {b_res['quality_label']}",
                        tooltip=(
                            f"Raw: {raw_hz:.0f} Hz | Med: {med_hz:.0f} Hz | "
                            f"Rel: n/a ({status_reason}) | Valid: {valid_pct_txt} | "
                            f"Quality: {b_res['quality_label']}"
                        ),
                    )
                    self._set_brightness_quality(
                        f"Ref: {status_reason}  |  Valid: {valid_pct_txt}  |  Quality: {b_res['quality_label']}"
                    )

                hilo = b_res.get("high_low_ratio_db")
                slope = b_res.get("spectral_slope_db_per_khz")
                hiharm = b_res.get("high_freq_harmonic_ratio")
                fc = b_res.get("formant_context") or {}
                diag_parts = [
                    f"Raw/Med: {raw_hz:.0f}/{med_hz:.0f} Hz",
                    f"Valid: {valid_pct_txt}",
                    f"Hi/Lo: {hilo:+.1f} dB" if hilo is not None else "Hi/Lo: -- dB",
                    f"Slope: {slope:+.2f} dB/kHz" if slope is not None else "Slope: -- dB/kHz",
                    f"Hi-Harm: {hiharm * 100:.0f}%" if hiharm is not None else "Hi-Harm: --",
                    (
                        f"F1/F2/F3: {fc['f1_hz']:.0f}/{fc['f2_hz']:.0f}/{fc['f3_hz']:.0f}"
                        if fc.get("f1_hz") and fc.get("f2_hz") and fc.get("f3_hz")
                        else "F1/F2/F3: --"
                    ),
                ]
                self._set_brightness_diagnostics("  |  ".join(diag_parts))
                self._update_brightness_graph_lines(ref_hz)

        # 4. Vocal weight meter (independent of brightness failure)
        live_weight_shift = None
        live_weight_valid = False
        if not pitch_ok:
            if not hold_pitch_ui:
                self.weight_meter.set_value(0.0, active=False)
        elif weight_db is not None or corrected_h1_h2_db is not None:
            w_entry, w_tag = self._resolve_baseline(f1, f2)
            if w_entry is None and isinstance(self.baselines, dict):
                w_entry = self.baselines.get("speaking")
                w_tag = "spk" if w_entry else None
            baseline_star = (
                w_entry.get("h1_h2_star") if w_entry is not None else None
            )
            use_corrected_weight = (
                corrected_h1_h2_db is not None and baseline_star is not None
            )
            use_legacy_weight = (
                weight_db is not None
                and w_entry is not None
                and w_entry.get("weight") is not None
            )
            if not (use_corrected_weight or use_legacy_weight):
                self._set_weight_readout("Weight Est.: Calibrate first")
                self.weight_meter.set_value(0.0, active=False)
            else:
                if use_corrected_weight:
                    raw_w_shift = float(baseline_star) - corrected_h1_h2_db
                else:
                    raw_w_shift = weight_db - float(w_entry["weight"])
                self.weight_shift_smooth.append(raw_w_shift)
                weight_shift = float(np.mean(self.weight_shift_smooth))
                live_weight_shift = weight_shift
                live_weight_valid = bool(use_corrected_weight)

                w_label = (
                    "Heavier" if weight_shift > 1.5
                    else "Lighter" if weight_shift < -1.5
                    else "Baseline"
                )
                self._set_weight_readout(
                    f"Weight Est.: {weight_shift:+.1f} dB ({w_label}, vs {w_tag})"
                )
                self.weight_meter.set_value(weight_shift, active=True)

        if hasattr(self, "drills_tab_widget"):
            self.drills_tab_widget.on_live_frame({
                "dt_s": self.update_interval_ms / 1000.0,
                "paused": bool(self._echo_suppress_vad or self._is_pitch_pipe_active()),
                "valid_voiced": bool(pitch_ok),
                "pitch_hz": pitch,
                "brightness_pct": live_brightness_pct,
                "brightness_valid": live_brightness_valid,
                "weight_shift_db": live_weight_shift,
                "weight_valid": live_weight_valid,
                "f1_hz": f1,
                "f2_hz": f2,
                "formant_valid": bool(np.isfinite(f1) and np.isfinite(f2)),
            })
            self._capture_tier2_practice_delta()

    def plot_spectrogram(self, recent_audio):
        if recent_audio is None or len(recent_audio) == 0:
            return
        added = self.spec_ring_buffer.append_audio(recent_audio)
        if added > 0:
            self.live_plots.update_spectrogram(
                self.spec_ring_buffer.buffer, self.display_seconds, self.max_freq
            )

    # --- Past Recordings Tab Methods ---

    def _plot_ab_comparison(self, stats_a, stats_b):
        """Overlay normalized pitch contours for A/B analytical comparison."""
        self.rec_ax.clear()
        self.rec_ax.set_facecolor(self._diagram_background_rgba("surface"))
        plotted = False
        for label, stats, color in (
            ("A", stats_a, "#4cc9f0"),
            ("B", stats_b, "#f72585"),
        ):
            times = stats.get("contour_times")
            pitches = stats.get("contour_pitches")
            if not times or not pitches:
                continue
            t_arr = np.asarray(times, dtype=np.float32)
            p_arr = np.asarray([np.nan if p is None else p for p in pitches], dtype=np.float32)
            if np.any(np.isfinite(p_arr)):
                self.rec_ax.plot(t_arr, p_arr, label=label, color=color, linewidth=2.0)
                plotted = True
        if not plotted:
            self._clear_clip_contour("No voiced pitch contour available for comparison")
            return
        self.rec_ax.set_title("Aligned A/B Pitch Comparison")
        self.rec_ax.set_xlabel("Time (s)")
        self.rec_ax.set_ylabel("Pitch (Hz)")
        self.rec_ax.grid(True, linestyle="--", alpha=0.25)
        self.rec_ax.legend()
        for spine in self.rec_ax.spines.values():
            spine.set_color(self.theme_colors["border"])
        self._apply_matplotlib_text_style(self.rec_ax)
        self.rec_canvas.draw_idle()
        self._plot_advanced_comparison(stats_a, stats_b)

    def _update_advanced_analysis(self, stats):
        self._active_recording_stats = stats if isinstance(stats, dict) else {}
        self.segmentation_list.clear()
        analysis = self._active_recording_stats.get("speech_analysis", {})
        segments = analysis.get("vowel_segments", []) if isinstance(analysis, dict) else []
        for segment in segments:
            label = segment.get("vowel") or "unknown"
            accepted = "accepted" if segment.get("accepted") else "rejected/unclassified"
            item = QListWidgetItem(
                f"{segment.get('start_s', 0):.2f}–{segment.get('end_s', 0):.2f}s  "
                f"{label}  {accepted}  "
                f"classification {segment.get('classification_reliability', 0):.2f}"
            )
            item.setData(Qt.UserRole, segment)
            self.segmentation_list.addItem(item)
        if not segments:
            self.segmentation_status.setText(
                "No vowel candidates were stored. Older clips remain viewable but require "
                "re-analysis for segmentation and formant tracks."
            )
        else:
            self.segmentation_status.setText(
                f"Detected {len(segments)} candidate vowel region(s); "
                f"{sum(bool(item.get('accepted')) for item in segments)} matched calibrated references. "
                "Unknown/rejected candidates are retained for inspection."
            )
        self._plot_selected_formant_analysis()
        self._refresh_target_profile_controls()
        if segments:
            self.segmentation_list.setCurrentRow(0)
        else:
            self._plot_vowel_transition(None)
        self._plot_advanced_comparison()
        self._plot_coupling()

    @staticmethod
    def _boolean_runs(values):
        values = list(values)
        runs = []
        if not values:
            return runs
        start = 0
        current = bool(values[0])
        for index in range(1, len(values) + 1):
            if index == len(values) or bool(values[index]) != current:
                runs.append((start, index, current))
                if index < len(values):
                    start, current = index, bool(values[index])
        return runs

    def _coupling_entries_for_scope(self):
        scope = self.coupling_scope_combo.currentData()
        include_excluded = self.coupling_include_excluded_checkbox.isChecked()
        if scope == "selected":
            entry = next(
                (
                    item for item in self._all_recording_entries
                    if item.get("path") == self.selected_recording_path
                ),
                None,
            )
            return [entry] if entry else [], True
        if scope == "filtered":
            entries = []
            for index in range(self.recordings_list.count()):
                data = self.recordings_list.item(index).data(Qt.UserRole)
                if isinstance(data, dict):
                    entries.append(data)
            return entries, include_excluded
        entries = [
            item for item in self._all_recording_entries
            if (item.get("stats") or {}).get("session_id") == self.practice_session_id
        ]
        return entries, include_excluded

    def _plot_coupling(self):
        if not hasattr(self, "coupling_figure"):
            return
        entries, include_excluded = self._coupling_entries_for_scope()
        frames = frames_from_clip_entries(entries, include_excluded=include_excluded)
        result = coupling_frames(frames)
        axes = self.coupling_axes
        self.coupling_figure.set_facecolor(self._diagram_background_rgba("background"))
        text_color = self.theme_colors["text"]
        border_color = self.theme_colors["border"]
        weight, loudness = result["weight"], result["loudness"]
        for axis in axes:
            axis.clear()
            axis.set_facecolor(self._diagram_background_rgba("surface"))
            axis.axvspan(
                float(self.settings.get("target_pitch_min", 165)),
                float(self.settings.get("target_pitch_max", 255)),
                color="#4cc9f0", alpha=0.12, label="Pitch target",
            )
            axis.grid(True, alpha=0.2, color=border_color)
            axis.set_xlabel("Pitch (Hz)", color=text_color)
            axis.tick_params(colors=text_color)
            for spine in axis.spines.values():
                spine.set_color(border_color)
        axes[0].set_ylabel("Formant-corrected H1*-H2* (dB)", color=text_color)
        axes[1].set_ylabel("Loudness (dBFS)", color=text_color)
        if weight["n"]:
            axes[0].scatter(weight["pitch_hz"], weight["h1_h2_star_db"], s=14, alpha=0.7)
            if weight["n"] >= 20 and weight["linear_slope"] is not None:
                x = np.asarray(weight["pitch_hz"], dtype=float)
                trend_x = np.linspace(float(np.min(x)), float(np.max(x)), 50)
                axes[0].plot(
                    trend_x,
                    weight["linear_slope"] * trend_x + weight["linear_intercept"],
                    color="#ff9f1c", linewidth=1.5, label="Linear trend",
                )
        else:
            msg = (
                "Formant-corrected H1*-H2* unavailable\n(Praat-Parselmouth not installed)."
                if not HAS_PARSELMOUTH
                else "No valid formant-corrected weight frames in this scope."
            )
            axes[0].text(
                0.5, 0.5, msg,
                ha="center", va="center", color=text_color, transform=axes[0].transAxes,
            )
        if loudness["n"]:
            axes[1].scatter(
                loudness["pitch_hz"], loudness["loudness_dbfs"],
                s=14, alpha=0.7,
            )
            if loudness["n"] >= 20 and loudness["linear_slope"] is not None:
                x = np.asarray(loudness["pitch_hz"], dtype=float)
                trend_x = np.linspace(float(np.min(x)), float(np.max(x)), 50)
                axes[1].plot(
                    trend_x,
                    loudness["linear_slope"] * trend_x + loudness["linear_intercept"],
                    color="#ff9f1c", linewidth=1.5, label="Linear trend",
                )
        else:
            axes[1].text(
                0.5, 0.5, "No valid voiced pitch + loudness frames in this scope.",
                ha="center", va="center", color=text_color, transform=axes[1].transAxes,
            )
        axes[0].set_title(f"Pitch vs. Vocal Weight (n={weight['n']})", color=text_color)
        axes[1].set_title(f"Pitch vs. Loudness (n={loudness['n']})", color=text_color)
        for axis in axes:
            if len(axis.get_legend_handles_labels()[0]):
                axis.legend(loc="best", fontsize=8)
            self._apply_matplotlib_text_style(axis)
        scope_name = self.coupling_scope_combo.currentText()
        weight_readout = (
            f"rho={weight['spearman_rho']:.2f}"
            if weight["spearman_rho"] is not None else "rho unavailable (n < 20)"
        )
        loudness_readout = (
            f"rho={loudness['spearman_rho']:.2f}"
            if loudness["spearman_rho"] is not None else "rho unavailable (n < 20)"
        )
        self.coupling_status_label.setText(
            f"{scope_name}: {len(entries)} clip(s); valid corrected-weight frames "
            f"{weight['n']} ({weight_readout}), valid voiced-loudness frames "
            f"{loudness['n']} ({loudness_readout}). "
            "The pitch target is shaded; no loudness target is configured. "
            "The target vocal-weight shift uses a separate proxy and is not overlaid "
            "on corrected H1*-H2*."
            + (
                " Formant-corrected weight is unavailable because Praat-Parselmouth "
                "is not installed." if not HAS_PARSELMOUTH else ""
            )
        )
        self.coupling_figure.tight_layout()
        self.coupling_canvas.draw_idle()

    def _plot_selected_formant_analysis(self):
        if not hasattr(self, "formant_track_figure"):
            return
        tracks = self._active_recording_stats.get("formant_tracks", {})
        times = tracks.get("times_s", [])
        raw = tracks.get("raw", {})
        smoothed = tracks.get("smoothed", {})
        bandwidths = tracks.get("bandwidth_hz", {})
        self.formant_track_figure.clear()
        self.formant_track_figure.set_facecolor(self._diagram_background_rgba("background"))
        self._formant_track_ax = None
        self._formant_playhead_line = None
        self._formant_region_patch = None
        axis = self.formant_track_figure.add_subplot(111)
        axis.set_facecolor(self._diagram_background_rgba("surface"))
        text_color = self.theme_colors["text"]
        border = self.theme_colors["border"]
        if not times or not raw:
            axis.text(
                0.5, 0.5,
                "Continuous formant data unavailable (Praat may be missing, or this is an older clip).",
                ha="center", va="center", color=text_color, transform=axis.transAxes,
            )
            analysis = self._active_recording_stats.get("speech_analysis", {})
            message = analysis.get("formant_error") if isinstance(analysis, dict) else None
            self.formant_track_status.setText(
                f"No formant track data is available: {message or 'this older clip has no stored tracks.'}"
            )
            self._apply_matplotlib_text_style(axis)
            self.formant_track_canvas.draw_idle()
            return
        self._formant_track_ax = axis

        name = self.formant_track_combo.currentText().lower()
        x = np.asarray(times, dtype=np.float64)
        drew_track = False
        if self.show_voicing_regions_checkbox.isChecked():
            voiced = tracks.get("voiced", [])
            active = tracks.get("speech_active", [])
            hop = float(tracks.get("hop_seconds", 0.0))
            if not hop:
                hop = float(np.median(np.diff(x))) if len(x) > 1 else 0.01
            for start, end, state in self._boolean_runs(voiced):
                if state:
                    left = max(0.0, x[start] - hop / 2.0)
                    right = x[min(end - 1, len(x) - 1)] + hop / 2.0
                    axis.axvspan(left, right, color="#06d6a0", alpha=0.07, linewidth=0)
            for start, end, state in self._boolean_runs(active):
                if state and not any(
                    start >= v_start and end <= v_end and v_state
                    for v_start, v_end, v_state in self._boolean_runs(voiced)
                ):
                    left = max(0.0, x[start] - hop / 2.0)
                    right = x[min(end - 1, len(x) - 1)] + hop / 2.0
                    axis.axvspan(left, right, color="#ff9f1c", alpha=0.06, linewidth=0)

        for enabled, series, color, label in (
            (self.show_raw_formant_checkbox.isChecked(), raw.get(name), "#4cc9f0", f"{name.upper()} raw"),
            (self.show_smoothed_formant_checkbox.isChecked(), smoothed.get(name), "#f72585", f"{name.upper()} smoothed"),
        ):
            if not enabled or series is None:
                continue
            y = np.asarray([np.nan if value is None else value for value in series], dtype=np.float64)
            if np.any(np.isfinite(y)):
                axis.plot(x[:len(y)], y, color=color, linewidth=1.3 if "raw" in label else 2.0,
                          alpha=0.65 if "raw" in label else 0.95, label=label)
                drew_track = True

        if self.show_vowel_boundaries_checkbox.isChecked():
            speech_analysis = self._active_recording_stats.get("speech_analysis", {})
            for segment in speech_analysis.get("vowel_segments", []):
                color = "#06d6a0" if segment.get("accepted") else "#ff9f1c"
                axis.axvline(segment.get("start_s", 0), color=color, alpha=0.55, linewidth=0.8)
                axis.axvline(segment.get("end_s", 0), color=color, alpha=0.55, linewidth=0.8)

        if self.show_bandwidth_checkbox.isChecked() and bandwidths.get(name):
            bandwidth = np.asarray([
                np.nan if value is None else value for value in bandwidths[name]
            ], dtype=np.float64)
            if np.any(np.isfinite(bandwidth)):
                band_axis = axis.twinx()
                band_axis.plot(x[:len(bandwidth)], bandwidth, color="#ff9f1c",
                               linewidth=1.0, alpha=0.75, label=f"B{name[1:]} bandwidth")
                band_axis.set_ylabel("Bandwidth (Hz)", color="#ff9f1c")
                band_axis.tick_params(axis="y", colors="#ff9f1c")
                drew_track = True

        if self.show_reliability_checkbox.isChecked():
            quality = tracks.get("formant_reliability", [])
            if quality:
                quality_axis = axis.twinx()
                quality_axis.spines["right"].set_position(("outward", 46))
                quality_axis.plot(
                    x[:len(quality)], np.asarray(quality, dtype=np.float64),
                    color="#a78bfa", linewidth=1.0, alpha=0.8, label="Formant quality heuristic",
                )
                quality_axis.set_ylim(0, 1)
                quality_axis.set_ylabel("Quality heuristic (not probability)", color="#a78bfa")
                quality_axis.tick_params(axis="y", colors="#a78bfa")
                drew_track = True

        if not drew_track:
            axis.text(0.5, 0.5, "No valid values for the selected formant.",
                      ha="center", va="center", color=text_color, transform=axis.transAxes)
        axis.set_xlabel("Recording time (s)", color=text_color)
        axis.set_ylabel(f"{name.upper()} frequency (Hz)", color=text_color)
        axis.set_title("Raw and Smoothed Formant Track", color=text_color)
        axis.tick_params(colors=text_color)
        axis.grid(True, linestyle="--", alpha=0.25)
        for spine in axis.spines.values():
            spine.set_color(border)
        if axis.lines:
            axis.legend(loc="upper left")
        self._formant_playhead_line = axis.axvline(
            0.0, color="#ffd166", linewidth=1.6, linestyle="-", zorder=6, visible=False
        )
        self._formant_region_patch = axis.axvspan(
            0.0, 0.0, facecolor="#ffd166", alpha=0.16, zorder=1, visible=False
        )
        self._apply_matplotlib_text_style(axis)
        self.formant_track_status.setText(
            "Missing estimates are gaps, not zeros. Reliability uses frame voicing, level, "
            "bandwidth and formant plausibility; smoothing does not fill rejected frames."
        )
        self.formant_track_figure.tight_layout()
        self._sync_playhead_and_region_artists(redraw=False)
        self.formant_track_canvas.draw_idle()

    def _on_vowel_segment_selected(self, index):
        item = self.segmentation_list.item(index) if index >= 0 else None
        segment = item.data(Qt.UserRole) if item is not None else None
        self._plot_vowel_transition(segment)

    def _plot_vowel_transition(self, segment):
        if not hasattr(self, "vowel_trajectory_figure"):
            return
        self.vowel_trajectory_figure.clear()
        self.vowel_trajectory_figure.set_facecolor(self._diagram_background_rgba("background"))
        axis = self.vowel_trajectory_figure.add_subplot(111)
        axis.set_facecolor(self._diagram_background_rgba("surface"))
        text_color = self.theme_colors["text"]
        tracks = self._active_recording_stats.get("formant_tracks", {})
        if not segment or not tracks:
            axis.text(0.5, 0.5, "No selected vowel trajectory is available.",
                      ha="center", va="center", color=text_color, transform=axis.transAxes)
            self.transition_details.setText("Select a candidate segment to inspect its trajectory.")
            self._apply_matplotlib_text_style(axis)
            self.vowel_trajectory_canvas.draw_idle()
            return
        indices = segment.get("frames", [])
        f1_values = tracks.get("raw", {}).get("f1", [])
        f2_values = tracks.get("raw", {}).get("f2", [])
        points = [
            (float(f2_values[i]), float(f1_values[i]))
            for i in indices
            if i < len(f1_values) and i < len(f2_values)
            and f1_values[i] is not None and f2_values[i] is not None
        ]
        if points:
            x, y = zip(*points)
            axis.plot(x, y, "-o", color="#4cc9f0", markersize=3, linewidth=1.4)
            axis.scatter([x[0]], [y[0]], color="#06d6a0", label="Onset")
            axis.scatter([x[-1]], [y[-1]], color="#f72585", label="Offset")
            axis.scatter([segment["f2_center_hz"]], [segment["f1_center_hz"]],
                         color="#ff9f1c", marker="D", label="Stable center")
            label = segment.get("vowel")
            baseline_key = {"/a/": "vowel_a", "/i/": "vowel_i", "/u/": "vowel_u"}.get(label)
            reference = self.baselines.get(baseline_key, {}) if baseline_key else {}
            if reference.get("f1") and reference.get("f2"):
                axis.scatter([reference["f2"]], [reference["f1"]],
                             marker="x", s=70, color="#a78bfa", label="Calibrated reference")
            axis.legend()
            axis.invert_xaxis()
            axis.invert_yaxis()
        else:
            axis.text(0.5, 0.5, "Formant trajectory contains no valid F1/F2 samples.",
                      ha="center", va="center", color=text_color, transform=axis.transAxes)
        axis.set_xlabel("F2 (Hz)", color=text_color)
        axis.set_ylabel("F1 (Hz)", color=text_color)
        axis.set_title(f"Vowel trajectory: {segment.get('vowel') or 'unknown'}",
                       color=text_color)
        axis.tick_params(colors=text_color)
        axis.grid(True, linestyle="--", alpha=0.25)
        axis.spines["bottom"].set_color(self.theme_colors["border"])
        axis.spines["left"].set_color(self.theme_colors["border"])
        self._apply_matplotlib_text_style(axis)
        self.vowel_trajectory_figure.tight_layout()
        self.vowel_trajectory_canvas.draw_idle()
        def display_hz(value):
            return f"{float(value):.0f}" if isinstance(value, (int, float)) and np.isfinite(value) else "--"

        self.transition_details.setText(
            f"{segment.get('start_s', 0):.2f}–{segment.get('end_s', 0):.2f} s "
            f"({segment.get('duration_s', 0):.2f} s) | "
            f"label: {segment.get('vowel') or 'unknown'} "
            f"(reference match score {segment.get('classification_reliability', 0):.2f}) | "
            f"formant quality heuristic {segment.get('measurement_reliability', 0):.2f} | "
            f"F1 onset/center/offset: {display_hz(segment.get('f1_onset_hz'))}/"
            f"{display_hz(segment.get('f1_center_hz'))}/{display_hz(segment.get('f1_offset_hz'))} Hz | "
            f"F2 onset/center/offset: {display_hz(segment.get('f2_onset_hz'))}/"
            f"{display_hz(segment.get('f2_center_hz'))}/{display_hz(segment.get('f2_offset_hz'))} Hz | "
            f"rejection: {segment.get('rejection_reason') or 'none'}"
        )

    def _recording_frames(self, path):
        metadata = self._load_clip_stats(path) or {}
        frames = metadata.get("measurement_frames", [])
        return metadata, frames if isinstance(frames, list) else []

    def _alignment_anchors(self):
        mode = self.alignment_mode_combo.currentText()
        if mode == "Manual anchors":
            return self.manual_alignment_anchors, "manual"
        if mode == "Automatic (MFCC-DTW)":
            if not self.alignment_result:
                return [], "automatic alignment not calculated"
            return self.manual_alignment_anchors, self.alignment_result.get("status", "")
        return [], "original timeline"

    def _plot_advanced_comparison(self, stats_a=None, stats_b=None):
        if not hasattr(self, "comparison_figure"):
            return
        path_a, path_b = self.ab_paths.get("A"), self.ab_paths.get("B")
        if stats_a is None:
            stats_a = self._load_clip_stats(path_a) if path_a else None
        if stats_b is None:
            stats_b = self._load_clip_stats(path_b) if path_b else None
        self.comparison_figure.clear()
        self.comparison_figure.set_facecolor(self._diagram_background_rgba("background"))
        axis = self.comparison_figure.add_subplot(111)
        axis.set_facecolor(self._diagram_background_rgba("surface"))
        if not isinstance(stats_a, dict) or not isinstance(stats_b, dict):
            axis.text(0.5, 0.5, "Set two recordings (A and B) in Past Recordings.",
                      ha="center", va="center", color=self.theme_colors["text"],
                      transform=axis.transAxes)
            self.alignment_status.setText("A/B comparison requires two recordings.")
            self._apply_matplotlib_text_style(axis)
            self.comparison_canvas.draw_idle()
            return
        frames_a = stats_a.get("measurement_frames", [])
        frames_b = stats_b.get("measurement_frames", [])
        if not frames_a or not frames_b:
            axis.text(0.5, 0.5, "Frame measurements unavailable; older clips can be re-analyzed.",
                      ha="center", va="center", color=self.theme_colors["text"],
                      transform=axis.transAxes)
            self._apply_matplotlib_text_style(axis)
            self.comparison_canvas.draw_idle()
            return
        metric = self.comparison_metric_combo.currentData()
        times_a = np.asarray([frame.get("timestamp_s", np.nan) for frame in frames_a], dtype=np.float64)
        times_b = np.asarray([frame.get("timestamp_s", np.nan) for frame in frames_b], dtype=np.float64)
        values_a = [frame.get(metric) for frame in frames_a]
        values_b = [frame.get(metric) for frame in frames_b]
        mode = self.alignment_mode_combo.currentText()
        anchors, alignment_status = self._alignment_anchors()
        x_a = times_a.copy()
        x_b = times_b.copy()
        map_a_to_b = None
        if mode == "Manual anchors":
            try:
                map_a_to_b = manual_alignment_map(times_a, anchors)
                x_b = manual_alignment_map(times_b, [(b, a) for a, b in anchors])
            except ValueError as exc:
                self.alignment_status.setText(str(exc))
                axis.text(0.5, 0.5, str(exc), ha="center", va="center",
                          color=self.theme_colors["text"], transform=axis.transAxes)
                self.comparison_canvas.draw_idle()
                return
        elif mode == "Automatic (MFCC-DTW)":
            try:
                map_a_to_b = manual_alignment_map(times_a, anchors)
                x_b = manual_alignment_map(times_b, [(b, a) for a, b in anchors])
            except (TypeError, ValueError):
                self.alignment_status.setText(
                    "Automatic alignment is unavailable or has no usable anchors."
                )
                axis.text(0.5, 0.5, "Automatic alignment is unavailable or unreliable.",
                          ha="center", va="center", color=self.theme_colors["text"],
                          transform=axis.transAxes)
                self.comparison_canvas.draw_idle()
                return

        comparable_mask_a = np.ones(len(frames_a), dtype=bool)
        comparable_mask_b = np.ones(len(frames_b), dtype=bool)
        if metric in ("f1_hz", "f2_hz", "f3_hz"):
            # Formants are compared only for frames with the same calibrated vowel label.
            if map_a_to_b is None:
                comparable_mask_a = np.asarray([
                    bool(frame.get("vowel")) for frame in frames_a
                ])
                comparable_mask_b = np.asarray([
                    bool(frame.get("vowel")) for frame in frames_b
                ])
            else:
                comparable_mask_a[:] = False
                comparable_mask_b[:] = False
                for index, mapped_time in enumerate(map_a_to_b):
                    if not np.isfinite(mapped_time):
                        continue
                    nearest = int(np.argmin(np.abs(times_b - mapped_time)))
                    label_a = frames_a[index].get("vowel")
                    label_b = frames_b[nearest].get("vowel")
                    if label_a and label_a == label_b and abs(times_b[nearest] - mapped_time) <= 0.06:
                        comparable_mask_a[index] = True
                        comparable_mask_b[nearest] = True

        for label, x_data, frame_values, mask, color in (
            ("A", x_a, values_a, comparable_mask_a, "#4cc9f0"),
            ("B", x_b, values_b, comparable_mask_b, "#f72585"),
        ):
            y = np.asarray([
                np.nan if value is None or isinstance(value, str) or not np.isfinite(value)
                else (1.0 if value is True else 0.0 if value is False else float(value))
                for value in frame_values
            ], dtype=np.float64)
            y[~mask[:len(y)]] = np.nan
            if metric in ("target_zone", "validity"):
                axis.step(x_data[:len(y)], y, where="mid", label=label, color=color, linewidth=1.6)
            else:
                axis.plot(x_data[:len(y)], y, label=label, color=color, linewidth=1.6)
        if map_a_to_b is None:
            map_a_to_b = times_a
        paired_differences = []
        for index, mapped_time in enumerate(map_a_to_b):
            if not np.isfinite(mapped_time) or index >= len(frames_a):
                continue
            nearest = int(np.argmin(np.abs(times_b - mapped_time)))
            if abs(times_b[nearest] - mapped_time) > 0.06:
                continue
            if metric in ("f1_hz", "f2_hz", "f3_hz"):
                label_a = frames_a[index].get("vowel")
                if not label_a or label_a != frames_b[nearest].get("vowel"):
                    continue
            value_a = frames_a[index].get(metric)
            value_b = frames_b[nearest].get(metric)
            if value_a is None or value_b is None:
                continue
            if isinstance(value_a, str) or isinstance(value_b, str):
                continue
            if not np.isfinite(value_a) or not np.isfinite(value_b):
                continue
            paired_differences.append(float(value_b) - float(value_a))
        if metric in ("target_zone", "validity"):
            axis.set_ylim(-0.15, 1.15)
            axis.set_yticks([0, 1], labels=["No / invalid", "Yes / valid"])
        axis.set_title(
            f"A/B: {self.comparison_metric_combo.currentText()} "
            f"({mode.lower()})",
            color=self.theme_colors["text"],
        )
        axis.set_xlabel("A recording time (s)" if mode != "Original timeline" else "Recording time (s)",
                        color=self.theme_colors["text"])
        axis.set_ylabel(self.comparison_metric_combo.currentText(), color=self.theme_colors["text"])
        axis.tick_params(colors=self.theme_colors["text"])
        axis.grid(True, linestyle="--", alpha=0.25)
        axis.legend()
        for spine in axis.spines.values():
            spine.set_color(self.theme_colors["border"])
        self._apply_matplotlib_text_style(axis)
        if metric in ("f1_hz", "f2_hz", "f3_hz") and not np.any(comparable_mask_a):
            self.alignment_status.setText(
                "No corresponding calibrated vowel frames found; formant overlays are withheld."
            )
        else:
            status_text = (
                f"{alignment_status}. Formants are restricted to matching classified vowel frames."
                if metric in ("f1_hz", "f2_hz", "f3_hz")
                else str(alignment_status)
            )
            if paired_differences:
                status_text += (
                    f" Matched frames: {len(paired_differences)}; "
                    f"median B−A: {float(np.median(paired_differences)):+.2f}."
                )
            if metric in (
                "brightness_voiced_hz", "brightness_whole_speech_hz",
                "brightness_relative_pct", "spectral_high_low_ratio_db", "spectral_slope_db_per_khz",
            ):
                meth_a = stats_a.get("brightness_methodology") or {}
                meth_b = stats_b.get("brightness_methodology") or {}
                if (
                    meth_a.get("version") != meth_b.get("version")
                    or meth_a.get("fmin_hz") != meth_b.get("fmin_hz")
                    or meth_a.get("fmax_hz") != meth_b.get("fmax_hz")
                ):
                    status_text += " Warning: A and B used different brightness methodologies/bands."
            self.alignment_status.setText(status_text)
        self.comparison_figure.tight_layout()
        self.comparison_canvas.draw_idle()

    def _add_manual_alignment_anchor(self):
        pair = (self.anchor_a_spin.value(), self.anchor_b_spin.value())
        if pair in self.manual_alignment_anchors:
            return
        proposed = sorted(self.manual_alignment_anchors + [pair])
        if len(proposed) > 1:
            try:
                manual_alignment_map([pair[0] for pair in proposed], proposed)
            except ValueError as exc:
                QMessageBox.warning(self, "Invalid Alignment Anchor", str(exc))
                return
        self.manual_alignment_anchors = proposed
        self._refresh_alignment_anchor_list()
        self.alignment_mode_combo.setCurrentText("Manual anchors")
        self._plot_advanced_comparison()

    def _remove_manual_alignment_anchor(self):
        row = self.anchor_list.currentRow()
        if 0 <= row < len(self.manual_alignment_anchors):
            self.manual_alignment_anchors.pop(row)
            self._refresh_alignment_anchor_list()
            self._plot_advanced_comparison()

    def _select_alignment_anchor(self, row):
        if 0 <= row < len(self.manual_alignment_anchors):
            self.anchor_a_spin.setValue(self.manual_alignment_anchors[row][0])
            self.anchor_b_spin.setValue(self.manual_alignment_anchors[row][1])

    def _refresh_alignment_anchor_list(self):
        self.anchor_list.clear()
        for a_time, b_time in self.manual_alignment_anchors:
            self.anchor_list.addItem(f"A {a_time:.2f}s  →  B {b_time:.2f}s")

    def _start_automatic_alignment(self):
        path_a, path_b = self.ab_paths.get("A"), self.ab_paths.get("B")
        if not path_a or not path_b or not os.path.exists(path_a) or not os.path.exists(path_b):
            self.alignment_status.setText("Set two existing recordings before automatic alignment.")
            return
        if self.alignment_worker is not None and self.alignment_worker.isRunning():
            return
        self.auto_align_button.setEnabled(False)
        self.alignment_status.setText("Calculating MFCC-DTW alignment in a worker thread...")
        worker = AlignmentWorker(path_a, path_b)
        worker.alignment_ready.connect(self._on_automatic_alignment_ready)
        worker.alignment_failed.connect(self._on_automatic_alignment_failed)
        worker.finished.connect(lambda: self.auto_align_button.setEnabled(True))
        self.alignment_worker = worker
        worker.start()

    def _start_aligned_playback(self):
        path_a, path_b = self.ab_paths.get("A"), self.ab_paths.get("B")
        if not path_a or not path_b or not os.path.exists(path_a) or not os.path.exists(path_b):
            self.alignment_status.setText("Set two existing recordings before aligned playback.")
            return
        anchors, status = self._alignment_anchors()
        if len(anchors) < 2:
            self.alignment_status.setText(
                "Choose automatic alignment or add at least two manual anchor pairs first."
            )
            return
        if self.alignment_mode_combo.currentText() == "Automatic (MFCC-DTW)" and (
            not self.alignment_result or not self.alignment_result.get("reliable")
        ):
            answer = QMessageBox.question(
                self, "Low-Reliability Alignment",
                "Automatic MFCC alignment reports low similarity. Play this alignment anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        self.aligned_play_button.setEnabled(False)
        self.alignment_status.setText(f"Preparing alternating aligned playback ({status})...")
        worker = AlignedPlaybackWorker(path_a, path_b, anchors)
        worker.playback_ready.connect(self._on_aligned_playback_ready)
        worker.playback_failed.connect(self._on_aligned_playback_failed)
        worker.finished.connect(lambda: self.aligned_play_button.setEnabled(True))
        self.aligned_playback_worker = worker
        worker.start()

    def _on_aligned_playback_ready(self, data, sample_rate):
        self.alignment_status.setText(
            "Playback alternates aligned A then B segments; B was time-stretched and originals were unchanged."
        )
        self._start_audio_playback(data, sample_rate)

    def _on_aligned_playback_failed(self, message):
        self.recent_processing_errors.append(f"Aligned playback: {message}")
        self.alignment_status.setText(f"Aligned playback failed: {message}")

    def _on_automatic_alignment_ready(self, path_a, path_b, result):
        if (path_a, path_b) != (self.ab_paths.get("A"), self.ab_paths.get("B")):
            return
        self.alignment_result = result
        self.manual_alignment_anchors = self._compress_alignment_anchors(
            result.get("anchors", [])
        )
        self._refresh_alignment_anchor_list()
        self.alignment_mode_combo.setCurrentText("Automatic (MFCC-DTW)")
        self.alignment_status.setText(
            f"MFCC-DTW normalized mean cost: {result['normalized_mean_cost']:.3f}; "
            f"{result['status']}. This cost is not a probability."
        )
        self._plot_advanced_comparison()

    def _on_automatic_alignment_failed(self, message):
        self.recent_processing_errors.append(f"Automatic alignment: {message}")
        self.alignment_status.setText(f"Automatic alignment failed: {message}")

    @staticmethod
    def _compress_alignment_anchors(anchors, maximum=30):
        monotonic = []
        for pair in anchors:
            a_time, b_time = float(pair[0]), float(pair[1])
            if monotonic and (a_time <= monotonic[-1][0] or b_time <= monotonic[-1][1]):
                continue
            monotonic.append((a_time, b_time))
        if len(monotonic) > maximum:
            indices = np.linspace(0, len(monotonic) - 1, maximum, dtype=int)
            monotonic = [monotonic[index] for index in indices]
        return monotonic

    def refresh_repeatability(self):
        if not hasattr(self, "repeatability_summary"):
            return
        recordings = []
        if os.path.isdir(self.recordings_dir):
            for filename in os.listdir(self.recordings_dir):
                if not filename.lower().endswith(".wav"):
                    continue
                path = os.path.join(self.recordings_dir, filename)
                metadata = self._load_clip_stats(path)
                if not metadata or metadata.get("analysis_status") in ("pending", "failed"):
                    continue
                if normalize_clip_metadata(metadata).get("exclude_from_trends", False):
                    continue
                row = {
                    key: metadata.get(key)
                    for key in (
                        "session_id", "input_device_name", "input_device_index",
                        "sample_rate", "processing_signature", "calibration_version",
                        "brightness_mode",
                        "avg_pitch", "avg_res_pct",
                        "brightness_voiced_median_hz", "brightness_whole_speech_median_hz",
                        "brightness_relative_median_pct",
                        "avg_f1", "avg_f2",
                        "avg_hnr_db", "avg_cpp_db", "target_pct",
                        "valid_frame_percentage", "noise_floor_dbfs",
                    )
                }
                row["recording_id"] = os.path.splitext(filename)[0]
                consistency = metadata.get("consistency", {})
                if isinstance(consistency, dict):
                    row["resonance_consistency_pct"] = consistency.get("variation_pct")
                recordings.append(row)
        summary = summarize_repeatability(recordings)
        self.repeatability_session_combo.blockSignals(True)
        selected = self.repeatability_session_combo.currentData()
        self.repeatability_session_combo.clear()
        for session in summary["sessions"]:
            self.repeatability_session_combo.addItem(
                f"{session['session_id']} ({session['recording_count']} clips)",
                session["session_id"],
            )
        if selected:
            index = self.repeatability_session_combo.findData(selected)
            if index >= 0:
                self.repeatability_session_combo.setCurrentIndex(index)
        self.repeatability_session_combo.blockSignals(False)

        lines = [
            "Measurements below summarize sessions; they do not label change as progress or regression.",
            f"Session groups: {len(summary['sessions'])}",
            f"Groups excluded from condition-matched comparisons: "
            f"{summary['excluded_condition_mismatch_count']}",
            "",
            "Between-session medians and median absolute deviations (MAD):",
        ]
        for metric, values in summary["between_session"].items():
            lines.append(
                f"  {metric}: median {values['session_median']:.2f}; "
                f"between-session MAD {values['between_session_mad']:.2f}; "
                f"{values['comparable_session_count']} comparable sessions across "
                f"{values.get('condition_group_count', 1)} condition group(s)"
            )
            for group_index, group in enumerate(values.get("condition_groups", []), start=1):
                lines.append(
                    f"    group {group_index}: median {group['session_median']:.2f}, "
                    f"MAD {group['between_session_mad']:.2f}, "
                    f"{group['comparable_session_count']} sessions; "
                    f"noise floor tolerance {group['noise_floor_filter_db'] or 'unknown'} dB"
                )
        selected_id = self.repeatability_session_combo.currentData()
        selected_session = next(
            (session for session in summary["sessions"] if session["session_id"] == selected_id),
            None,
        )
        if selected_session:
            lines.extend([
                "",
                f"Selected session {selected_id}: {selected_session['recording_count']} recording(s); "
                f"condition consistency: "
                f"{'matched' if selected_session['conditions_consistent_within_session'] else 'unknown/mixed'}",
                f"  median valid voiced frames: "
                f"{selected_session['median_valid_frame_percentage'] if selected_session['median_valid_frame_percentage'] is not None else 'n/a'}",
                f"  median estimated noise floor (non-speech frames): "
                f"{selected_session['median_noise_floor_dbfs'] if selected_session['median_noise_floor_dbfs'] is not None else 'n/a'} dBFS",
            ])
            lines.extend(
                f"  {metric}: {value:.2f}"
                for metric, value in selected_session["metrics"].items()
            )
        if not recordings:
            lines.append("No analyzed recording metadata is available yet.")
        lines.append(
            "Condition matching uses microphone identity, sample rate, processing signature and "
            "calibration fingerprint; older recordings without this metadata are not assumed comparable."
        )
        self.repeatability_summary.setPlainText("\n".join(lines))

    def _clear_clip_contour(self, message):
        self._rec_playhead_line = None
        self._rec_region_patch = None
        self.rec_ax.clear()
        self.rec_ax.set_facecolor(self._diagram_background_rgba("surface"))
        self.rec_ax.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            color=self.theme_colors["text"],
            transform=self.rec_ax.transAxes,
        )
        self.rec_ax.set_xticks([])
        self.rec_ax.set_yticks([])
        for spine in self.rec_ax.spines.values():
            spine.set_color(self.theme_colors["border"])
        self._apply_matplotlib_text_style(self.rec_ax)
        self.rec_canvas.draw_idle()

    def _plot_clip_contour(self, stats):
        times = stats.get("contour_times")
        pitches = stats.get("contour_pitches")
        if not times or not pitches:
            self._clear_clip_contour("No pitch contour saved for this older clip")
            return

        t_arr = np.array(times, dtype=np.float32)
        p_arr = np.array([np.nan if p is None else p for p in pitches], dtype=np.float32)
        if not np.any(np.isfinite(p_arr)):
            self._clear_clip_contour("No voiced pitch detected in this clip")
            return

        self.rec_ax.clear()
        self.rec_ax.set_facecolor(self._diagram_background_rgba("surface"))

        p_min = self.settings["pitch_min"]
        p_max = self.settings["pitch_max"]
        if self.settings["show_target_zones"]:
            tp_min = self.settings["target_pitch_min"]
            tp_max = self.settings["target_pitch_max"]
            self.rec_ax.axhspan(tp_min, tp_max, facecolor="#06d6a0", alpha=0.16, zorder=1)

        self.rec_ax.plot(t_arr, p_arr, color="#00b4d8", linewidth=2.2, zorder=3)

        final_start = stats.get("final_start_t")
        if final_start is not None:
            end_mask = t_arr >= final_start
            if np.any(end_mask):
                self.rec_ax.plot(
                    t_arr[end_mask], p_arr[end_mask], color="#ff9f1c", linewidth=2.8, zorder=4
                )

        all_notes = ["C2", "G2", "C3", "G3", "C4", "G4", "C5", "G5"]
        all_freqs = librosa.note_to_hz(all_notes)
        vis_notes = [(n, f) for n, f in zip(all_notes, all_freqs) if p_min <= f <= p_max]
        self.rec_ax.set_yscale("log")
        self.rec_ax.set_ylim(p_min, p_max)
        self.rec_ax.set_xlim(0, max(float(t_arr[-1]), 0.5))
        self.rec_ax.set_yticks([f for _, f in vis_notes])
        self.rec_ax.set_yticklabels([n for n, _ in vis_notes])
        self.rec_ax.minorticks_off()
        self.rec_ax.set_xlabel("Time (s) — click to seek, drag to select loop region")
        self.rec_ax.set_ylabel("Pitch")
        self.rec_ax.tick_params(colors=self.theme_colors["text"])
        self.rec_ax.xaxis.label.set_color(self.theme_colors["text"])
        self.rec_ax.yaxis.label.set_color(self.theme_colors["text"])
        for spine in self.rec_ax.spines.values():
            spine.set_color(self.theme_colors["border"])
        self.rec_ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        self._rec_playhead_line = self.rec_ax.axvline(
            0.0, color="#ffd166", linewidth=1.6, linestyle="-", zorder=6, visible=False
        )
        self._rec_region_patch = self.rec_ax.axvspan(
            0.0, 0.0, facecolor="#ffd166", alpha=0.16, zorder=1, visible=False
        )
        self._apply_matplotlib_text_style(self.rec_ax)
        self.rec_figure.tight_layout()
        self._sync_playhead_and_region_artists(redraw=False)
        self.rec_canvas.draw_idle()

    def _selected_clip_duration_s(self):
        stats = getattr(self, "_active_recording_stats", None) or {}
        dur = stats.get("duration")
        if isinstance(dur, (int, float)) and np.isfinite(dur) and dur > 0:
            return float(dur)
        times = stats.get("contour_times")
        if isinstance(times, list) and times:
            try:
                return max(0.0, float(times[-1]))
            except (TypeError, ValueError):
                pass
        path = getattr(self, "selected_recording_path", None)
        if path and os.path.exists(path):
            try:
                return float(sf.info(path).duration)
            except Exception:
                pass
        return float(getattr(self, "_active_playback_dur_s", 0.0) or 0.0)

    def _update_playback_pos_label(self, pos_s=None):
        if not hasattr(self, "rec_playback_pos_label"):
            return
        dur = self._active_playback_dur_s if self._active_playback_dur_s > 0 else self._selected_clip_duration_s()
        cur = 0.0 if pos_s is None else max(0.0, min(float(pos_s), dur if dur > 0 else float(pos_s)))
        region_txt = ""
        if self._loop_region is not None:
            r0, r1 = self._loop_region
            region_txt = f"  |  Region: {r0:.2f}–{r1:.2f}s"
        self.rec_playback_pos_label.setText(f"{cur:.2f}s / {dur:.2f}s{region_txt}")

    def _sync_playhead_and_region_artists(self, redraw=True):
        t_pos = self._playhead_time_s
        for line in (self._rec_playhead_line, self._formant_playhead_line):
            if line is None:
                continue
            if t_pos is not None and np.isfinite(t_pos):
                line.set_xdata([float(t_pos), float(t_pos)])
                line.set_visible(True)
            else:
                line.set_visible(False)

        region = self._loop_region
        for patch in (self._rec_region_patch, self._formant_region_patch):
            if patch is None:
                continue
            if region is not None and region[1] > region[0]:
                x0, x1 = float(region[0]), float(region[1])
                xy = np.array(
                    [[x0, 0.0], [x0, 1.0], [x1, 1.0], [x1, 0.0], [x0, 0.0]],
                    dtype=float,
                )
                patch.set_xy(xy)
                patch.set_visible(True)
            else:
                patch.set_visible(False)

        if hasattr(self, "rec_clear_region_button"):
            self.rec_clear_region_button.setEnabled(region is not None)
        self._update_playback_pos_label(t_pos)
        if redraw:
            if hasattr(self, "rec_canvas"):
                self.rec_canvas.draw_idle()
            if hasattr(self, "formant_track_canvas") and self._formant_track_ax is not None:
                self.formant_track_canvas.draw_idle()

    def _on_plot_mouse_press(self, event, source):
        if getattr(event, "button", None) != 1 or event.xdata is None:
            return
        ax = self.rec_ax if source == "rec" else self._formant_track_ax
        if ax is None or event.inaxes != ax:
            return
        dur = self._selected_clip_duration_s()
        if dur <= 0:
            return
        t0 = float(np.clip(event.xdata, 0.0, dur))
        self._plot_drag_state = {"source": source, "start_t": t0, "current_t": t0}

    def _on_plot_mouse_move(self, event, source):
        state = self._plot_drag_state
        if not state or state.get("source") != source or event.xdata is None:
            return
        dur = self._selected_clip_duration_s()
        if dur <= 0:
            return
        t1 = float(np.clip(event.xdata, 0.0, dur))
        state["current_t"] = t1
        if abs(t1 - state["start_t"]) >= 0.08:
            self._loop_region = (min(state["start_t"], t1), max(state["start_t"], t1))
            self._sync_playhead_and_region_artists(redraw=True)

    def _on_plot_mouse_release(self, event, source):
        state = self._plot_drag_state
        if not state or state.get("source") != source:
            return
        self._plot_drag_state = None
        dur = self._selected_clip_duration_s()
        if dur <= 0:
            return
        end_t = (
            float(np.clip(event.xdata, 0.0, dur))
            if event.xdata is not None
            else state["current_t"]
        )
        start_t = state["start_t"]
        if abs(end_t - start_t) >= 0.08:
            r0, r1 = min(start_t, end_t), max(start_t, end_t)
            self._loop_region = (r0, r1)
            self._playhead_time_s = r0
            if (
                isinstance(self.playback_thread, InteractivePlaybackThread)
                and self.playback_thread.isRunning()
            ):
                self.playback_thread.set_loop_region(r0, r1, self._loop_enabled)
                self.playback_thread.seek(r0)
            self._sync_playhead_and_region_artists(redraw=True)
        else:
            self._seek_selected_clip(start_t)

    def _seek_selected_clip(self, time_s):
        dur = self._selected_clip_duration_s()
        if dur <= 0:
            return
        target = float(np.clip(time_s, 0.0, dur))
        self._playhead_time_s = target
        self._sync_playhead_and_region_artists(redraw=True)
        if (
            isinstance(self.playback_thread, InteractivePlaybackThread)
            and self.playback_thread.isRunning()
        ):
            self.playback_thread.seek(target)

    def _on_playback_speed_toggled(self, checked):
        speed = 0.75 if checked else 1.0
        self._playback_speed = speed
        self.rec_speed_button.setText("0.75×" if checked else "1.0×")
        if (
            isinstance(self.playback_thread, InteractivePlaybackThread)
            and self.playback_thread.isRunning()
            and self._active_playback_path
            and os.path.exists(self._active_playback_path)
        ):
            resume_pos = float(self._playhead_time_s or 0.0)
            self._start_recording_playback(
                self._active_playback_path, start_time_s=resume_pos
            )

    def _on_loop_region_toggled(self, checked):
        self._loop_enabled = bool(checked)
        if (
            isinstance(self.playback_thread, InteractivePlaybackThread)
            and self.playback_thread.isRunning()
        ):
            if self._loop_region is not None:
                self.playback_thread.set_loop_region(
                    self._loop_region[0], self._loop_region[1], self._loop_enabled
                )
            else:
                self.playback_thread.set_loop_region(None, None, False)

    def clear_loop_region(self):
        self._loop_region = None
        if (
            isinstance(self.playback_thread, InteractivePlaybackThread)
            and self.playback_thread.isRunning()
        ):
            self.playback_thread.set_loop_region(None, None, False)
        self._sync_playhead_and_region_artists(redraw=True)

    def _load_clip_stats(self, wav_path):
        meta_path = os.path.splitext(wav_path)[0] + ".json"
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    metadata = json.load(f)
                return metadata if isinstance(metadata, dict) else None
            except Exception:
                return None
        return None

    def _selected_input_device_name(self):
        if self.p is None:
            return None
        try:
            device_index = self.settings.get("input_device_index")
            _, info = resolve_input_device(self.p, device_index)
            return str(info.get("name", ""))
        except Exception:
            return None

    def _selected_input_device_signature(self):
        if self.p is None:
            return normalize_device_signature(None, "", self.sample_rate)
        try:
            device_index = self.settings.get("input_device_index")
            _, info = resolve_input_device(self.p, device_index)
            host_api = self.p.get_host_api_info_by_index(
                int(info.get("hostApi", 0))
            )
            return signature_from_device_info(
                dict(info), str(host_api.get("name", ""))
            )
        except Exception as exc:
            self.recent_processing_errors.append(
                f"Microphone profile identity: {exc}"
            )
            return normalize_device_signature(
                self._selected_input_device_name(), "", self.sample_rate
            )

    @staticmethod
    def _processing_signature(settings):
        keys = (
            "pitch_min", "pitch_max", "formant_ceiling",
            "formant_smoothing_frames", "analysis_frame_ms", "analysis_hop_ms",
            "formant_time_step_ms", "formant_window_ms",
            "formant_pre_emphasis_hz", "formant_count",
            "minimum_formant_reliability", "noise_gate_threshold",
            "brightness_min_hz", "brightness_max_hz", "brightness_mode",
            "active_target_profile", "target_pitch_min", "target_pitch_max",
            "target_res_min", "target_res_max", "target_weight_min", "target_weight_max",
        )
        values = {key: settings.get(key) for key in keys}
        values["brightness_methodology_version"] = BRIGHTNESS_METHODOLOGY_VERSION
        return hashlib.sha256(
            json.dumps(values, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

    def _write_recording_metadata(self, wav_path, updates):
        if not wav_path or not os.path.exists(wav_path):
            QMessageBox.warning(self, "Recording Error", "The selected clip no longer exists.")
            return None

        meta_path = os.path.splitext(wav_path)[0] + ".json"
        try:
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    metadata = json.load(f)
                if not isinstance(metadata, dict):
                    raise ValueError("Recording metadata must be a JSON object.")
            else:
                metadata = {}
            metadata.update(updates)
            metadata = sanitize_for_strict_json(metadata)
            atomic_write_json(meta_path, metadata)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(
                self, "Recording Error", f"Could not update clip metadata:\n{exc}"
            )
            return None
        return metadata

    def _update_recording_item(self, wav_path, metadata):
        norm = normalize_clip_metadata(metadata)
        for entry in self._all_recording_entries:
            if entry.get("path") == wav_path:
                entry["stats"] = metadata
                entry["favorite"] = bool(metadata.get("favorite", False))
                entry["tags"] = norm["tags"]
                entry["source"] = norm["source"]
                entry["exclude_from_trends"] = norm["exclude_from_trends"]
                break
        for index in range(self.recordings_list.count()):
            item = self.recordings_list.item(index)
            data = item.data(Qt.UserRole)
            if isinstance(data, dict) and data.get("path") == wav_path:
                data["stats"] = metadata
                data["favorite"] = bool(metadata.get("favorite", False))
                data["tags"] = norm["tags"]
                data["source"] = norm["source"]
                data["exclude_from_trends"] = norm["exclude_from_trends"]
                item.setData(Qt.UserRole, data)
                item.setText(self._recording_item_text(data))
                break
        self._rebuild_tag_filter_chips()

    def _recording_item_text(self, data):
        favorite = "★ " if data.get("favorite") else ""
        meta = normalize_clip_metadata(data.get("stats") or {})
        badges = []
        if meta["source"] == "imported":
            badges.append("[Imported]")
        elif meta["source"] == "manual":
            badges.append("[Manual]")
        if meta["exclude_from_trends"]:
            badges.append("[Ref]")
        for t in meta["tags"][:4]:
            badges.append(f"#{t}")
        badge_str = ("  " + " ".join(badges)) if badges else ""
        return (
            favorite
            + data.get("base_label", os.path.basename(data.get("path", "")))
            + badge_str
            + self._format_stats_inline(data.get("stats"))
        )

    def _save_selected_notes(self):
        if self.selected_recording_path is None:
            return
        metadata = self._write_recording_metadata(
            self.selected_recording_path,
            {"notes": self.notes_edit.toPlainText()},
        )
        if metadata is not None:
            self._update_recording_item(self.selected_recording_path, metadata)

    def _export_selected(self, format_name):
        if not self.selected_recording_path:
            return
        wav_path = self.selected_recording_path
        metadata = self._load_clip_stats(wav_path) or {}
        default_name = os.path.splitext(os.path.basename(wav_path))[0]
        if format_name == "csv":
            path, _ = QFileDialog.getSaveFileName(
                self, "Export Recording CSV", default_name + ".csv",
                "CSV Files (*.csv)"
            )
            if not path:
                return
            frames = metadata.get("measurement_frames")
            if not isinstance(frames, list) or not frames:
                frames = [{"timestamp_s": None}]
            columns = [
                "timestamp_s", "f0_hz", "pitch_reliability",
                "f1_hz", "f2_hz", "f3_hz",
                "raw_f1_hz", "raw_f2_hz", "raw_f3_hz",
                "smoothed_f1_hz", "smoothed_f2_hz", "smoothed_f3_hz",
                "b1_hz", "b2_hz", "b3_hz", "formant_reliability",
                "hnr_db", "cpp_db", "h1_h2_db", "loudness_dbfs",
                "brightness_voiced_hz", "brightness_whole_speech_hz",
                "brightness_relative_pct", "brightness_speaking_relative_pct",
                "brightness_delta_hz", "brightness_quality",
                "brightness_valid", "brightness_clipped",
                "spectral_high_low_ratio_db", "spectral_slope_db_per_khz",
                "high_freq_harmonic_ratio",
                "resonance_pct", "weight_shift_db", "vowel",
                "vowel_classification_reliability", "voiced", "speech_active",
                "formant_valid", "target_zone", "target_pitch", "target_resonance",
                "target_weight", "target_hnr", "target_cpp", "target_consistency",
                "consistency_variation_pct", "validity",
            ]
            try:
                with open(path, "w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
                    writer.writeheader()
                    for frame in frames:
                        writer.writerow({key: ("" if frame.get(key) is None else frame.get(key))
                                         for key in columns})
            except OSError as exc:
                QMessageBox.warning(self, "Export Error", f"Could not write CSV:\n{exc}")
                return
        else:
            path, _ = QFileDialog.getSaveFileName(
                self, "Export Recording JSON", default_name + ".json",
                "JSON Files (*.json)"
            )
            if not path:
                return
            payload = {
                "session_metadata": {
                    "exported_at": datetime.now().isoformat(),
                    "application": "VoiceTrain",
                },
                "recording_metadata": metadata,
                "brightness_methodology": metadata.get("brightness_methodology"),
                "recording": {"wav_path": wav_path, "basename": os.path.basename(wav_path)},
                "calibration": self.baselines,
                "user_targets": {
                    key: self.settings.get(key)
                    for key in (
                        "target_pitch_min", "target_pitch_max",
                        "target_res_min", "target_res_max",
                        "target_weight_min", "target_weight_max",
                        "target_melody_min", "target_melody_max",
                    )
                },
                "processing_settings": copy.deepcopy(self.settings),
            }
            try:
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, indent=2, ensure_ascii=False)
            except OSError as exc:
                QMessageBox.warning(self, "Export Error", f"Could not write JSON:\n{exc}")
                return
        QMessageBox.information(self, "Export Complete", f"Exported:\n{path}")

    def _save_favorite(self, favorite):
        if self._updating_recording_details or self.selected_recording_path is None:
            return
        metadata = self._write_recording_metadata(
            self.selected_recording_path, {"favorite": bool(favorite)}
        )
        if metadata is not None:
            self._update_recording_item(self.selected_recording_path, metadata)

    def _update_save_mode(self, dont_save):
        if dont_save:
            self.rec_status_label.setText("Warm-up mode: clips will not be saved.")
        else:
            self.refresh_recordings_list()

    def _format_stats_inline(self, stats):
        if not stats:
            return ""
        parts = []
        if "avg_pitch" in stats:
            parts.append(f"Pitch: {stats['avg_pitch']:.0f} Hz ({stats.get('avg_note', '')})")
        if "pitch_range_st" in stats:
            parts.append(f"Span: {stats['pitch_range_st']:.1f} st")
        if "final_direction" in stats:
            arrow = {"Rising": "↗", "Falling": "↘", "Flat": "→"}.get(stats["final_direction"], "")
            parts.append(f"End: {arrow} {stats['final_direction']}")
        if "brightness_voiced_median_hz" in stats:
            parts.append(f"Bright: {stats['brightness_voiced_median_hz']:.0f} Hz")
        if "avg_res_pct" in stats:
            parts.append(f"Shift: {stats['avg_res_pct']:+.1f}%")
        if "avg_hnr_db" in stats:
            parts.append(f"HNR: {stats['avg_hnr_db']:.1f} dB")
        if "target_pct" in stats:
            parts.append(f"Target: {stats['target_pct']:.0f}%")
        return "  |  " + "  |  ".join(parts) if parts else ""

    def _on_recordings_selection_changed(self):
        selected_items = self.recordings_list.selectedItems()
        count = len(selected_items)
        has_any = count > 0
        has_single = count == 1 and self.selected_recording_path is not None
        if hasattr(self, "batch_reanalyze_button"):
            self.batch_reanalyze_button.setEnabled(
                has_any and self._batch_worker is None
            )
            self.batch_reanalyze_button.setText(
                f"Batch Re-analyze ({count})" if count > 1 else "Batch Re-analyze"
            )
        if hasattr(self, "batch_export_csv_button"):
            self.batch_export_csv_button.setEnabled(has_any)
        if hasattr(self, "trim_clip_button"):
            self.trim_clip_button.setEnabled(has_single)
        if hasattr(self, "rec_delete_button"):
            self.rec_delete_button.setText(
                f"Delete Selected ({count})" if count > 1 else "Delete Selected"
            )

    def _save_exclude_from_trends(self, excluded):
        if self._updating_recording_details or self.selected_recording_path is None:
            return
        metadata = self._write_recording_metadata(
            self.selected_recording_path,
            {"exclude_from_trends": bool(excluded)},
        )
        if metadata is not None:
            self._update_recording_item(self.selected_recording_path, metadata)
            self._apply_recordings_filter()
            self.refresh_trends()
            self.refresh_repeatability()

    def _on_preset_tag_toggled(self, checked):
        if self._updating_recording_details or self.selected_recording_path is None:
            return
        stats = self._load_clip_stats(self.selected_recording_path) or {}
        existing = normalize_tags(stats.get("tags"))
        preset_lower = {p.lower() for p in PRESET_TAGS}
        custom_tags = [t for t in existing if t.lower() not in preset_lower]
        selected_presets = [
            tag_name
            for tag_name, cb in self.preset_tag_checkboxes.items()
            if cb.isChecked()
        ]
        merged = normalize_tags(selected_presets + custom_tags)
        self._apply_tags_to_selected_clip(merged)

    def _save_clip_tags_from_input(self):
        if self.selected_recording_path is None:
            return
        raw = [part.strip() for part in self.clip_tags_edit.text().split(",")]
        merged = normalize_tags(raw)
        self._apply_tags_to_selected_clip(merged)

    def _apply_tags_to_selected_clip(self, tags):
        if self.selected_recording_path is None:
            return
        metadata = self._write_recording_metadata(
            self.selected_recording_path, {"tags": tags}
        )
        if metadata is not None:
            self._updating_recording_details = True
            self.clip_tags_edit.setText(", ".join(tags))
            for tag_name, cb in self.preset_tag_checkboxes.items():
                cb.setChecked(tag_name in tags)
            self._updating_recording_details = False
            self._update_recording_item(self.selected_recording_path, metadata)

    def _on_recording_selected(self, current, previous):
        prev_path = self.selected_recording_path
        self._updating_recording_details = True
        if current is None:
            self.selected_recording_path = None
            self._loop_region = None
            self._playhead_time_s = None
            self._active_playback_dur_s = 0.0
            self.favorite_checkbox.setChecked(False)
            self.favorite_checkbox.setEnabled(False)
            self.exclude_trends_checkbox.setChecked(False)
            self.exclude_trends_checkbox.setEnabled(False)
            for cb in self.preset_tag_checkboxes.values():
                cb.setChecked(False)
                cb.setEnabled(False)
            self.clip_tags_edit.clear()
            self.clip_tags_edit.setEnabled(False)
            self.clip_tags_apply_button.setEnabled(False)
            self.derive_profile_button.setEnabled(False)
            self.trim_clip_button.setEnabled(False)
            self.notes_edit.clear()
            self.notes_edit.setEnabled(False)
            self.save_notes_button.setEnabled(False)
            self.export_csv_button.setEnabled(False)
            self.export_json_button.setEnabled(False)
            self.rec_details_label.setText("Select a recording to view detailed statistics.")
            self._clear_clip_contour("Select a recording to view its pitch contour")
            self._update_advanced_analysis({})
            self._sync_playhead_and_region_artists(redraw=False)
            self._updating_recording_details = False
            self._on_recordings_selection_changed()
            return

        data = current.data(Qt.UserRole)
        self.selected_recording_path = (
            data.get("path") if isinstance(data, dict) else None
        )
        if self.selected_recording_path != prev_path:
            self._loop_region = None
            self._playhead_time_s = 0.0
        stats = data.get("stats") if isinstance(data, dict) else None
        stats = stats if isinstance(stats, dict) else {}
        norm = normalize_clip_metadata(stats)
        has_sel = self.selected_recording_path is not None
        self.favorite_checkbox.setEnabled(has_sel)
        self.favorite_checkbox.setChecked(bool(stats.get("favorite", False)))
        self.exclude_trends_checkbox.setEnabled(has_sel)
        self.exclude_trends_checkbox.setChecked(bool(norm["exclude_from_trends"]))
        for tag_name, cb in self.preset_tag_checkboxes.items():
            cb.setEnabled(has_sel)
            cb.setChecked(tag_name in norm["tags"])
        self.clip_tags_edit.setEnabled(has_sel)
        self.clip_tags_edit.setText(", ".join(norm["tags"]))
        self.clip_tags_apply_button.setEnabled(has_sel)
        self.derive_profile_button.setEnabled(has_sel)
        self.notes_edit.setEnabled(has_sel)
        self.notes_edit.setPlainText(str(stats.get("notes", "")))
        self.save_notes_button.setEnabled(has_sel)
        self.export_csv_button.setEnabled(has_sel)
        self.export_json_button.setEnabled(has_sel)
        self._updating_recording_details = False
        self._on_recordings_selection_changed()

        if stats.get("analysis_status") == "pending":
            self.rec_details_label.setText("Clip analysis is running...")
            self._clear_clip_contour("Clip analysis is running...")
            self._update_advanced_analysis({})
            return
        if stats.get("analysis_status") == "failed":
            self.rec_details_label.setText(
                f"Clip analysis failed: {stats.get('analysis_error', 'unknown error')}"
            )
            self._clear_clip_contour("Clip analysis failed")
            self._update_advanced_analysis({})
            return
        if "contour_pitches" not in stats:
            self.rec_details_label.setText("No statistics saved for this older clip.")
            self._clear_clip_contour("No pitch contour saved for this older clip")
            self._update_advanced_analysis(stats)
            return

        self._plot_clip_contour(stats)
        self._update_advanced_analysis(stats)

        lines = []
        if "avg_pitch" in stats:
            hz_range = (
                f"{stats['pitch_p10']:.0f}–{stats['pitch_p90']:.0f} Hz"
                if "pitch_p10" in stats and "pitch_p90" in stats
                else "--"
            )
            st_span = (
                f" ({stats['pitch_range_st']:.1f} st)"
                if "pitch_range_st" in stats
                else ""
            )
            lines.append(
                f"Pitch: {stats['avg_pitch']:.1f} Hz ({stats.get('avg_note', '--')}) "
                f" |  10th–90th Range: {hz_range}{st_span}"
            )

        melody_parts = []
        if "melody_st" in stats:
            melody_parts.append(f"Melody SD: {stats['melody_st']:.2f} st")
        if "rising_count" in stats and "falling_count" in stats:
            melody_parts.append(
                f"Contours: {stats['rising_count']} rising / {stats['falling_count']} falling"
            )
        if "final_direction" in stats:
            slope = stats.get("final_slope_st_s", 0.0)
            melody_parts.append(
                f"Sentence Ending: {stats['final_direction']} ({slope:+.1f} st/s)"
            )
        if melody_parts:
            lines.append("  |  ".join(melody_parts))

        formant_parts = []
        if "avg_f1" in stats:
            formant_parts.append(f"F1: {stats['avg_f1']:.0f} Hz")
        if "avg_f2" in stats:
            formant_parts.append(f"F2: {stats['avg_f2']:.0f} Hz")
        if "avg_f3" in stats:
            formant_parts.append(f"F3: {stats['avg_f3']:.0f} Hz")
        if formant_parts:
            lines.append(f"Median Formants: {'  |  '.join(formant_parts)}")

        b_parts = []
        if "brightness_voiced_median_hz" in stats:
            mad_v = stats.get("brightness_voiced_mad_hz")
            mad_txt = f" (±{mad_v:.0f} Hz)" if mad_v is not None else ""
            b_parts.append(f"Voiced Brightness: {stats['brightness_voiced_median_hz']:.0f} Hz{mad_txt}")
        if "brightness_whole_speech_median_hz" in stats:
            b_parts.append(f"Whole-Speech: {stats['brightness_whole_speech_median_hz']:.0f} Hz")
        if "brightness_relative_median_pct" in stats:
            delta_hz = stats.get("brightness_delta_median_hz")
            d_txt = f" ({delta_hz:+.0f} Hz)" if delta_hz is not None else ""
            vowel_txt = f" [{stats['brightness_matched_vowel']}]" if stats.get("brightness_matched_vowel") else ""
            b_parts.append(f"Relative Shift: {stats['brightness_relative_median_pct']:+.1f}%{d_txt}{vowel_txt}")
        elif "brightness_speaking_relative_median_pct" in stats:
            b_parts.append(
                f"Relative Shift (vs spk): {stats['brightness_speaking_relative_median_pct']:+.1f}%"
            )
        if "brightness_voiced_valid_pct" in stats:
            b_parts.append(f"Valid Brightness: {stats['brightness_voiced_valid_pct']:.0f}%")
        if b_parts:
            lines.append("  |  ".join(b_parts))
        meth = stats.get("brightness_methodology")
        if isinstance(meth, dict):
            lines.append(
                f"Brightness Methodology: {meth.get('version', '--')} "
                f"({meth.get('fmin_hz', 300):.0f}–{meth.get('fmax_hz', 4000):.0f} Hz, "
                f"mode={meth.get('mode', '--')})"
            )

        rw_parts = []
        if "avg_res_pct" in stats:
            rw_parts.append(f"Avg Brightness Shift: {stats['avg_res_pct']:+.1f}% vs. baseline")
        if "avg_weight_db" in stats:
            rw_parts.append(f"Weight Est.: {stats['avg_weight_db']:+.1f} dB")
        if "avg_cpp_db" in stats:
            rw_parts.append(f"Avg CPP: {stats['avg_cpp_db']:.1f} dB")
        if "avg_h1_h2_db" in stats:
            rw_parts.append(f"Avg H1-H2: {stats['avg_h1_h2_db']:+.1f} dB")
        if "avg_hnr_db" in stats:
            rw_parts.append(f"Breathiness (HNR): {stats['avg_hnr_db']:.1f} dB")
        if "target_pct" in stats:
            rw_parts.append(f"In Target: {stats['target_pct']:.1f}%")
        if rw_parts:
            lines.append("  |  ".join(rw_parts))

        consistency = stats.get("consistency")
        if isinstance(consistency, dict):
            c_parts = []
            if consistency.get("valid_frame_count") is not None:
                c_parts.append(f"Valid resonance frames: {consistency['valid_frame_count']}")
            if consistency.get("variation_pct") is not None:
                c_parts.append(
                    f"Median deviation: {consistency['variation_pct']:+.1f}%"
                )
            if consistency.get("target_percentage") is not None:
                c_parts.append(
                    f"In resonance target: {consistency['target_percentage']:.1f}%"
                )
            if c_parts:
                lines.append("  |  ".join(c_parts))
        drift = stats.get("drift")
        if isinstance(drift, dict) and drift.get("within_phrase_drift") is not None:
            lines.append(
                f"Resonance drift: {drift['drift_direction']} "
                f"({drift['within_phrase_drift']:+.1f}% overall)"
            )
        if "valid_frame_percentage" in stats:
            lines.append(
                f"Valid voiced-frame percentage: {stats['valid_frame_percentage']:.1f}%"
            )

        self.rec_details_label.setText("\n".join(lines) if lines else "No voiced frames detected.")

    def _rebuild_tag_filter_chips(self):
        if not hasattr(self, "rec_tag_chips_layout"):
            return
        all_tags = []
        seen = set()
        for entry in self._all_recording_entries:
            for tag in entry.get("tags", ()):
                low = tag.lower()
                if low not in seen:
                    seen.add(low)
                    all_tags.append(tag)
        self._active_filter_tags = {t for t in self._active_filter_tags if t.lower() in seen}

        while self.rec_tag_chips_layout.count():
            item = self.rec_tag_chips_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._tag_chip_buttons.clear()

        if not all_tags:
            self.rec_tag_chips_widget.setVisible(False)
            return

        self.rec_tag_chips_widget.setVisible(True)
        lbl = QLabel("Tags:")
        self.rec_tag_chips_layout.addWidget(lbl)
        for tag in sorted(all_tags, key=str.lower):
            btn = QPushButton(f"#{tag}")
            btn.setCheckable(True)
            btn.setChecked(tag in self._active_filter_tags)
            btn.toggled.connect(
                lambda checked, t=tag: self._on_tag_chip_toggled(t, checked)
            )
            self.rec_tag_chips_layout.addWidget(btn)
            self._tag_chip_buttons[tag] = btn
        self.rec_tag_chips_layout.addStretch()

    def _on_tag_chip_toggled(self, tag, checked):
        if checked:
            self._active_filter_tags.add(tag)
        else:
            self._active_filter_tags.discard(tag)
        self._apply_recordings_filter()

    def _apply_recordings_filter(self):
        if not hasattr(self, "recordings_list"):
            return
        selected_path = self.selected_recording_path
        query = (
            self.rec_search_edit.text() if hasattr(self, "rec_search_edit") else ""
        )
        fav_only = (
            self.rec_fav_filter_checkbox.isChecked()
            if hasattr(self, "rec_fav_filter_checkbox")
            else False
        )
        source_filter = (
            self.rec_source_filter_combo.currentData()
            if hasattr(self, "rec_source_filter_combo")
            else "all"
        )
        date_window = (
            self.rec_date_filter_combo.currentData()
            if hasattr(self, "rec_date_filter_combo")
            else "all"
        )
        filtered = filter_recording_entries(
            self._all_recording_entries,
            query=query,
            favorites_only=fav_only,
            source_filter=source_filter,
            required_tags=self._active_filter_tags,
            date_filter=date_window,
        )
        self.recordings_list.blockSignals(True)
        self.recordings_list.clear()
        selected_item = None
        for data in filtered:
            item = QListWidgetItem(self._recording_item_text(data))
            item.setData(Qt.UserRole, data)
            self.recordings_list.addItem(item)
            if data.get("path") == selected_path:
                selected_item = item
        if selected_item is not None:
            self.recordings_list.setCurrentItem(selected_item)
        elif self.recordings_list.count() > 0:
            self.recordings_list.setCurrentRow(0)
        self.recordings_list.blockSignals(False)
        self._on_recording_selected(self.recordings_list.currentItem(), None)
        total = len(self._all_recording_entries)
        shown = len(filtered)
        if hasattr(self, "rec_status_label"):
            if shown == total:
                self.rec_status_label.setText(f"Saved clips: {total}")
            else:
                self.rec_status_label.setText(f"Showing {shown} of {total} clips")
        self._plot_coupling()

    def refresh_recordings_list(self):
        selected_path = self.selected_recording_path
        self._all_recording_entries = []
        if not os.path.isdir(self.recordings_dir):
            self.last_recording_path = None
            self.recordings_list.blockSignals(True)
            self.recordings_list.clear()
            self.recordings_list.blockSignals(False)
            self._rebuild_tag_filter_chips()
            self._on_recording_selected(None, None)
            self.refresh_trends()
            self.refresh_repeatability()
            self._refresh_practice_calendar()
            return

        def _wav_sort_key(fname):
            p = os.path.join(self.recordings_dir, fname)
            try:
                mt = os.path.getmtime(p)
            except OSError:
                mt = 0.0
            parts = fname.replace(".wav", "").split("_", 1)
            stamp_key = parts[1] if len(parts) > 1 else fname
            return (mt, stamp_key, fname)

        files = sorted(
            (f for f in os.listdir(self.recordings_dir) if f.endswith(".wav")),
            key=_wav_sort_key,
            reverse=True,
        )
        self.last_recording_path = None
        for fname in files:
            path = os.path.join(self.recordings_dir, fname)
            stats = self._load_clip_stats(path)
            stats_dict = stats or {}
            norm = normalize_clip_metadata(stats_dict)

            if self.last_recording_path is None and norm["source"] != "imported":
                self.last_recording_path = path

            if "duration" in stats_dict:
                dur_str = f"{stats_dict['duration']:.1f}s"
            else:
                try:
                    dur_str = f"{sf.info(path).duration:.1f}s"
                except Exception:
                    dur_str = "?s"

            parts = fname.replace(".wav", "").split("_")
            if len(parts) >= 3 and parts[0] in ("rec", "man", "imp"):
                try:
                    dt = datetime.strptime(f"{parts[1]}_{parts[2]}", "%Y%m%d_%H%M%S")
                    base_label = f"{dt.strftime('%Y-%m-%d %H:%M:%S')} ({dur_str})"
                except ValueError:
                    base_label = f"{fname} ({dur_str})"
            else:
                base_label = f"{fname} ({dur_str})"

            try:
                mtime = os.path.getmtime(path)
            except OSError:
                mtime = None
            ts_dt = datetime.fromtimestamp(mtime) if mtime is not None else None
            ts_str = ts_dt.strftime("%Y-%m-%d %H:%M:%S") if ts_dt is not None else ""

            self._all_recording_entries.append(
                {
                    "path": path,
                    "stats": stats_dict,
                    "base_label": base_label,
                    "favorite": bool(stats_dict.get("favorite", False)),
                    "tags": norm["tags"],
                    "source": norm["source"],
                    "exclude_from_trends": norm["exclude_from_trends"],
                    "mtime": mtime,
                    "timestamp_dt": ts_dt,
                    "timestamp_str": ts_str,
                }
            )

        if self.last_recording_path is None and files:
            self.last_recording_path = os.path.join(self.recordings_dir, files[0])
        self.replay_last_button.setEnabled(
            bool(self.last_recording_path) or self.last_phrase_audio is not None
        )

        self.selected_recording_path = selected_path
        self._rebuild_tag_filter_chips()
        self._apply_recordings_filter()
        if hasattr(self, "brightness_comparison_widget"):
            self.brightness_comparison_widget.refresh_takes()
        self.refresh_trends()
        self.refresh_repeatability()
        self._refresh_practice_calendar()

    def _is_clip_compatible_for_trends(self, stats, strict=True):
        if not strict:
            return True
        meth = stats.get("brightness_methodology")
        if not isinstance(meth, dict):
            return False
        if meth.get("version") != BRIGHTNESS_METHODOLOGY_VERSION:
            return False
        cur_fmin = float(self.settings.get("brightness_min_hz", DEFAULT_BRIGHTNESS_MIN_HZ))
        cur_fmax = float(self.settings.get("brightness_max_hz", DEFAULT_BRIGHTNESS_MAX_HZ))
        if (
            abs(float(meth.get("fmin_hz", -1)) - cur_fmin) > 1.0
            or abs(float(meth.get("fmax_hz", -1)) - cur_fmax) > 1.0
        ):
            return False
        return True

    def refresh_trends(self):
        b_mode = (
            self.trends_mode_combo.currentData()
            if hasattr(self, "trends_mode_combo")
            else BRIGHTNESS_MODE_VOICED
        )
        ref_filter = (
            self.trends_ref_combo.currentData()
            if hasattr(self, "trends_ref_combo")
            else "all"
        )
        strict_match = (
            self.trends_strict_checkbox.isChecked()
            if hasattr(self, "trends_strict_checkbox")
            else True
        )

        brightness_key = (
            "brightness_voiced_median_hz"
            if b_mode == BRIGHTNESS_MODE_VOICED
            else "brightness_whole_speech_median_hz"
        )
        brightness_title = (
            "Voiced Brightness (Hz)"
            if b_mode == BRIGHTNESS_MODE_VOICED
            else "Whole-Speech Brightness (Hz)"
        )

        metrics = (
            ("Pitch (Hz)", "avg_pitch", "#4cc9f0"),
            (brightness_title, brightness_key, "#ffb703"),
            ("Brightness shift (%)", "_trend_brightness_shift_pct", "#06d6a0"),
            ("Weight estimate (dB)", "avg_weight_db", "#ff9f1c"),
            ("Breathiness / HNR (dB)", "avg_hnr_db", "#a78bfa"),
            ("In target (%)", "target_pct", "#f72585"),
        )
        self.trends_figure.clear()
        self.trends_figure.set_facecolor(
            self._diagram_background_rgba("background")
        )
        axes = self.trends_figure.subplots(len(metrics), 1, sharex=True)
        all_recordings = []
        if os.path.isdir(self.recordings_dir):
            for filename in os.listdir(self.recordings_dir):
                if not filename.lower().endswith(".wav"):
                    continue
                path = os.path.join(self.recordings_dir, filename)
                stats = self._load_clip_stats(path)
                if not stats or stats.get("analysis_status") == "pending":
                    continue
                try:
                    recorded_at = datetime.fromtimestamp(os.path.getmtime(path))
                except OSError:
                    continue
                all_recordings.append((recorded_at, stats))
        all_recordings.sort(key=lambda entry: entry[0])

        recordings = []
        excluded_count = 0
        ref_excluded_count = 0
        for recorded_at, raw_stats in all_recordings:
            stats = dict(raw_stats)
            if normalize_clip_metadata(stats).get("exclude_from_trends", False):
                ref_excluded_count += 1
                continue
            if not self._is_clip_compatible_for_trends(stats, strict=strict_match):
                excluded_count += 1
                continue
            # Ensure shift is filtered strictly by selected reference without mixing modes
            if ref_filter == "speaking":
                shift_val = stats.get("brightness_speaking_relative_median_pct")
            elif ref_filter in ("/a/", "/i/", "/u/"):
                shift_val = (
                    stats.get("brightness_relative_median_pct")
                    if stats.get("brightness_matched_vowel") == ref_filter
                    else None
                )
            else:
                shift_val = stats.get("brightness_relative_median_pct")
                if shift_val is None:
                    shift_val = stats.get("brightness_speaking_relative_median_pct")
                if shift_val is None and not strict_match:
                    shift_val = stats.get("avg_res_pct")
            stats["_trend_brightness_shift_pct"] = shift_val
            recordings.append((recorded_at, stats))

        if hasattr(self, "trends_filter_status"):
            ref_txt = (
                f"; {ref_excluded_count} reference clip(s) skipped"
                if ref_excluded_count
                else ""
            )
            self.trends_filter_status.setText(
                f"Showing {len(recordings)} compatible clip(s); "
                f"excluded {excluded_count} incompatible/legacy clip(s){ref_txt}."
            )

        for axis, (title, key, color) in zip(axes, metrics):
            axis.set_facecolor(self._diagram_background_rgba("surface"))
            points = [
                (recorded_at, float(stats[key]))
                for recorded_at, stats in recordings
                if isinstance(stats.get(key), (int, float))
                and np.isfinite(stats[key])
            ]
            axis.set_ylabel(title, color=self.theme_colors["text"], fontsize=8)
            axis.tick_params(colors=self.theme_colors["text"], labelsize=8)
            axis.grid(
                True,
                linestyle="--",
                alpha=0.25,
                color=self.theme_colors["border"],
            )
            for spine in axis.spines.values():
                spine.set_color(self.theme_colors["border"])
            if points:
                dates, values = zip(*points)
                axis.plot(
                    dates,
                    values,
                    marker="o",
                    linewidth=1.8,
                    markersize=4,
                    color=color,
                )
            else:
                axis.text(
                    0.5,
                    0.5,
                    "No compatible data yet",
                    color=self.theme_colors["text"],
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
        if recordings:
            axes[-1].tick_params(axis="x", labelrotation=25)
        else:
            axes[-1].set_xticks([])
        for axis in axes:
            self._apply_matplotlib_text_style(axis)
        self.trends_figure.tight_layout()
        self.trends_canvas.draw_idle()

    def play_selected_recording(self):
        item = self.recordings_list.currentItem()
        if item is None:
            return
        data_dict = item.data(Qt.UserRole)
        path = data_dict.get("path") if isinstance(data_dict, dict) else data_dict
        if not path or not os.path.exists(path):
            self.refresh_recordings_list()
            return

        self.ab_queue.clear()
        self._start_recording_playback(path)

    def replay_last_clip(self):
        if self._prefer_memory_replay and self.last_phrase_audio is not None:
            self.ab_queue.clear()
            self.stop_playback(clear_queue=True)
            if self.recording:
                self.toggle_recording()
            self._start_audio_playback(self.last_phrase_audio, self.last_phrase_sample_rate)
            return
        path = self.last_recording_path
        if path and os.path.exists(path):
            self.ab_queue.clear()
            self._start_recording_playback(path)
            return
        if self.last_phrase_audio is not None:
            self.ab_queue.clear()
            self.stop_playback(clear_queue=True)
            if self.recording:
                self.toggle_recording()
            self._start_audio_playback(self.last_phrase_audio, self.last_phrase_sample_rate)
            return
        self.replay_last_button.setEnabled(False)
        self.rec_status_label.setText("No saved clip is available to replay.")

    def _set_ab_clip(self, slot):
        path = self.selected_recording_path
        if not path or not os.path.exists(path):
            QMessageBox.information(self, "A/B Compare", "Select an existing recording first.")
            return
        if self.ab_paths.get(slot) != path:
            self.alignment_result = None
            self.manual_alignment_anchors = []
            if hasattr(self, "anchor_list"):
                self._refresh_alignment_anchor_list()
                self.alignment_mode_combo.setCurrentText("Original timeline")
        self.ab_paths[slot] = path
        labels = []
        for key in ("A", "B"):
            clip_path = self.ab_paths[key]
            labels.append(f"{key}: {os.path.basename(clip_path) if clip_path else '—'}")
        self.ab_status_label.setText("  |  ".join(labels))

    def play_ab_compare(self):
        path_a = self.ab_paths["A"]
        path_b = self.ab_paths["B"]
        if not path_a or not path_b or not os.path.exists(path_a) or not os.path.exists(path_b):
            QMessageBox.information(
                self, "A/B Compare", "Set both A and B to existing recordings first."
            )
            return
        if path_a == path_b:
            QMessageBox.information(
                self, "A/B Compare", "Choose two different recordings to compare."
            )
            return
        stats_a = self._load_clip_stats(path_a) or {}
        stats_b = self._load_clip_stats(path_b) or {}
        parts = []
        for label, stats in (("A", stats_a), ("B", stats_b)):
            summary = []
            if isinstance(stats.get("avg_pitch"), (int, float)):
                summary.append(f"pitch {stats['avg_pitch']:.0f} Hz")
            if isinstance(stats.get("avg_res_pct"), (int, float)):
                summary.append(f"res {stats['avg_res_pct']:+.1f}%")
            if isinstance(stats.get("target_pct"), (int, float)):
                summary.append(f"target {stats['target_pct']:.0f}%")
            if isinstance(stats.get("valid_frame_percentage"), (int, float)):
                summary.append(f"valid {stats['valid_frame_percentage']:.0f}%")
            parts.append(f"{label}: " + (", ".join(summary) if summary else "no voiced summary"))
        self.ab_status_label.setText("  |  ".join(parts))
        self._plot_ab_comparison(stats_a, stats_b)
        self.ab_queue = [path_b]
        self._start_recording_playback(path_a, preserve_queue=True)

    def _start_recording_playback(self, path, preserve_queue=False, start_time_s=None):
        self.stop_playback(clear_queue=not preserve_queue, reset_playhead=False)
        if self.recording:
            self.toggle_recording()

        try:
            data, samplerate = sf.read(path, dtype="int16")
        except Exception as exc:
            QMessageBox.warning(
                self, "Playback Error", f"Could not read audio file:\n{exc}"
            )
            self.ab_queue.clear()
            self._set_playback_idle()
            return

        if getattr(data, "ndim", 1) > 1:
            data = np.mean(data.astype(np.float32), axis=1).astype(np.int16)

        orig_dur_s = len(data) / float(max(1, samplerate))
        self._active_playback_path = path
        self._active_playback_dur_s = orig_dur_s
        if start_time_s is None:
            if (
                self._loop_enabled
                and self._loop_region is not None
                and path == self.selected_recording_path
            ):
                start_time_s = float(self._loop_region[0])
            elif (
                path == self.selected_recording_path
                and self._playhead_time_s is not None
                and 0.0 <= self._playhead_time_s < max(0.0, orig_dur_s - 0.05)
            ):
                start_time_s = float(self._playhead_time_s)
            else:
                start_time_s = 0.0

        speed = 1.0 if preserve_queue else float(getattr(self, "_playback_speed", 1.0))
        if abs(speed - 1.0) > 1e-3:
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                mtime = 0.0
            cache_key = f"{path}|{mtime}|{speed:.2f}"
            cached = self._stretch_cache.get(cache_key)
            if cached is not None:
                self._start_interactive_clip_playback(
                    cached, samplerate, orig_dur_s, speed, start_time_s
                )
                return

            self.rec_play_button.setEnabled(False)
            self.rec_stop_button.setEnabled(True)
            self.rec_status_label.setText(f"Preparing {speed:.2f}× playback…")
            worker = TimeStretchWorker(cache_key, data, samplerate, speed)
            self._stretch_worker = worker
            worker.stretch_ready.connect(
                lambda key, stretched, sr, orig_d, backend, st=start_time_s, spd=speed: self._on_stretch_ready(
                    key, stretched, sr, orig_d, backend, st, spd
                )
            )
            worker.stretch_failed.connect(self._on_stretch_failed)
            worker.start()
            return

        if preserve_queue:
            self._start_audio_playback(data, samplerate)
        else:
            self._start_interactive_clip_playback(
                data, samplerate, orig_dur_s, 1.0, start_time_s
            )

    def _on_stretch_ready(self, cache_key, stretched, samplerate, orig_dur_s, backend, start_time_s, speed):
        sender = self.sender()
        if sender is not self._stretch_worker:
            return
        self._stretch_worker = None
        if len(self._stretch_cache) >= 8:
            oldest = next(iter(self._stretch_cache))
            self._stretch_cache.pop(oldest, None)
        self._stretch_cache[cache_key] = stretched
        backend_note = "WSOLA fallback" if backend == "wsola" else "librosa"
        self.rec_status_label.setText(f"Playing at {speed:.2f}× ({backend_note})")
        self._start_interactive_clip_playback(
            stretched, samplerate, orig_dur_s, speed, start_time_s
        )

    def _on_stretch_failed(self, cache_key, error):
        if self.sender() is not self._stretch_worker:
            return
        self._stretch_worker = None
        self._set_playback_idle()
        QMessageBox.warning(
            self, "Playback Speed Error", f"Could not prepare slowed playback:\n{error}"
        )

    def _start_interactive_clip_playback(
        self, audio_data, samplerate, orig_dur_s, speed, start_time_s
    ):
        self._cancel_echo_playback()
        self._stop_pitch_pipe()
        self.rec_play_button.setEnabled(False)
        self.rec_stop_button.setEnabled(True)
        self.record_button.setEnabled(False)
        region = self._loop_region if self._active_playback_path == self.selected_recording_path else None
        r0 = region[0] if region is not None else None
        r1 = region[1] if region is not None else None

        playback_thread = InteractivePlaybackThread(
            self.p,
            audio_data,
            samplerate,
            chunk_size=self.chunk_size,
            output_device_index=self.settings.get("output_device_index"),
            speed=speed,
            original_duration_s=orig_dur_s,
            start_time_s=start_time_s,
            loop_start_s=r0,
            loop_end_s=r1,
            loop_enabled=self._loop_enabled,
        )
        self.playback_thread = playback_thread
        playback_thread.position_changed.connect(self._on_playback_position_changed)
        playback_thread.error_occurred.connect(self._on_playback_error)
        playback_thread.finished.connect(self._on_playback_finished)
        playback_thread.start()

    def _on_playback_position_changed(self, pos_s):
        if self._active_playback_path != self.selected_recording_path:
            return
        self._playhead_time_s = float(pos_s)
        self._sync_playhead_and_region_artists(redraw=True)

    def _start_audio_playback(self, data, samplerate):
        self._cancel_echo_playback()
        self._stop_pitch_pipe()
        self.rec_play_button.setEnabled(False)
        self.rec_stop_button.setEnabled(True)
        self.record_button.setEnabled(False)

        playback_thread = PlaybackThread(
            self.p,
            data,
            samplerate,
            self.chunk_size,
            output_device_index=self.settings.get("output_device_index"),
        )
        self.playback_thread = playback_thread
        playback_thread.error_occurred.connect(self._on_playback_error)
        playback_thread.finished.connect(self._on_playback_finished)
        playback_thread.start()

    # --- Upgraded Pitch Pipe ---

    def _target_midpoint_hz(self):
        low = float(self.settings.get("target_pitch_min", 165.0))
        high = float(self.settings.get("target_pitch_max", 255.0))
        return float(np.clip((low + high) / 2.0, 50.0, 1000.0))

    def _resolve_initial_pitch_pipe_hz(self):
        saved = self.settings.get("pitch_pipe_hz")
        try:
            if saved is not None:
                val = float(saved)
                if np.isfinite(val) and 50.0 <= val <= 1000.0:
                    return val
        except (TypeError, ValueError):
            pass
        return self._target_midpoint_hz()

    def _is_pitch_pipe_active(self):
        return self.pitch_pipe_thread is not None and self.pitch_pipe_thread.isRunning()

    def _update_pitch_pipe_button_text(self):
        if not hasattr(self, "pitch_pipe_button"):
            return
        note = hz_to_note_name(self._pitch_pipe_freq_hz)
        if self._is_pitch_pipe_active() and self._pitch_pipe_is_drone:
            self.pitch_pipe_button.setText(f"Stop Drone ({note})")
        else:
            self.pitch_pipe_button.setText(f"Pitch Pipe ({note})")

    def _toggle_pitch_pipe_popup(self):
        if self.pitch_pipe_popup.isVisible():
            self.pitch_pipe_popup.hide()
            return
        self.pitch_pipe_popup.set_state(
            self._pitch_pipe_freq_hz,
            mode=self._pitch_pipe_mode,
            timbre=self._pitch_pipe_timbre,
            glide=self._pitch_pipe_glide,
            sync_octave=False,
        )
        self.pitch_pipe_popup.set_playing_state(
            self._is_pitch_pipe_active() and self._pitch_pipe_is_drone
        )
        self.pitch_pipe_popup.show_near(self.pitch_pipe_button)

    def _sync_pitch_pipe_to_target_midpoint(self, save=True):
        self._pitch_pipe_freq_hz = self._target_midpoint_hz()
        self.settings["pitch_pipe_hz"] = None
        if hasattr(self, "pitch_pipe_popup"):
            self.pitch_pipe_popup.set_state(
                self._pitch_pipe_freq_hz,
                mode=self._pitch_pipe_mode,
                timbre=self._pitch_pipe_timbre,
                glide=self._pitch_pipe_glide,
                sync_octave=True,
            )
        self._update_pitch_pipe_button_text()
        if self._is_pitch_pipe_active():
            self.pitch_pipe_thread.set_frequency(self._pitch_pipe_freq_hz)
        if save:
            self._save_settings()

    def _on_pitch_pipe_frequency_changed(self, freq_hz):
        self._pitch_pipe_freq_hz = float(np.clip(freq_hz, 50.0, 1000.0))
        self.settings["pitch_pipe_hz"] = self._pitch_pipe_freq_hz
        self._update_pitch_pipe_button_text()
        if self._is_pitch_pipe_active():
            self.pitch_pipe_thread.set_frequency(self._pitch_pipe_freq_hz)
        self._save_settings()

    def _on_pitch_pipe_mode_changed(self, mode):
        if mode not in PITCH_PIPE_MODES:
            return
        self._pitch_pipe_mode = mode
        self.settings["pitch_pipe_mode"] = mode
        if mode != "drone" and self._is_pitch_pipe_active() and self._pitch_pipe_is_drone:
            self._stop_pitch_pipe()
        self._save_settings()

    def _on_pitch_pipe_timbre_changed(self, timbre):
        if timbre not in PITCH_PIPE_TIMBRES:
            return
        self._pitch_pipe_timbre = timbre
        self.settings["pitch_pipe_timbre"] = timbre
        if self._is_pitch_pipe_active():
            self.pitch_pipe_thread.set_timbre(timbre)
        self._save_settings()

    def _on_pitch_pipe_glide_toggled(self, checked):
        self._pitch_pipe_glide = bool(checked)
        self.settings["pitch_pipe_glide"] = self._pitch_pipe_glide
        self._save_settings()

    def _start_pitch_pipe_thread(self, mode, freq_hz, start_freq_hz=None):
        self._cancel_echo_playback()
        if self.playback_thread is not None and self.playback_thread.isRunning():
            self.playback_thread.stop()
            self.playback_thread.wait(2000)
            self._set_playback_idle()
        self._stop_pitch_pipe()

        # Prevent drone/reference tone from triggering echo captures while singing along
        with self.audio_lock:
            self._echo_suppress_vad = True
            self.vad_queue.clear()
        self._reset_vad()

        self._pitch_pipe_is_drone = (mode == "drone")
        pipe_thread = PitchPipeThread(
            self.p,
            self.sample_rate,
            mode=mode,
            freq_hz=freq_hz,
            timbre=self._pitch_pipe_timbre,
            output_device_index=self.settings.get("output_device_index"),
            start_freq_hz=start_freq_hz,
            chunk_size=preferred_pitch_pipe_chunk_size(512),
        )
        self.pitch_pipe_thread = pipe_thread
        pipe_thread.error_occurred.connect(self._on_playback_error)
        pipe_thread.finished.connect(self._on_pitch_pipe_finished)
        self.rec_stop_button.setEnabled(True)
        self._update_pitch_pipe_button_text()
        self.pitch_pipe_popup.set_playing_state(self._pitch_pipe_is_drone)
        if self.recording and self.echo_practice_enabled:
            self._set_echo_state(ECHO_STATE_PAUSED_PIPE)
        pipe_thread.start()

    def _stop_pitch_pipe(self):
        was_running = self._is_pitch_pipe_active()
        if self.pitch_pipe_thread is not None:
            if was_running:
                self.pitch_pipe_thread.stop()
                self.pitch_pipe_thread.wait(2000)
            self.pitch_pipe_thread = None
        self._pitch_pipe_is_drone = False
        self._update_pitch_pipe_button_text()
        if hasattr(self, "pitch_pipe_popup"):
            self.pitch_pipe_popup.set_playing_state(False)
        if was_running:
            if self.recording:
                if self.echo_practice_enabled:
                    self._set_echo_state(ECHO_STATE_GUARD)
                    self.echo_guard_timer.start(self.echo_guard_ms)
                else:
                    with self.audio_lock:
                        self._echo_suppress_vad = False
            else:
                with self.audio_lock:
                    self._echo_suppress_vad = False
                if self.echo_practice_enabled:
                    self._set_echo_state(ECHO_STATE_IDLE)
        if not self.is_any_playback_active() and hasattr(self, "rec_stop_button"):
            self.rec_stop_button.setEnabled(False)

    def _on_pitch_pipe_finished(self):
        if self.sender() is not self.pitch_pipe_thread:
            return
        self.pitch_pipe_thread = None
        self._pitch_pipe_is_drone = False
        self._update_pitch_pipe_button_text()
        if hasattr(self, "pitch_pipe_popup"):
            self.pitch_pipe_popup.set_playing_state(False)
        if not self.is_any_playback_active():
            self.rec_stop_button.setEnabled(False)
        if self.recording:
            with self.audio_lock:
                self.vad_queue.clear()
            self._reset_vad()
            if self.echo_practice_enabled:
                self._set_echo_state(ECHO_STATE_GUARD)
                self.echo_guard_timer.start(self.echo_guard_ms)
            else:
                with self.audio_lock:
                    self._echo_suppress_vad = False
        else:
            with self.audio_lock:
                self._echo_suppress_vad = False
            if self.echo_practice_enabled:
                self._set_echo_state(ECHO_STATE_IDLE)

    def _start_pitch_pipe_hold(self, freq_hz):
        self._pitch_pipe_freq_hz = float(np.clip(freq_hz, 50.0, 1000.0))
        self.settings["pitch_pipe_hz"] = self._pitch_pipe_freq_hz
        self._update_pitch_pipe_button_text()
        self._start_pitch_pipe_thread("hold", self._pitch_pipe_freq_hz)

    def play_pitch_pipe_glide_preview(self):
        target_hz = self._pitch_pipe_freq_hz
        start_hz = None
        spk_entry = self.baselines.get("speaking") if isinstance(self.baselines, dict) else None
        if isinstance(spk_entry, dict) and spk_entry.get("pitch") is not None:
            try:
                spk_pitch = float(spk_entry["pitch"])
                if np.isfinite(spk_pitch) and 50.0 <= spk_pitch < target_hz * 0.97:
                    start_hz = spk_pitch
            except (TypeError, ValueError):
                pass
        self._start_pitch_pipe_thread("glide", target_hz, start_freq_hz=start_hz)

    def play_pitch_pipe(self):
        if self._pitch_pipe_mode == "drone":
            if self._is_pitch_pipe_active() and self._pitch_pipe_is_drone:
                self._stop_pitch_pipe()
            else:
                self._start_pitch_pipe_thread("drone", self._pitch_pipe_freq_hz)
            return
        if self._pitch_pipe_mode == "hold" and self._is_pitch_pipe_active():
            self._stop_pitch_pipe()
            return
        if self._pitch_pipe_glide:
            self.play_pitch_pipe_glide_preview()
        else:
            self._start_pitch_pipe_thread("pulse", self._pitch_pipe_freq_hz)

    def is_any_playback_active(self):
        return bool(
            (self.playback_thread is not None and self.playback_thread.isRunning())
            or (self._stretch_worker is not None and self._stretch_worker.isRunning())
            or (self.echo_playback_thread is not None and self.echo_playback_thread.isRunning())
            or (self.pitch_pipe_thread is not None and self.pitch_pipe_thread.isRunning())
        )

    def stop_playback(self, clear_queue=True, stop_pitch_pipe=True, reset_playhead=True):
        if clear_queue:
            self.ab_queue.clear()
        if self._stretch_worker is not None:
            worker = self._stretch_worker
            self._stretch_worker = None
            if worker.isRunning():
                worker.wait(2000)
        if self.playback_thread is not None and self.playback_thread.isRunning():
            self.playback_thread.stop()
            self.playback_thread.wait(2000)
        self._cancel_echo_playback()
        if stop_pitch_pipe:
            self._stop_pitch_pipe()
        if reset_playhead and hasattr(self, "_playhead_time_s"):
            self._active_playback_path = None
        if not self.is_any_playback_active():
            self._set_playback_idle()

    def _set_playback_idle(self):
        self.rec_play_button.setEnabled(True)
        self.rec_stop_button.setEnabled(self.is_any_playback_active())
        self.record_button.setEnabled(True)
        self.playback_thread = None

    # --- Tier 2 Library Workflows (Import, Derive Profile, Trim, Batch Ops) ---

    def _open_import_audio_dialog(self):
        if self._import_worker is not None and self._import_worker.isRunning():
            QMessageBox.information(
                self, "Import Audio", "An audio import is already running."
            )
            return
        file_filter = build_import_file_filter()
        source_path, _ = QFileDialog.getOpenFileName(
            self, "Import External Audio Clip", "", file_filter
        )
        if not source_path:
            return
        try:
            info = sf.info(source_path)
            dur_s = float(info.duration)
            sr = int(info.samplerate)
            channels = int(info.channels)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Unreadable Audio File",
                f"Could not read audio metadata for:\n{source_path}\n\n{exc}",
            )
            return

        dlg = ImportAudioDialog(
            source_path, dur_s, sr, channels, max_duration_s=MAX_IMPORT_DURATION_S, parent=self
        )
        if dlg.exec_() != QDialog.Accepted:
            return
        opts = dlg.get_options()
        self.library_progress_bar.setRange(0, 0)
        self.library_progress_bar.setFormat("Importing and analyzing audio…")
        self.library_progress_bar.setVisible(True)
        self.library_cancel_button.setVisible(False)
        self.import_audio_button.setEnabled(False)

        worker = ImportAudioWorker(
            source_path=source_path,
            recordings_dir=self.recordings_dir,
            target_sample_rate=self.sample_rate,
            analyze_clip_fn=self._analyze_clip,
            settings=copy.deepcopy(self.settings),
            baselines=copy.deepcopy(self.baselines),
            exclude_from_trends=opts["exclude_from_trends"],
            tags=opts["tags"],
            trim_to_max=(dur_s > MAX_IMPORT_DURATION_S),
            max_duration_s=MAX_IMPORT_DURATION_S,
            session_id=self.practice_session_id,
        )
        self._import_worker = worker
        worker.import_ready.connect(self._on_import_finished)
        worker.import_failed.connect(self._on_import_failed)
        worker.start()

    def _on_import_finished(self, wav_path, metadata):
        if self.sender() is not self._import_worker:
            return
        self._import_worker = None
        self.library_progress_bar.setVisible(False)
        self.import_audio_button.setEnabled(True)
        self.selected_recording_path = wav_path
        self.refresh_recordings_list()
        self.rec_status_label.setText(
            f"Imported clip: {os.path.basename(wav_path)}"
        )

    def _on_import_failed(self, error_msg):
        if self.sender() is not self._import_worker:
            return
        self._import_worker = None
        self.library_progress_bar.setVisible(False)
        self.import_audio_button.setEnabled(True)
        QMessageBox.warning(
            self, "Import Audio Failed", f"Could not import clip:\n{error_msg}"
        )

    def _open_derive_target_profile_dialog(self):
        path = self.selected_recording_path
        if not path or not os.path.exists(path):
            QMessageBox.information(
                self, "Create Target Profile", "Select an analyzed recording first."
            )
            return
        stats = self._load_clip_stats(path) or {}
        if stats.get("analysis_status") == "pending":
            QMessageBox.information(
                self,
                "Analysis Pending",
                "Wait for clip analysis to finish before deriving a target profile.",
            )
            return
        base_name = os.path.splitext(os.path.basename(path))[0]
        try:
            derived = derive_target_profile_from_stats(
                stats, profile_name=f"Goal: {base_name}"
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot Derive Target Profile", str(exc))
            return

        existing_names = [
            p.get("name", "")
            for p in self.settings.get("target_profiles", [])
            if isinstance(p, dict)
        ]
        dlg = DeriveTargetProfileDialog(derived, existing_names=existing_names, parent=self)
        if dlg.exec_() != QDialog.Accepted:
            return
        profile, activate = dlg.get_profile_and_activate()
        name = str(profile.get("name") or "").strip()
        if not name:
            QMessageBox.warning(self, "Invalid Name", "Enter a profile name.")
            return
        profiles = self.settings.setdefault("target_profiles", [])
        if isinstance(profiles, list):
            profiles.append(profile)
        if activate:
            self._apply_target_profile_values(name)
        self._save_settings()
        self._refresh_target_profile_controls()
        self._apply_meter_targets()
        self._rebuild_plots()
        self._update_2d_plot()
        self.drills_tab_widget.sync_settings(self.settings)
        self.refresh_recordings_list()
        QMessageBox.information(
            self,
            "Target Profile Saved",
            f"Saved target profile '{name}' ({'activated' if activate else 'stored in settings'}).",
        )

    def _open_trim_clip_dialog(self):
        path = self.selected_recording_path
        if not path or not os.path.exists(path):
            return
        try:
            data, sr = sf.read(path, dtype="int16")
        except Exception as exc:
            QMessageBox.warning(
                self, "Trim Clip", f"Could not read audio file:\n{exc}"
            )
            return
        if getattr(data, "ndim", 1) > 1:
            data = np.mean(data.astype(np.float32), axis=1).astype(np.int16)
        dur_s = len(data) / float(max(1, sr))
        region = self._loop_region
        r0 = region[0] if region is not None else 0.0
        r1 = region[1] if region is not None else dur_s

        def _preview_slice(start_s, end_s):
            sliced = slice_pcm_audio(data, sr, start_s, end_s)
            self._start_audio_playback(sliced, sr)

        dlg = TrimClipDialog(
            os.path.basename(path),
            dur_s,
            start_s=r0,
            end_s=r1,
            preview_fn=_preview_slice,
            parent=self,
        )
        res = dlg.exec_()
        self.stop_playback(clear_queue=True, reset_playhead=False)
        if res != QDialog.Accepted:
            return
        mode, start_s, end_s = dlg.get_result()
        sliced = slice_pcm_audio(data, sr, start_s, end_s)
        if len(sliced) == 0:
            QMessageBox.warning(self, "Trim Clip", "Selected trim range produced empty audio.")
            return

        old_stats = self._load_clip_stats(path) or {}
        norm_meta = normalize_clip_metadata(old_stats)
        preserve_meta = {
            "favorite": bool(old_stats.get("favorite", False)),
            "notes": str(old_stats.get("notes", "")),
            "tags": norm_meta["tags"],
            "source": norm_meta["source"],
            "exclude_from_trends": norm_meta["exclude_from_trends"],
        }
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        stem = os.path.splitext(os.path.basename(path))[0]
        if mode == "replace":
            # Soft-delete the original clip into _trash/ before writing the trimmed version
            temp_out = os.path.join(self.recordings_dir, f".trim_{timestamp}.wav")
            sf.write(temp_out, sliced, sr, subtype="PCM_16")
            try:
                move_clip_to_trash(path, self.recordings_dir)
            except Exception as exc:
                if os.path.exists(temp_out):
                    os.remove(temp_out)
                QMessageBox.warning(
                    self, "Trim Clip", f"Could not move original clip to _trash:\n{exc}"
                )
                return
            out_path = os.path.join(self.recordings_dir, f"{stem}_trimmed.wav")
            if os.path.exists(out_path):
                out_path = os.path.join(self.recordings_dir, f"{stem}_trimmed_{timestamp}.wav")
            os.replace(temp_out, out_path)
        else:
            out_path = os.path.join(self.recordings_dir, f"{stem}_trim_{timestamp}.wav")
            sf.write(out_path, sliced, sr, subtype="PCM_16")

        pending_meta = dict(preserve_meta)
        pending_meta.update(
            {
                "analysis_status": "pending",
                "duration": round(len(sliced) / float(sr), 2),
                "trimmed_from": os.path.basename(path),
                "trim_range_s": [round(start_s, 3), round(end_s, 3)],
            }
        )
        atomic_write_json(os.path.splitext(out_path)[0] + ".json", pending_meta)
        self.selected_recording_path = out_path
        self._loop_region = None
        self._playhead_time_s = 0.0
        worker = ClipAnalysisWorker(
            self,
            out_path,
            sliced,
            sr,
            copy.deepcopy(self.settings),
            copy.deepcopy(self.baselines),
        )
        worker.analysis_ready.connect(self._on_clip_analysis_ready)
        worker.analysis_failed.connect(self._on_clip_analysis_failed)
        worker.finished.connect(self._on_analysis_thread_finished)
        self.analysis_threads[out_path] = worker
        worker.start()
        self.refresh_recordings_list()

    def _start_batch_reanalyze(self):
        if self._batch_worker is not None and self._batch_worker.isRunning():
            QMessageBox.information(
                self, "Batch Re-analyze", "A batch re-analysis is already running."
            )
            return
        selected_items = self.recordings_list.selectedItems()
        paths = []
        for item in selected_items:
            d = item.data(Qt.UserRole)
            p = d.get("path") if isinstance(d, dict) else None
            if p and os.path.exists(p):
                paths.append(p)
        if not paths:
            return

        self.library_progress_bar.setRange(0, len(paths))
        self.library_progress_bar.setValue(0)
        self.library_progress_bar.setFormat("Re-analyzing %v / %m clips…")
        self.library_progress_bar.setVisible(True)
        self.library_cancel_button.setVisible(True)
        self.batch_reanalyze_button.setEnabled(False)

        worker = BatchReanalyzeWorker(
            paths,
            self._analyze_clip,
            copy.deepcopy(self.settings),
            copy.deepcopy(self.baselines),
        )
        self._batch_worker = worker
        worker.progress.connect(self._on_batch_progress)
        worker.clip_updated.connect(self._on_batch_clip_updated)
        worker.finished_batch.connect(self._on_batch_finished)
        worker.start()

    def _on_batch_progress(self, current, total, basename):
        self.library_progress_bar.setRange(0, max(1, total))
        self.library_progress_bar.setValue(current)
        self.rec_status_label.setText(f"Re-analyzing ({current}/{total}): {basename}")

    def _on_batch_clip_updated(self, wav_path):
        self._stretch_cache = {
            k: v for k, v in self._stretch_cache.items() if not k.startswith(wav_path + "|")
        }

    def _on_batch_finished(self, summary):
        if self.sender() is not self._batch_worker:
            return
        self._batch_worker = None
        self.library_progress_bar.setVisible(False)
        self.library_cancel_button.setVisible(False)
        self.refresh_recordings_list()
        self._on_recordings_selection_changed()
        done = summary.get("succeeded", 0)
        total = summary.get("total", 0)
        cancelled = summary.get("cancelled", False)
        failed = summary.get("failed", [])
        status = (
            f"Batch re-analysis cancelled ({done}/{total} done)"
            if cancelled
            else f"Batch re-analysis complete ({done}/{total} updated)"
        )
        self.rec_status_label.setText(status)
        if failed:
            QMessageBox.warning(
                self,
                "Batch Re-analyze Warnings",
                "\n".join(f"{name}: {err}" for name, err in failed[:10]),
            )

    def _cancel_library_worker(self):
        if self._batch_worker is not None and self._batch_worker.isRunning():
            self._batch_worker.cancel()
            self.rec_status_label.setText("Cancelling batch re-analysis…")

    def _batch_export_summary_csv(self):
        selected_items = self.recordings_list.selectedItems()
        entries = []
        for item in selected_items:
            d = item.data(Qt.UserRole)
            if isinstance(d, dict) and d.get("path"):
                entries.append(d)
        if not entries:
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Summary CSV",
            f"voicetrain_summary_{len(entries)}_clips.csv",
            "CSV Files (*.csv)",
        )
        if not out_path:
            return
        try:
            export_summary_csv(out_path, entries)
        except OSError as exc:
            QMessageBox.warning(self, "Export Error", f"Could not write CSV:\n{exc}")
            return
        QMessageBox.information(
            self,
            "Export Complete",
            f"Exported summary for {len(entries)} clip(s) to:\n{out_path}",
        )

    def delete_selected_recording(self):
        selected_items = (
            self.recordings_list.selectedItems()
            if hasattr(self.recordings_list, "selectedItems")
            else []
        )
        if not selected_items:
            current = self.recordings_list.currentItem()
            selected_items = [current] if current is not None else []
        targets = []
        for item in selected_items:
            data_dict = item.data(Qt.UserRole)
            path = data_dict.get("path") if isinstance(data_dict, dict) else data_dict
            if path:
                targets.append((path, data_dict if isinstance(data_dict, dict) else {}))
        if not targets:
            return
        if isinstance(self, QWidget):
            if len(targets) == 1:
                path, data_dict = targets[0]
                clip_label = data_dict.get("base_label", os.path.basename(path))
                is_fav = bool(data_dict.get("favorite", False))
                fav_prefix = "★ Favorite — " if is_fav else ""
                prompt_text = (
                    f"Move this recording to _trash?\n\n{fav_prefix}{clip_label}\n({os.path.basename(path)})"
                )
            else:
                fav_count = sum(1 for _, d in targets if d.get("favorite"))
                fav_note = f" (includes {fav_count} favorite(s))" if fav_count else ""
                prompt_text = (
                    f"Move {len(targets)} selected recordings to _trash{fav_note}?"
                )
            answer = QMessageBox.question(
                self,
                "Move Recording(s) to Trash",
                prompt_text,
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return

        self.stop_playback()
        analysis_threads = getattr(self, "analysis_threads", None)
        recordings_dir = getattr(self, "recordings_dir", None)
        ab_changed = False
        for path, _ in targets:
            worker = analysis_threads.get(path) if isinstance(analysis_threads, dict) else None
            if worker is not None and worker.isRunning():
                worker.wait(2000)

            if os.path.exists(path):
                try:
                    move_clip_to_trash(path, recordings_dir)
                except Exception as exc:
                    if isinstance(self, QWidget):
                        QMessageBox.warning(
                            self, "Delete Error", f"Could not move clip to _trash:\n{exc}"
                        )
                        continue
                    raise

            for slot in ("A", "B"):
                if self.ab_paths.get(slot) == path:
                    self.ab_paths[slot] = None
                    ab_changed = True
            if getattr(self, "_last_phrase_wav_path", None) == path and not getattr(
                self, "_prefer_memory_replay", False
            ):
                self.last_phrase_audio = None
                self._last_phrase_wav_path = None
            if getattr(self, "selected_recording_path", None) == path:
                self.selected_recording_path = None

        if ab_changed:
            self.alignment_result = None
            self.manual_alignment_anchors = []
            if hasattr(self, "anchor_list"):
                self._refresh_alignment_anchor_list()
                self.alignment_mode_combo.setCurrentText("Original timeline")
        self.ab_status_label.setText(
            "  |  ".join(
                f"{slot}: {os.path.basename(self.ab_paths[slot]) if self.ab_paths.get(slot) else '—'}"
                for slot in ("A", "B")
            )
        )
        self.refresh_recordings_list()
        if ab_changed and hasattr(self, "_plot_advanced_comparison"):
            self._plot_advanced_comparison()

    # --- Focus-Safe Keyboard Shortcuts ---

    def toggle_pitch_pipe_shortcut(self):
        self.play_pitch_pipe()

    def toggle_favorite_shortcut(self):
        current_tab = self.tabs.currentIndex() if hasattr(self, "tabs") else 0
        if current_tab == 1 and self.selected_recording_path and self.favorite_checkbox.isEnabled():
            self.favorite_checkbox.setChecked(not self.favorite_checkbox.isChecked())
            return True
        # On Live Practice (tab 0), toggle favorite on the most recently saved clip if available
        if (
            current_tab == 0
            and not self.dont_save_checkbox.isChecked()
            and self.last_recording_path
            and os.path.exists(self.last_recording_path)
        ):
            stats = self._load_clip_stats(self.last_recording_path) or {}
            new_fav = not bool(stats.get("favorite", False))
            metadata = self._write_recording_metadata(
                self.last_recording_path, {"favorite": new_fav}
            )
            if metadata is not None:
                self._update_recording_item(self.last_recording_path, metadata)
                if self.selected_recording_path == self.last_recording_path:
                    self._updating_recording_details = True
                    self.favorite_checkbox.setChecked(new_fav)
                    self._updating_recording_details = False
                state_txt = "Favorited" if new_fav else "Unfavorited"
                self.rec_status_label.setText(
                    f"{state_txt}: {os.path.basename(self.last_recording_path)}"
                )
                return True
        return False

    def _handle_shortcut_key_event(self, obj, event):
        key = event.key()
        mods = event.modifiers()

        # Ctrl+1 .. Ctrl+5 switches main tabs regardless of focus
        if mods == Qt.ControlModifier and key in (
            Qt.Key_1,
            Qt.Key_2,
            Qt.Key_3,
            Qt.Key_4,
            Qt.Key_5,
        ):
            idx = key - Qt.Key_1
            if 0 <= idx < self.tabs.count():
                self.tabs.setCurrentIndex(idx)
            return True

        # Esc stops any active playback or closes popup
        if key == Qt.Key_Escape and mods == Qt.NoModifier:
            handled = False
            if hasattr(self, "pitch_pipe_popup") and self.pitch_pipe_popup.isVisible():
                self.pitch_pipe_popup.hide()
                handled = True
            if self.is_any_playback_active() or self.echo_guard_timer.isActive():
                self.stop_playback()
                handled = True
            return handled

        if mods != Qt.NoModifier or event.isAutoRepeat():
            return False
        if QApplication.activePopupWidget() is not None:
            return False

        focus_widget = QApplication.focusWidget()
        if is_text_input_widget(focus_widget) or is_text_input_widget(obj):
            return False

        if key == Qt.Key_Space:
            if self.record_button.isEnabled():
                self.toggle_recording()
                return True
            return False
        if key == Qt.Key_R:
            self.replay_last_clip()
            return True
        if key == Qt.Key_P:
            self.toggle_pitch_pipe_shortcut()
            return True
        if key == Qt.Key_F:
            return self.toggle_favorite_shortcut()
        return False

    def _on_playback_error(self, message):
        self.recent_processing_errors.append(f"Audio playback: {message}")
        QMessageBox.warning(
            self, "Playback Error", f"Could not play audio:\n{message}"
        )

    def _on_playback_finished(self):
        if self.sender() is not self.playback_thread:
            return
        if self.ab_queue:
            next_path = self.ab_queue.pop(0)
            if os.path.exists(next_path):
                self._start_recording_playback(next_path, preserve_queue=True)
                return
            self.ab_queue.clear()
            QMessageBox.warning(
                self, "A/B Compare", "The next comparison clip no longer exists."
            )
        self._set_playback_idle()

    def _init_menu_bar(self):
        menu_bar = self.menuBar()
        self.view_menu = menu_bar.addMenu("View")
        self.resolution_menu = self.view_menu.addMenu("Window Resolution")
        self.resolution_action_group = QActionGroup(self)
        self.resolution_action_group.setExclusive(True)
        self.resolution_actions = {}

        for key, label, preset_w, preset_h in WINDOW_RESOLUTION_PRESETS:
            if key == "custom":
                continue
            action = QAction(label, self)
            action.setCheckable(True)
            if key in ("maximized", "fullscreen"):
                action.triggered.connect(
                    lambda checked=False, mode=key: self._set_window_resolution(
                        mode=mode
                    )
                )
            else:
                action.triggered.connect(
                    lambda checked=False, w=preset_w, h=preset_h: self._set_window_resolution(
                        width=w, height=h, mode="normal"
                    )
                )
            self.resolution_action_group.addAction(action)
            self.resolution_menu.addAction(action)
            self.resolution_actions[key] = action

        self.resolution_menu.addSeparator()
        self.custom_resolution_action = QAction("Custom Resolution...", self)
        self.custom_resolution_action.triggered.connect(
            lambda: self.open_settings(initial_tab=1)
        )
        self.resolution_menu.addAction(self.custom_resolution_action)

        self.view_menu.addSeparator()
        self.reset_panels_action = QAction("Reset Panel Sizes", self)
        self.reset_panels_action.triggered.connect(self._reset_panel_sizes)
        self.view_menu.addAction(self.reset_panels_action)

        self.settings_action = QAction("Settings", self)
        self.settings_action.triggered.connect(self.open_settings)
        menu_bar.addAction(self.settings_action)
        self._sync_resolution_menu_checks()

    def _clamp_window_dimensions(self, width, height):
        try:
            w = int(round(float(width)))
        except (TypeError, ValueError):
            w = DEFAULT_SETTINGS["window_width"]
        try:
            h = int(round(float(height)))
        except (TypeError, ValueError):
            h = DEFAULT_SETTINGS["window_height"]
        w = max(MIN_WINDOW_WIDTH, min(MAX_WINDOW_WIDTH, w))
        h = max(MIN_WINDOW_HEIGHT, min(MAX_WINDOW_HEIGHT, h))
        app = QApplication.instance()
        screen = app.primaryScreen() if app is not None else None
        if screen is not None:
            avail = screen.availableGeometry()
            if avail.width() >= MIN_WINDOW_WIDTH:
                w = min(w, avail.width())
            if avail.height() >= MIN_WINDOW_HEIGHT:
                h = min(h, avail.height())
        return w, h

    def _set_window_resolution(self, width=None, height=None, mode="normal", save=True):
        if width is not None:
            self.settings["window_width"] = int(width)
        if height is not None:
            self.settings["window_height"] = int(height)
        self.settings["window_mode"] = mode if mode in ("normal", "maximized", "fullscreen") else "normal"
        self._apply_window_geometry(apply_state=True)
        if save:
            self._save_settings()

    def _apply_window_geometry(self, apply_state=True):
        mode = str(self.settings.get("window_mode", "normal"))
        if mode not in ("normal", "maximized", "fullscreen"):
            mode = "normal"
        w, h = self._clamp_window_dimensions(
            self.settings.get("window_width", DEFAULT_SETTINGS["window_width"]),
            self.settings.get("window_height", DEFAULT_SETTINGS["window_height"]),
        )
        self.settings["window_width"] = w
        self.settings["window_height"] = h
        self.settings["window_mode"] = mode

        prev_ready = getattr(self, "_ui_ready", False)
        self._ui_ready = False
        try:
            if not apply_state or not self.isVisible():
                base_state = self.windowState() & ~(Qt.WindowMaximized | Qt.WindowFullScreen)
                if mode == "fullscreen":
                    self.resize(w, h)
                    self.setWindowState(base_state | Qt.WindowFullScreen)
                elif mode == "maximized":
                    self.resize(w, h)
                    self.setWindowState(base_state | Qt.WindowMaximized)
                else:
                    self.setWindowState(base_state)
                    self.resize(w, h)
            else:
                if mode == "fullscreen":
                    self.showFullScreen()
                elif mode == "maximized":
                    if self.isFullScreen():
                        self.showNormal()
                    self.showMaximized()
                else:
                    if self.isFullScreen() or self.isMaximized():
                        self.showNormal()
                    self.resize(w, h)
        finally:
            self._ui_ready = prev_ready
        self._sync_resolution_menu_checks()

    def _sync_resolution_menu_checks(self):
        if not hasattr(self, "resolution_actions"):
            return
        mode = str(self.settings.get("window_mode", "normal"))
        matched_key = None
        if mode in ("maximized", "fullscreen"):
            matched_key = mode
        else:
            w = self.width()
            h = self.height()
            for key, _, preset_w, preset_h in WINDOW_RESOLUTION_PRESETS:
                if preset_w == w and preset_h == h:
                    matched_key = key
                    break
        for key, action in self.resolution_actions.items():
            action.blockSignals(True)
            action.setChecked(key == matched_key)
            action.blockSignals(False)

    def _reset_panel_sizes(self):
        if hasattr(self, "practice_plot_splitter"):
            total = max(1, self.practice_plot_splitter.width())
            self.practice_plot_splitter.setSizes([int(total * 0.72), max(140, int(total * 0.28))])
        self._apply_practice_splitter_sizes()
        if hasattr(self, "recordings_splitter"):
            total = max(1, self.recordings_splitter.height())
            self.recordings_splitter.setSizes([int(total * 0.35), int(total * 0.4), int(total * 0.25)])
        if hasattr(self, "comparison_splitter"):
            total = max(1, self.comparison_splitter.height())
            self.comparison_splitter.setSizes([max(80, int(total * 0.25)), int(total * 0.75)])

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, "_practice_splitter_initialized", False):
            self._practice_splitter_initialized = True
            self._apply_practice_splitter_sizes()

    def changeEvent(self, event):
        super().changeEvent(event)
        if getattr(self, "_ui_ready", False) and event.type() == QEvent.WindowStateChange:
            if self.isFullScreen():
                self.settings["window_mode"] = "fullscreen"
            elif self.isMaximized():
                self.settings["window_mode"] = "maximized"
            elif not self.isMinimized():
                self.settings["window_mode"] = "normal"
            self._sync_resolution_menu_checks()
            self.window_geometry_save_timer.start()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "background_pixmap"):
            self._update_background_palette()
        if getattr(self, "_ui_ready", False):
            if not (self.isMaximized() or self.isFullScreen() or self.isMinimized()):
                self.settings["window_width"] = max(MIN_WINDOW_WIDTH, self.width())
                self.settings["window_height"] = max(MIN_WINDOW_HEIGHT, self.height())
                self.settings["window_mode"] = "normal"
            self._sync_resolution_menu_checks()
            self.window_geometry_save_timer.start()

    def closeEvent(self, event):
        self._closed = True
        if hasattr(self, "practice_log_save_timer") and self.practice_log_save_timer.isActive():
            self.practice_log_save_timer.stop()
        app = QApplication.instance()
        if app is not None and hasattr(self, "_shortcut_filter") and self._shortcut_filter is not None:
            app.removeEventFilter(self._shortcut_filter)
        if hasattr(self, "pitch_pipe_popup") and self.pitch_pipe_popup is not None:
            self.pitch_pipe_popup.hide()
            self.pitch_pipe_popup.close()
        if hasattr(self, "reading_prompts_save_timer") and self.reading_prompts_save_timer.isActive():
            self._persist_reading_prompts()
        if self.recording:
            self.stop_recording()
        else:
            self._stop_live_dsp_worker()
        self._flush_practice_log()
        self.stop_playback()
        if self._batch_worker is not None and self._batch_worker.isRunning():
            self._batch_worker.cancel()
        workers = list(self.analysis_threads.values())
        workers.extend(
            (
                self.alignment_worker,
                self.aligned_playback_worker,
                self._stretch_worker,
                self._import_worker,
                self._batch_worker,
            )
        )
        for worker in workers:
            if worker is not None:
                worker.wait(3000)
        self.analysis_threads.clear()
        if self.p is not None:
            self.p.terminate()
        event.accept()


def _run_packaged_smoke_test(report_path):
    failures = []
    report = {
        "mode": "packaged-runtime-smoke-test",
        "status": "running",
        "environment": detect_runtime_environment(),
        "audio_data_dir": resolve_audio_data_dir(__file__),
        "dependencies": {
            "librosa": importlib.util.find_spec("librosa") is not None,
            "numba": importlib.util.find_spec("numba") is not None,
            "pyqtgraph": importlib.util.find_spec("pyqtgraph") is not None,
            "parselmouth": HAS_PARSELMOUTH,
        },
    }

    def write_report():
        report["failures"] = failures
        with open(report_path, "w", encoding="utf-8") as report_file:
            json.dump(report, report_file, indent=2)

    write_report()
    sample_rate = 16000
    time = np.arange(sample_rate, dtype=np.float64) / sample_rate
    signal = sum(
        (0.1 / harmonic) * np.sin(2.0 * np.pi * 125.0 * harmonic * time)
        for harmonic in range(1, 16)
    )
    try:
        estimates = librosa.yin(
            signal, fmin=65, fmax=400, sr=sample_rate,
            frame_length=1024, hop_length=256, center=False,
        )
        median_f0 = float(np.median(estimates))
        report["librosa_yin"] = {
            "available": True,
            "median_f0_hz": median_f0,
            "passed": abs(median_f0 - 125.0) < 2.0,
        }
        if not report["librosa_yin"]["passed"]:
            failures.append("YIN synthetic pitch smoke check failed.")
    except (ImportError, RuntimeError, ValueError) as exc:
        report["librosa_yin"] = {"available": False, "error": str(exc)}
        failures.append(f"YIN runtime failed: {exc}")
    write_report()

    try:
        from scipy.signal import lfilter
    except ImportError as exc:
        report["scipy_signal"] = {"available": False, "error": str(exc)}
        failures.append(f"SciPy signal import failed: {exc}")
    else:
        filtered = lfilter([1.0], [1.0, -0.5], signal)
        report["scipy_signal"] = {
            "available": True,
            "finite_output": bool(np.all(np.isfinite(filtered))),
        }
        if not report["scipy_signal"]["finite_output"]:
            failures.append("SciPy signal smoke check produced non-finite output.")
    write_report()

    if HAS_PARSELMOUTH:
        try:
            profile = compute_formant_profile(signal, sample_rate)
            report["praat_formants"] = {
                "available": True,
                "finite_formant_count": int(np.sum(np.isfinite(profile[::2]))),
            }
            if not any(np.isfinite(value) for value in profile[::2]):
                failures.append("Praat formant smoke check produced no finite estimates.")
        except (RuntimeError, ValueError) as exc:
            report["praat_formants"] = {"available": True, "error": str(exc)}
            failures.append(f"Praat formant runtime failed: {exc}")
    else:
        report["praat_formants"] = {
            "available": False,
            "status": "Optional dependency missing; no replacement backend is used.",
        }
    write_report()

    audio = None
    try:
        audio = pyaudio.PyAudio()
        report["pyaudio"] = {
            "available": True,
            "device_count": int(audio.get_device_count()),
        }
    except (OSError, RuntimeError) as exc:
        report["pyaudio"] = {"available": False, "error": str(exc)}
        failures.append(f"PyAudio runtime failed: {exc}")
    finally:
        if audio is not None:
            audio.terminate()
    write_report()

    report["status"] = "failed" if failures else "passed"
    write_report()
    return 1 if failures else 0


if __name__ == "__main__":
    if "--diagnostic-smoke" in sys.argv:
        report_path = (
            sys.argv[sys.argv.index("--diagnostic-smoke") + 1]
            if len(sys.argv) > sys.argv.index("--diagnostic-smoke") + 1
            else os.path.join(os.path.expanduser("~"), "voicetrain-smoke.json")
        )
        sys.exit(_run_packaged_smoke_test(report_path))
    configure_qt_environment()
    apply_qt_app_attributes()
    app = QApplication(sys.argv)
    app.setApplicationName("VoiceTrain")
    if hasattr(app, "setDesktopFileName"):
        app.setDesktopFileName("voicetrain")
    icon_path = resolve_asset_path("voicetrain.png", __file__)
    if icon_path:
        app.setWindowIcon(QIcon(icon_path))
    window = VoiceTrainApp()
    window.show()
    sys.exit(app.exec_())