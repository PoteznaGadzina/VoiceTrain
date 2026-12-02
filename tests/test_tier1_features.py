import json
import logging
import os
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import soundfile as sf
from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtGui import QKeyEvent
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QSpinBox,
    QTextEdit,
)

from app.dialogs import CustomPromptDialog, DEFAULT_SETTINGS, PitchPipePopup
from app.dsp import (
    PITCH_PIPE_MAX_PEAK,
    hz_to_note_name,
    midi_to_hz,
    note_name_to_hz,
    synthesize_pitch_pipe_chunk,
    synthesize_pitch_pipe_glide,
    synthesize_pitch_pipe_tone,
)
from app.main import (
    ECHO_STATE_ECHOING,
    ECHO_STATE_GUARD,
    ECHO_STATE_IDLE,
    ECHO_STATE_LISTENING,
    ECHO_STATE_PAUSED_PIPE,
    READING_PROMPTS,
    VoiceTrainApp,
    load_reading_prompts,
    move_clip_to_trash,
    save_reading_prompts,
)
from app.meters import INPUT_METER_CLIP_THRESHOLD, InputLevelMeter, amplitude_to_dbfs, dbfs_to_ratio


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


def _isolated_window(qt_app, tmp_path):
    """Create a VoiceTrainApp instance whose paths all point inside tmp_path."""
    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)
    settings_file = tmp_path / "settings.json"
    prompts_file = tmp_path / "reading_prompts.json"
    baseline_file = tmp_path / "baseline.json"

    with patch.object(QMessageBox, "warning"), patch.object(
        VoiceTrainApp, "_get_audio_devices", return_value=[]
    ):
        win = VoiceTrainApp()
    win.audio_dir = str(tmp_path)
    win.recordings_dir = str(rec_dir)
    win.settings_path = str(settings_file)
    win.reading_prompts_path = str(prompts_file)
    win.baseline_path = str(baseline_file)
    win.reading_prompts_store = load_reading_prompts(win.reading_prompts_path)
    win._rebuild_reading_prompt_combo(select_key="everyday_keys")
    win.refresh_recordings_list()
    return win


def _write_dummy_clip(rec_dir, stem, sample_rate=16000, duration_s=0.6, favorite=False):
    wav_path = os.path.join(str(rec_dir), f"{stem}.wav")
    json_path = os.path.join(str(rec_dir), f"{stem}.json")
    t = np.arange(int(sample_rate * duration_s), dtype=np.float32) / sample_rate
    pcm = (0.2 * 32767.0 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.int16)
    sf.write(wav_path, pcm, sample_rate, subtype="PCM_16")
    meta = {
        "duration": round(duration_s, 2),
        "notes": "",
        "favorite": bool(favorite),
        "analysis_status": "complete",
        "avg_pitch": 220.0,
        "avg_note": "A3",
        "contour_times": [0.0, 0.3, 0.6],
        "contour_pitches": [220.0, 222.0, 218.0],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return wav_path, json_path


# ================= 1. Echo Practice Tests =================


def test_echo_practice_state_transitions_and_feedback_loop_prevention(qt_app, tmp_path):
    win = _isolated_window(qt_app, tmp_path)
    try:
        win.echo_practice_checkbox.setChecked(True)
        assert win.echo_practice_enabled is True
        assert win.settings["echo_practice_enabled"] is True
        assert win.echo_state == ECHO_STATE_IDLE

        # Simulate active live practice session
        win.recording = True
        win._set_echo_state(ECHO_STATE_LISTENING)

        # Fake PlaybackThread so we don't touch hardware output devices
        fake_thread = MagicMock()
        fake_thread.isRunning.return_value = True

        with patch("app.main.PlaybackThread", return_value=fake_thread) as mock_pt:
            # Feed voiced chunks followed by enough silence chunks to trigger phrase end
            voiced_chunk = (np.ones(win.chunk_size, dtype=np.float32) * 0.1 * 32767.0).astype(
                np.int16
            )
            silence_chunk = np.zeros(win.chunk_size, dtype=np.int16)
            n_voiced = max(2, int(np.ceil(win.min_segment_samples / win.chunk_size)) + 2)
            n_silence = max(2, int(np.ceil(win.silence_end_samples / win.chunk_size)) + 2)

            win._process_vad_chunks([voiced_chunk] * n_voiced + [silence_chunk] * n_silence)

            assert mock_pt.called
            assert win._echo_suppress_vad is True
            assert win.echo_state == ECHO_STATE_ECHOING
            assert len(win.vad_queue) == 0

            # Audio callback during echo playback must NOT enqueue VAD chunks
            win._audio_callback(voiced_chunk.tobytes(), win.chunk_size, None, 0)
            assert len(win.vad_queue) == 0

            # Finish playback -> enters post-playback guard window
            fake_thread.isRunning.return_value = False
            with patch.object(win, "sender", return_value=fake_thread):
                win._on_echo_playback_finished()
            assert win.echo_state == ECHO_STATE_GUARD
            assert win.echo_guard_timer.isActive()
            assert win._echo_suppress_vad is True

            # Guard timer timeout re-arms listening and clears VAD suppression
            win._on_echo_guard_finished()
            assert win.echo_state == ECHO_STATE_LISTENING
            assert win._echo_suppress_vad is False
    finally:
        win.recording = False
        win.close()
        win.p.terminate()


def test_echo_practice_ignores_noise_bursts_and_works_in_warmup_mode(qt_app, tmp_path):
    win = _isolated_window(qt_app, tmp_path)
    try:
        win.echo_practice_checkbox.setChecked(True)
        win.dont_save_checkbox.setChecked(True)
        win.recording = True
        win._set_echo_state(ECHO_STATE_LISTENING)

        # Sub-threshold burst should not trigger echo
        quiet_chunk = (np.ones(win.chunk_size, dtype=np.float32) * 0.001 * 32767.0).astype(
            np.int16
        )
        with patch("app.main.PlaybackThread") as mock_pt:
            win._process_vad_chunks([quiet_chunk] * 40)
            assert not mock_pt.called
            assert win.last_phrase_audio is None

        # Valid speech phrase in Warm-up Mode: no files written, in-memory buffer kept, echo plays
        voiced_chunk = (np.ones(win.chunk_size, dtype=np.float32) * 0.1 * 32767.0).astype(
            np.int16
        )
        silence_chunk = np.zeros(win.chunk_size, dtype=np.int16)
        n_voiced = max(2, int(np.ceil(win.min_segment_samples / win.chunk_size)) + 2)
        n_silence = max(2, int(np.ceil(win.silence_end_samples / win.chunk_size)) + 2)

        fake_thread = MagicMock()
        fake_thread.isRunning.return_value = True
        with patch("app.main.PlaybackThread", return_value=fake_thread) as mock_pt:
            win._process_vad_chunks([voiced_chunk] * n_voiced + [silence_chunk] * n_silence)
            assert mock_pt.called
            assert win.last_phrase_audio is not None
            assert len(win.last_phrase_audio) >= win.min_segment_samples
            assert win.replay_last_button.isEnabled()
            assert list(tmp_path.joinpath("recordings").glob("*.wav")) == []

        # Replay Last Clip in Warm-up Mode uses in-memory buffer
        with patch.object(win, "_start_audio_playback") as mock_play, patch.object(
            win, "stop_playback"
        ):
            win.recording = False
            win.replay_last_clip()
            assert mock_play.called
            played_pcm, played_sr = mock_play.call_args[0]
            assert len(played_pcm) == len(win.last_phrase_audio)
            assert played_sr == win.sample_rate
    finally:
        win.recording = False
        win.close()
        win.p.terminate()


def test_echo_practice_esc_interruption_and_pitch_pipe_conflict_guard(qt_app, tmp_path):
    win = _isolated_window(qt_app, tmp_path)
    try:
        win.echo_practice_checkbox.setChecked(True)
        win.recording = True
        win._set_echo_state(ECHO_STATE_LISTENING)

        fake_thread = MagicMock()
        fake_thread.isRunning.return_value = True
        win.echo_playback_thread = fake_thread
        win._echo_suppress_vad = True
        win._set_echo_state(ECHO_STATE_ECHOING)

        # Esc cancels active echo playback cleanly
        esc_ev = QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
        assert win._handle_shortcut_key_event(win, esc_ev) is True
        assert fake_thread.stop.called
        assert win.echo_playback_thread is None
        assert win._echo_suppress_vad is False
        assert win.echo_state == ECHO_STATE_LISTENING

        # Active pitch pipe drone pauses Echo Practice & suppresses VAD
        fake_pipe = MagicMock()
        fake_pipe.isRunning.return_value = True
        with patch("app.main.PitchPipeThread", return_value=fake_pipe):
            win._on_pitch_pipe_mode_changed("drone")
            win.play_pitch_pipe()
            assert win._echo_suppress_vad is True
            assert win.echo_state == ECHO_STATE_PAUSED_PIPE
            # Echo playback will not start while pitch pipe is active
            assert win._trigger_echo_playback(np.ones(win.min_segment_samples, dtype=np.int16), win.sample_rate) is False
    finally:
        win.recording = False
        win.pitch_pipe_thread = None
        win.close()
        win.p.terminate()


# ================= 2. Focus-Safe Keyboard Shortcuts =================


def test_focus_safe_keyboard_shortcuts_and_tooltips(qt_app, tmp_path):
    win = _isolated_window(qt_app, tmp_path)
    try:
        assert "(R)" in win.replay_last_button.toolTip()
        assert "(Space)" in win.record_button.toolTip()
        assert "(P)" in win.pitch_pipe_button.toolTip()
        assert "(Esc)" in win.rec_stop_button.toolTip()

        # Single-key shortcuts fire on non-text widgets
        with patch.object(win, "toggle_recording") as mock_rec, patch.object(
            win, "replay_last_clip"
        ) as mock_rep, patch.object(win, "toggle_pitch_pipe_shortcut") as mock_pipe:
            assert win._handle_shortcut_key_event(
                win, QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier)
            ) is True
            assert win._handle_shortcut_key_event(
                win, QKeyEvent(QEvent.KeyPress, Qt.Key_R, Qt.NoModifier)
            ) is True
            assert win._handle_shortcut_key_event(
                win, QKeyEvent(QEvent.KeyPress, Qt.Key_P, Qt.NoModifier)
            ) is True
            assert mock_rec.called
            assert mock_rep.called
            assert mock_pipe.called

        # Focus-safety: ignored inside every text/numeric input widget
        editable_combo = QComboBox(win)
        editable_combo.setEditable(True)
        widgets = (
            QLineEdit(win),
            QTextEdit(win),
            QPlainTextEdit(win),
            QSpinBox(win),
            QDoubleSpinBox(win),
            editable_combo,
        )
        win.show()
        for w in widgets:
            w.setFocus()
            qt_app.processEvents()
            with patch.object(win, "toggle_recording") as mock_rec, patch.object(
                win, "replay_last_clip"
            ) as mock_rep, patch.object(win, "toggle_pitch_pipe_shortcut") as mock_pipe, patch.object(
                win, "toggle_favorite_shortcut"
            ) as mock_fav:
                for key in (Qt.Key_Space, Qt.Key_R, Qt.Key_P, Qt.Key_F):
                    handled = win._handle_shortcut_key_event(
                        w, QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier)
                    )
                    assert handled is False
                assert not mock_rec.called
                assert not mock_rep.called
                assert not mock_pipe.called
                assert not mock_fav.called

        # Modal dialog active -> shortcuts must be blocked by eventFilter
        modal_mock = QDialog(win)
        with patch.object(QApplication, "activeModalWidget", return_value=modal_mock), patch.object(
            win, "toggle_recording"
        ) as mock_rec:
            blocked = win._shortcut_filter.eventFilter(
                win, QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier)
            )
            assert blocked is False
            assert not mock_rec.called

        # Ctrl+1..Ctrl+5 switches tabs and ignores out-of-range indices safely
        assert win._handle_shortcut_key_event(
            win, QKeyEvent(QEvent.KeyPress, Qt.Key_2, Qt.ControlModifier)
        ) is True
        assert win.tabs.currentIndex() == 1
        win.settings["show_advanced_analysis"] = False
        win._update_advanced_tab_visibility()
        assert win.tabs.count() == 4
        assert win._handle_shortcut_key_event(
            win, QKeyEvent(QEvent.KeyPress, Qt.Key_5, Qt.ControlModifier)
        ) is True
        assert win.tabs.currentIndex() == 1  # unchanged when tab 5 hidden

        # F toggles favorite on selected clip in Past Recordings
        wav_path, json_path = _write_dummy_clip(win.recordings_dir, "rec_20261201_100000_001")
        win.refresh_recordings_list()
        win.recordings_list.setCurrentRow(0)
        win.tabs.setCurrentIndex(1)
        win.recordings_list.setFocus()
        qt_app.processEvents()
        assert win._handle_shortcut_key_event(
            win.recordings_list, QKeyEvent(QEvent.KeyPress, Qt.Key_F, Qt.NoModifier)
        ) is True
        assert win.favorite_checkbox.isChecked() is True
        with open(json_path, "r", encoding="utf-8") as f:
            assert json.load(f)["favorite"] is True
    finally:
        win.close()
        win.p.terminate()


# ================= 3. Safe Clip Deletion =================


def test_safe_clip_deletion_trash_and_collision_handling(qt_app, tmp_path):
    win = _isolated_window(qt_app, tmp_path)
    try:
        wav1, json1 = _write_dummy_clip(
            win.recordings_dir, "rec_20261201_110000_001", favorite=True
        )
        wav2, json2 = _write_dummy_clip(
            win.recordings_dir, "rec_20261201_110500_002", favorite=False
        )
        win.refresh_recordings_list()
        assert win.recordings_list.count() == 2

        # Select clip 1 (favorited) and set A/B
        for idx in range(win.recordings_list.count()):
            item = win.recordings_list.item(idx)
            if item.data(Qt.UserRole)["path"] == wav1:
                win.recordings_list.setCurrentRow(idx)
                break
        win._set_ab_clip("A")

        # Cancel deletion -> files stay put
        with patch.object(QMessageBox, "question", return_value=QMessageBox.No) as mock_q:
            win.delete_selected_recording()
            assert mock_q.called
            prompt_msg = mock_q.call_args[0][2]
            assert "Favorite" in prompt_msg or "★" in prompt_msg
        assert os.path.exists(wav1)
        assert os.path.exists(json1)

        # Confirm deletion -> moved to _trash/, A/B cleared, list updated
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            win.delete_selected_recording()
        assert not os.path.exists(wav1)
        assert not os.path.exists(json1)
        trash_dir = os.path.join(win.recordings_dir, "_trash")
        assert os.path.exists(os.path.join(trash_dir, "rec_20261201_110000_001.wav"))
        assert os.path.exists(os.path.join(trash_dir, "rec_20261201_110000_001.json"))
        assert win.ab_paths["A"] is None
        assert win.recordings_list.count() == 1

        # Collision handling: create another clip with the same stem and trash it
        wav1_dup, json1_dup = _write_dummy_clip(
            win.recordings_dir, "rec_20261201_110000_001", favorite=False
        )
        dst_wav, dst_json = move_clip_to_trash(wav1_dup, win.recordings_dir)
        assert os.path.basename(dst_wav) == "rec_20261201_110000_001_1.wav"
        assert os.path.basename(dst_json) == "rec_20261201_110000_001_1.json"
        assert os.path.exists(dst_wav)
        assert os.path.exists(dst_json)
        assert os.path.exists(os.path.join(trash_dir, "rec_20261201_110000_001.wav"))
    finally:
        win.close()
        win.p.terminate()


# ================= 4. Persistent Reading Prompts =================


def test_reading_prompts_persistence_crud_and_corrupted_fallback(qt_app, tmp_path, caplog):
    # Ensure no copyrighted text is bundled in defaults
    for key, _title, text in READING_PROMPTS:
        if key in ("rainbow_passage", "comma_gets_a_cure"):
            assert text == ""

    prompts_path = str(tmp_path / "reading_prompts.json")
    store = {
        "version": 1,
        "slots": {
            "rainbow_passage": "User pasted rainbow copy",
            "comma_gets_a_cure": "",
            "custom": "My quick custom slot",
        },
        "custom_prompts": [
            {"id": "custom_abc", "title": "Warmup Sentences", "text": "Hello world."}
        ],
        "active_key": "rainbow_passage",
    }
    save_reading_prompts(prompts_path, store)
    assert not os.path.exists(prompts_path + ".tmp")
    loaded = load_reading_prompts(prompts_path)
    assert loaded["slots"]["rainbow_passage"] == "User pasted rainbow copy"
    assert loaded["custom_prompts"][0]["title"] == "Warmup Sentences"
    assert loaded["active_key"] == "rainbow_passage"

    # Corrupted JSON fallback logs warning and returns defaults
    with open(prompts_path, "w", encoding="utf-8") as f:
        f.write("{corrupted json")
    with caplog.at_level(logging.WARNING):
        fallback = load_reading_prompts(prompts_path)
    assert fallback["slots"]["rainbow_passage"] == ""
    assert fallback["custom_prompts"] == []
    assert any("reading prompts" in rec.message.lower() for rec in caplog.records)

    # Widget-level Add / Edit / Clear / Delete
    win = _isolated_window(qt_app, tmp_path)
    try:
        # Built-in prompt is read-only and cannot be deleted
        idx_builtin = win.reading_prompt_combo.findData("everyday_keys")
        win.reading_prompt_combo.setCurrentIndex(idx_builtin)
        assert win.reading_prompt_text.isReadOnly() is True
        assert win.prompt_delete_button.isEnabled() is False

        # Named slot can be edited and cleared
        idx_rainbow = win.reading_prompt_combo.findData("rainbow_passage")
        win.reading_prompt_combo.setCurrentIndex(idx_rainbow)
        assert win.reading_prompt_text.isReadOnly() is False
        win.reading_prompt_text.setPlainText("Authorized copy here")
        win._persist_reading_prompts()
        assert load_reading_prompts(win.reading_prompts_path)["slots"]["rainbow_passage"] == "Authorized copy here"
        win._clear_reading_prompt_slot()
        assert win.reading_prompt_text.toPlainText() == ""

        # Add custom prompt
        with patch.object(CustomPromptDialog, "exec_", return_value=QDialog.Accepted), patch.object(
            CustomPromptDialog, "get_prompt", return_value=("My Drill", "One two three")
        ):
            win._add_custom_prompt()
        reloaded = load_reading_prompts(win.reading_prompts_path)
        assert len(reloaded["custom_prompts"]) == 1
        assert reloaded["custom_prompts"][0]["title"] == "My Drill"

        # Edit custom prompt
        with patch.object(CustomPromptDialog, "exec_", return_value=QDialog.Accepted), patch.object(
            CustomPromptDialog, "get_prompt", return_value=("My Drill v2", "Four five six")
        ):
            win._edit_custom_prompt()
        reloaded = load_reading_prompts(win.reading_prompts_path)
        assert reloaded["custom_prompts"][0]["title"] == "My Drill v2"
        assert reloaded["custom_prompts"][0]["text"] == "Four five six"

        # Delete custom prompt with confirmation
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            win._delete_custom_prompt()
        reloaded = load_reading_prompts(win.reading_prompts_path)
        assert reloaded["custom_prompts"] == []
    finally:
        win.close()
        win.p.terminate()


# ================= 5. Input Level Meter Math & Widget =================


def test_input_level_meter_dbfs_alignment_clip_latch_and_quiet_speech(qt_app, tmp_path):
    meter = InputLevelMeter(gate_rms=0.012)

    # Gate marker and live RMS bar use the exact same dBFS mapping
    for gate_rms in (0.001, 0.012, 0.025, 0.050):
        meter.set_gate_threshold(gate_rms)
        meter.update_level(rms=gate_rms, peak=gate_rms, active=True, now=1.0)
        assert meter.gate_ratio() == pytest.approx(meter.rms_ratio(), abs=1e-6)
        assert meter.gate_dbfs == pytest.approx(amplitude_to_dbfs(gate_rms), abs=1e-6)
        assert meter.gate_ratio() == pytest.approx(dbfs_to_ratio(meter.gate_dbfs), abs=1e-6)

    # Silence must NEVER trigger "too quiet"
    meter.reset()
    meter.set_gate_threshold(0.012)
    for step in range(20):
        meter.update_level(rms=0.0005, peak=0.001, active=True, now=float(step) * 0.1)
    assert meter.too_quiet is False

    # Sustained above-gate speech peaking below -29 dBFS triggers "too quiet"
    # Choose gate = 0.005 (~-46 dBFS), speech rms = 0.010 (-40 dBFS), peak = 0.020 (~-34 dBFS)
    meter.reset()
    meter.set_gate_threshold(0.005)
    for step in range(8):
        meter.update_level(rms=0.010, peak=0.020, active=True, now=10.0 + step * 0.1)
    assert meter.too_quiet is True

    # Normal speech peaking above -29 dBFS clears "too quiet"
    meter.update_level(rms=0.08, peak=0.15, active=True, now=11.0)
    assert meter.too_quiet is False

    # Clipping latch for |x| >= 0.98 lasts ~1.75s then clears
    meter.update_level(rms=0.2, peak=INPUT_METER_CLIP_THRESHOLD, active=True, now=20.0)
    assert meter.clip_latched is True
    meter.update_level(rms=0.05, peak=0.1, active=True, now=21.0)
    assert meter.clip_latched is True  # still latched after 1.0s
    meter.update_level(rms=0.05, peak=0.1, active=True, now=22.0)
    assert meter.clip_latched is False  # cleared after > 1.75s

    # Manual clear
    meter.update_level(rms=0.2, peak=0.99, active=True, now=30.0)
    assert meter.clip_latched is True
    meter.clear_clip()
    assert meter.clip_latched is False

    # Verify VoiceTrainApp updates meter from raw audio callback even below noise gate
    win = _isolated_window(qt_app, tmp_path)
    try:
        win.noise_gate_slider.setValue(30)  # 0.030 RMS
        below_gate_chunk = (np.ones(win.chunk_size, dtype=np.float32) * 0.01 * 32767.0).astype(
            np.int16
        )
        win._audio_callback(below_gate_chunk.tobytes(), win.chunk_size, None, 0)
        with patch.object(win, "update_pitch_resonance_weight"), patch.object(
            win, "plot_spectrogram"
        ), patch.object(win.canvas, "draw_idle"):
            win.update_audio_and_ui()
        assert win.input_level_meter.active is True
        assert win.input_level_meter.rms_dbfs == pytest.approx(amplitude_to_dbfs(0.01), abs=0.2)
        assert win.input_level_meter.gate_ratio() == pytest.approx(
            dbfs_to_ratio(amplitude_to_dbfs(0.03)), abs=1e-6
        )
    finally:
        win.close()
        win.p.terminate()


# ================= 6. Upgraded Pitch Pipe Synthesis & UI =================


def test_pitch_pipe_synthesis_accuracy_headroom_envelopes_glide_and_phase():
    sr = 44100
    for timbre in ("sine", "soft_harmonic"):
        tone = synthesize_pitch_pipe_tone(
            220.0, duration_s=1.0, sample_rate=sr, timbre=timbre, amplitude=1.0, fade_ms=12.0
        )
        assert tone.dtype == np.float32
        assert np.all(np.isfinite(tone))
        assert float(np.max(np.abs(tone))) <= PITCH_PIPE_MAX_PEAK + 1e-6
        assert abs(float(tone[0])) < 1e-6
        assert abs(float(tone[-1])) < 1e-6

        # FFT frequency accuracy check
        spec = np.abs(np.fft.rfft(tone * np.hanning(len(tone))))
        freqs = np.fft.rfftfreq(len(tone), d=1.0 / sr)
        peak_hz = float(freqs[int(np.argmax(spec))])
        assert abs(peak_hz - 220.0) <= 1.1

    # Pitch glide monotonicity: check short STFT windows increase toward target and hold target
    glide = synthesize_pitch_pipe_glide(
        261.63, start_freq_hz=196.0, glide_s=0.5, hold_s=0.5, sample_rate=sr, timbre="sine"
    )
    assert abs(float(glide[0])) < 1e-6
    assert abs(float(glide[-1])) < 1e-6
    win_len = 2048
    centers = [int(0.1 * sr), int(0.25 * sr), int(0.4 * sr), int(0.75 * sr)]
    measured_freqs = []
    for c in centers:
        seg = glide[c - win_len // 2 : c + win_len // 2]
        # Zero-crossing / analytic frequency estimate on pure sine
        zc = np.where((seg[:-1] <= 0.0) & (seg[1:] > 0.0))[0]
        periods = np.diff(zc) / sr
        measured_freqs.append(float(1.0 / np.median(periods)))
    assert measured_freqs[0] < measured_freqs[1] < measured_freqs[2]
    assert abs(measured_freqs[-1] - 261.63) < 4.0

    # Phase continuity across consecutive chunk generations
    c1, p1 = synthesize_pitch_pipe_chunk(220.0, 512, sample_rate=sr, phase=0.0, timbre="soft_harmonic", amplitude=0.5)
    c2, p2 = synthesize_pitch_pipe_chunk(220.0, 512, sample_rate=sr, phase=p1, timbre="soft_harmonic", amplitude=0.5)
    c_full, _ = synthesize_pitch_pipe_chunk(220.0, 1024, sample_rate=sr, phase=0.0, timbre="soft_harmonic", amplitude=0.5)
    assert np.allclose(np.concatenate((c1, c2)), c_full, atol=1e-5)

    # Note helpers sanity
    assert hz_to_note_name(440.0) == "A4"
    assert note_name_to_hz("C4") == pytest.approx(midi_to_hz(60), abs=1e-6)


def test_pitch_pipe_popup_and_sing_along_behavior(qt_app, tmp_path):
    win = _isolated_window(qt_app, tmp_path)
    try:
        # Target midpoint reset
        win.settings["target_pitch_min"] = 180.0
        win.settings["target_pitch_max"] = 240.0
        win._on_pitch_pipe_frequency_changed(330.0)
        assert win._pitch_pipe_freq_hz == pytest.approx(330.0)

        win._sync_pitch_pipe_to_target_midpoint(save=True)
        assert win._pitch_pipe_freq_hz == pytest.approx(210.0)
        assert win.settings["pitch_pipe_hz"] is None

        # Mode and timbre persist in settings
        win.pitch_pipe_popup.mode_combo.setCurrentIndex(
            win.pitch_pipe_popup.mode_combo.findData("drone")
        )
        win.pitch_pipe_popup.timbre_combo.setCurrentIndex(
            win.pitch_pipe_popup.timbre_combo.findData("soft_harmonic")
        )
        assert win.settings["pitch_pipe_mode"] == "drone"
        assert win.settings["pitch_pipe_timbre"] == "soft_harmonic"

        # Playing pitch pipe does NOT stop active live recording (sing-along friendly)
        win.recording = True
        fake_pipe = MagicMock()
        fake_pipe.isRunning.return_value = True
        with patch("app.main.PitchPipeThread", return_value=fake_pipe):
            win.play_pitch_pipe()
            assert win.recording is True
            assert win.record_button.isEnabled() is True
    finally:
        win.recording = False
        win.pitch_pipe_thread = None
        win.close()
        win.p.terminate()
