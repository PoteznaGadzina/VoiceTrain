import csv
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf
from PyQt5.QtCore import QEvent, QPointF, Qt
from PyQt5.QtGui import QKeyEvent
from PyQt5.QtWidgets import QApplication, QMessageBox

from app.dialogs import (
    DEFAULT_SETTINGS,
    DeriveTargetProfileDialog,
    ImportAudioDialog,
    SettingsDialog,
    TrimClipDialog,
)
from app.drills import (
    DecouplingDrillState,
    DrillsTabWidget,
    SOVTDrillState,
    TargetHoldDrillState,
    VoicedSessionTimer,
    VowelSweepDrillState,
)
from app.library import (
    BatchReanalyzeWorker,
    ImportAudioWorker,
    ImportDurationExceededError,
    MAX_IMPORT_DURATION_S,
    atomic_write_json,
    build_import_file_filter,
    derive_target_profile_from_stats,
    export_summary_csv,
    filter_recording_entries,
    load_and_prepare_imported_audio,
    normalize_clip_metadata,
    normalize_tags,
    sanitize_for_strict_json,
    slice_pcm_audio,
)
from app.main import VoiceTrainApp, load_reading_prompts
from app.playback import (
    InteractivePlaybackThread,
    apply_edge_ramp,
    original_time_to_playback,
    playback_time_to_original,
    time_stretch_audio,
    wsola_time_stretch,
)


@pytest.fixture(scope="module")
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _isolated_window(qt_app, tmp_path):
    rec_dir = tmp_path / "audio"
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


def _write_clip(
    rec_dir,
    stem,
    *,
    sample_rate=16000,
    duration_s=1.0,
    favorite=False,
    notes="",
    tags=(),
    source="vad",
    exclude_from_trends=False,
    extra_stats=None,
):
    wav_path = os.path.join(str(rec_dir), f"{stem}.wav")
    json_path = os.path.join(str(rec_dir), f"{stem}.json")
    t = np.arange(int(sample_rate * duration_s), dtype=np.float32) / sample_rate
    pcm = (0.2 * 32767.0 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.int16)
    sf.write(wav_path, pcm, sample_rate, subtype="PCM_16")
    meta = {
        "duration": round(duration_s, 2),
        "notes": notes,
        "favorite": bool(favorite),
        "tags": list(tags),
        "source": source,
        "exclude_from_trends": bool(exclude_from_trends),
        "analysis_status": "complete",
        "avg_pitch": 220.0,
        "avg_note": "A3",
        "avg_res_pct": 12.0,
        "avg_weight_db": -3.5,
        "avg_hnr_db": 18.0,
        "target_pct": 80.0,
        "contour_times": [0.0, 0.5, 1.0],
        "contour_pitches": [218.0, 220.0, 222.0],
        "brightness_voiced_median_hz": 1850.0,
        "brightness_speaking_relative_median_pct": 14.0,
        "brightness_methodology": {
            "version": 1,
            "fmin_hz": 300.0,
            "fmax_hz": 4000.0,
            "mode": "voiced",
        },
    }
    if extra_stats:
        meta.update(extra_stats)
    atomic_write_json(json_path, meta)
    return wav_path, json_path


# ================= 1. Guided Drills & Voiced Timer =================


def test_target_hold_drill_grace_window_and_confidence_gating():
    drill = TargetHoldDrillState(
        metric_pair="pitch_brightness", goal_seconds=1.0, grace_seconds=0.20
    )

    # Unvoiced / NaN / rejected frames never advance progress
    snap = drill.update(
        0.5,
        valid_voiced=False,
        pitch_hz=np.nan,
        brightness_pct=15.0,
        brightness_valid=True,
        pitch_bounds=(165.0, 255.0),
        brightness_bounds=(5.0, 25.0),
    )
    assert snap["held_seconds"] == pytest.approx(0.0)
    assert snap["in_target"] is False

    # Valid frames inside target advance progress
    snap = drill.update(
        0.6,
        valid_voiced=True,
        pitch_hz=210.0,
        brightness_pct=15.0,
        brightness_valid=True,
        pitch_bounds=(165.0, 255.0),
        brightness_bounds=(5.0, 25.0),
    )
    assert snap["held_seconds"] == pytest.approx(0.6)
    assert snap["in_target"] is True

    # Brief unvoiced dip <= 0.20s enters grace window without resetting held_seconds
    snap = drill.update(
        0.15,
        valid_voiced=False,
        pitch_hz=None,
        brightness_pct=None,
        brightness_valid=False,
        pitch_bounds=(165.0, 255.0),
        brightness_bounds=(5.0, 25.0),
    )
    assert snap["in_grace"] is True
    assert snap["held_seconds"] == pytest.approx(0.6)

    # Resuming inside target clears grace and completes the hold
    snap = drill.update(
        0.45,
        valid_voiced=True,
        pitch_hz=212.0,
        brightness_pct=14.0,
        brightness_valid=True,
        pitch_bounds=(165.0, 255.0),
        brightness_bounds=(5.0, 25.0),
    )
    assert snap["completed_count"] == 1
    assert snap["held_seconds"] == pytest.approx(0.0)

    # Gap exceeding grace (> 0.20s) resets progress
    drill.update(
        0.5,
        valid_voiced=True,
        pitch_hz=210.0,
        brightness_pct=15.0,
        brightness_valid=True,
        pitch_bounds=(165.0, 255.0),
        brightness_bounds=(5.0, 25.0),
    )
    snap = drill.update(
        0.30,
        valid_voiced=False,
        pitch_hz=None,
        brightness_pct=None,
        brightness_valid=False,
        pitch_bounds=(165.0, 255.0),
        brightness_bounds=(5.0, 25.0),
    )
    assert snap["held_seconds"] == pytest.approx(0.0)
    assert snap["in_grace"] is False


def test_sovt_drill_tracks_continuity_only_without_resonance_or_weight_penalty():
    sovt = SOVTDrillState(preset="lip_trill", duration_s=5.0, cycle_s=4.0)
    # SOVT update signature intentionally does not inspect resonance/weight/brightness
    for p in (180.0, 190.0, 200.0, 210.0):
        snap = sovt.update(0.25, valid_voiced=True, pitch_hz=p)
    assert snap["voiced_seconds"] == pytest.approx(1.0)
    assert snap["continuity_pct"] == pytest.approx(100.0)
    assert snap["smooth"] is True
    assert "resonance" not in snap
    assert "weight" not in snap


def test_vowel_sweep_readiness_and_sequence_progression():
    incomplete = {"vowel_u": {"f1": 340.0, "f2": 900.0}}
    not_ready = VowelSweepDrillState.check_readiness(incomplete, has_parselmouth=True)
    assert not_ready["ready"] is False
    assert "/a/" in not_ready["missing_vowels"]
    assert "/i/" in not_ready["missing_vowels"]

    no_pm = VowelSweepDrillState.check_readiness(
        {
            "vowel_u": {"f1": 340.0, "f2": 900.0},
            "vowel_a": {"f1": 750.0, "f2": 1250.0},
            "vowel_i": {"f1": 300.0, "f2": 2300.0},
        },
        has_parselmouth=False,
    )
    assert no_pm["ready"] is False
    assert "praat-parselmouth" in no_pm["reason"]

    baselines = {
        "vowel_u": {"f1": 340.0, "f2": 900.0},
        "vowel_a": {"f1": 750.0, "f2": 1250.0},
        "vowel_i": {"f1": 300.0, "f2": 2300.0},
    }
    sweep = VowelSweepDrillState(hold_goal_s=0.4)
    assert sweep.target_vowel == "/u/"
    for f1, f2, expected_next in (
        (345.0, 910.0, "/a/"),
        (745.0, 1240.0, "/i/"),
        (305.0, 2290.0, "/u/"),
    ):
        snap = sweep.update(
            0.5,
            valid_voiced=True,
            f1_hz=f1,
            f2_hz=f2,
            formant_valid=True,
            brightness_pct=10.0,
            brightness_valid=True,
            baselines=baselines,
        )
        assert snap["target_vowel"] == expected_next
    assert snap["completed_sweeps"] == 1


def test_decoupling_drill_warns_on_low_confidence_weight():
    dec = DecouplingDrillState(pitch_bounds=(160.0, 260.0), weight_bounds=(-8.0, -1.0))
    snap = dec.update(
        valid_voiced=True,
        pitch_hz=210.0,
        weight_shift_db=-4.0,
        weight_valid=False,
    )
    assert snap["weight_confidence_warning"] is True
    assert snap["point_count"] == 0

    for hz in dec.pitch_targets():
        snap = dec.update(
            valid_voiced=True,
            pitch_hz=hz,
            weight_shift_db=-4.0,
            weight_valid=True,
        )
    assert snap["weight_confidence_warning"] is False
    assert snap["steps_visited"] == [0, 1, 2]
    assert snap["weight_in_band_pct"] == pytest.approx(100.0)


def test_voiced_session_timer_excludes_silence_and_supports_snooze_reset(qt_app):
    timer = VoicedSessionTimer(rest_cue_enabled=True, rest_cue_interval_min=1.0)
    # 90s of unvoiced/silence wall-clock time must NOT trigger 1-minute voiced cue
    triggered = timer.tick(90.0, is_voiced=False, paused=False)
    assert triggered is False
    assert timer.voiced_seconds == pytest.approx(0.0)
    assert timer.total_session_seconds == pytest.approx(90.0)

    # 60s of voiced speaking triggers cue
    assert timer.tick(60.0, is_voiced=True, paused=False) is True
    assert timer.rest_cue_active is True

    # Snooze hides cue for 5 min (300s)
    timer.snooze(5.0)
    assert timer.rest_cue_active is False
    assert timer.tick(120.0, is_voiced=True, paused=False) is False
    assert timer.tick(185.0, is_voiced=True, paused=False) is True

    # Reset clears active cue and schedules next interval
    timer.reset_cue()
    assert timer.rest_cue_active is False

    # Verify DrillsTabWidget rest-cue text contains non-medical educational wording only
    widget = DrillsTabWidget(
        get_settings=lambda: dict(DEFAULT_SETTINGS),
        get_baselines=lambda: {},
        get_active_profile=lambda: {},
    )
    banner_txt = widget.rest_banner_label.text().lower()
    assert "water" in banner_txt or "vocal break" in banner_txt
    assert "diagnos" not in banner_txt and "disorder" not in banner_txt


# ================= 2. Interactive Playback, Seek, Loop & Speed =================


def test_playback_timeline_mapping_and_time_stretch_and_wsola():
    # Exact playback <-> original timestamp mapping at 0.75x and 1.0x
    assert playback_time_to_original(4.0, 0.75, 10.0) == pytest.approx(3.0)
    assert original_time_to_playback(3.0, 0.75, 13.3333) == pytest.approx(4.0)
    assert playback_time_to_original(2.5, 1.0, 5.0) == pytest.approx(2.5)

    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    tone = 0.4 * np.sin(2.0 * np.pi * 200.0 * t).astype(np.float32)

    # Edge ramp ensures smooth fade-in and fade-out
    ramped = apply_edge_ramp(np.ones(1000, dtype=np.float32), sr, ramp_ms=8.0)
    assert abs(float(ramped[0])) < 1e-4
    assert abs(float(ramped[-1])) < 1e-4

    # Default time_stretch_audio at 0.75x extends duration ~1/0.75x
    stretched_lib, backend_lib = time_stretch_audio(tone, sr, speed=0.75, prefer_librosa=True)
    assert len(stretched_lib) > len(tone) * 1.25
    assert np.all(np.isfinite(stretched_lib))

    # Forced pure-NumPy WSOLA fallback
    stretched_wsola, backend_wsola = time_stretch_audio(tone, sr, speed=0.75, prefer_librosa=False)
    assert backend_wsola == "wsola"
    assert len(stretched_wsola) > len(tone) * 1.25
    assert np.all(np.isfinite(stretched_wsola))
    # Direct wsola helper
    wsola_direct = wsola_time_stretch(tone, sr, 0.75)
    assert len(wsola_direct) == pytest.approx(len(tone) / 0.75, abs=400)


def test_interactive_playback_thread_seek_and_ab_loop(qt_app):
    sr = 16000
    pcm = (0.15 * 32767.0 * np.sin(2.0 * np.pi * 220.0 * np.arange(int(0.8 * sr)) / sr)).astype(
        np.int16
    )

    written_chunks = []

    class FakeStream:
        def write(self, data):
            written_chunks.append(len(data))

        def stop_stream(self):
            pass

        def close(self):
            pass

    fake_p = MagicMock()
    fake_p.open.return_value = FakeStream()

    positions = []
    thread = InteractivePlaybackThread(
        fake_p,
        pcm,
        sr,
        chunk_size=512,
        speed=0.75,
        original_duration_s=0.6,
        start_time_s=0.1,
        loop_start_s=0.15,
        loop_end_s=0.25,
        loop_enabled=True,
    )
    thread.position_changed.connect(positions.append)
    thread.start()

    # Wait briefly for a couple chunks + loop wrap, then test seek & clean stop
    qt_app.processEvents()
    thread.seek(999.0)  # clamped cleanly to original_duration_s
    for _ in range(15):
        qt_app.processEvents()
        if len(written_chunks) >= 3:
            break
        thread.msleep(15)
    thread.stop()
    assert thread.wait(3000) is True
    assert len(written_chunks) >= 1
    assert all(0.0 <= p <= 0.61 for p in positions)


# ================= 3. External Audio Import & Derive Target Profile =================


def test_external_audio_import_downmix_resample_limits_and_trends_exclusion(qt_app, tmp_path):
    # Create stereo 48 kHz WAV and test downmix + resampling to 44.1 kHz
    src_sr = 48000
    dur = 0.6
    t = np.arange(int(src_sr * dur), dtype=np.float32) / src_sr
    ch1 = 0.3 * np.sin(2.0 * np.pi * 220.0 * t)
    ch2 = 0.1 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.column_stack([ch1, ch2])
    src_wav = tmp_path / "goal_stereo.wav"
    sf.write(str(src_wav), stereo, src_sr, subtype="PCM_16")

    prep = load_and_prepare_imported_audio(str(src_wav), target_sample_rate=44100)
    assert prep["pcm"].dtype == np.int16
    assert prep["sample_rate"] == 44100
    assert abs(prep["imported_duration_s"] - dur) < 0.05

    # Duration limit guard (> max_duration_s raises unless trim_to_max=True)
    long_t = np.arange(int(src_sr * 1.6), dtype=np.float32) / src_sr
    long_wav = tmp_path / "long_stereo.wav"
    sf.write(str(long_wav), 0.2 * np.sin(2.0 * np.pi * 220.0 * long_t), src_sr, subtype="PCM_16")
    with pytest.raises(ImportDurationExceededError):
        load_and_prepare_imported_audio(
            str(long_wav), target_sample_rate=44100, max_duration_s=1.0, trim_to_max=False
        )
    trimmed_prep = load_and_prepare_imported_audio(
        str(long_wav), target_sample_rate=44100, max_duration_s=1.0, trim_to_max=True
    )
    assert trimmed_prep["trimmed_on_import"] is True
    assert trimmed_prep["imported_duration_s"] <= 1.05

    # Corrupt file produces clean ValueError
    bad_file = tmp_path / "corrupt.wav"
    bad_file.write_bytes(b"not-a-valid-audio-file")
    with pytest.raises(ValueError):
        load_and_prepare_imported_audio(str(bad_file), target_sample_rate=44100)

    # ImportAudioWorker creates imp_*.wav + strict-JSON sidecar with exclude_from_trends=True
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    win = _isolated_window(qt_app, tmp_path / "app_home")
    try:
        worker = ImportAudioWorker(
            source_path=str(src_wav),
            recordings_dir=win.recordings_dir,
            target_sample_rate=win.sample_rate,
            analyze_clip_fn=win._analyze_clip,
            settings=win.settings,
            baselines=win.baselines,
            exclude_from_trends=True,
            tags=["reference", "milestone"],
        )
        imported = []
        worker.import_ready.connect(lambda p, m: imported.append((p, m)))
        worker.start()
        assert worker.wait(10000) is True
        qt_app.processEvents()
        assert len(imported) == 1
        imp_path, imp_meta = imported[0]
        assert os.path.basename(imp_path).startswith("imp_")
        assert imp_meta["source"] == "imported"
        assert imp_meta["exclude_from_trends"] is True
        assert imp_meta["tags"] == ["reference", "milestone"]

        # Normal clip + reference clip -> refresh_trends skips exclude_from_trends=True
        _write_clip(
            win.recordings_dir,
            "rec_20261201_120000_001",
            source="vad",
            exclude_from_trends=False,
        )
        win.refresh_recordings_list()
        win.refresh_trends()
        assert "1 reference clip(s) skipped" in win.trends_filter_status.text()
    finally:
        win.close()
        win.p.terminate()


def test_derive_target_profile_from_gated_frames_and_warnings(qt_app):
    # Mix valid frames with unvoiced, NaN, and rejected brightness/formant frames
    frames = []
    for i in range(10):
        frames.append(
            {
                "voiced": True,
                "validity": True,
                "f0_hz": 180.0 + i * 5.0,  # 180..225 Hz
                "brightness_valid": True,
                "brightness_relative_pct": 10.0 + i * 1.0,  # 10..19%
                "weight_shift_db": -6.0 + i * 0.2,  # -6.0..-4.2 dB
                "hnr_db": 15.0 + i * 0.5,
            }
        )
    # Invalid outliers that MUST be ignored
    frames.extend(
        [
            {"voiced": False, "validity": False, "f0_hz": 450.0, "brightness_valid": False, "brightness_relative_pct": 95.0, "weight_shift_db": 20.0, "hnr_db": 2.0},
            {"voiced": True, "validity": True, "f0_hz": float("nan"), "brightness_valid": False, "brightness_relative_pct": float("nan"), "weight_shift_db": None, "hnr_db": None},
        ]
    )

    result = derive_target_profile_from_stats(
        {"measurement_frames": frames}, profile_name="Goal Voice"
    )
    prof = result["profile"]
    assert prof["name"] == "Goal Voice"
    assert result["counts"]["pitch"] == 10
    assert result["warnings"] == []
    assert 180.0 <= prof["pitch"][0] < prof["pitch"][1] <= 225.0
    assert 10.0 <= prof["resonance"][0] < prof["resonance"][1] <= 19.0
    # Strict JSON check
    dumped = json.dumps(sanitize_for_strict_json(prof), allow_nan=False)
    assert "NaN" not in dumped

    # Insufficient frames emits clear per-metric warning without inventing ranges
    sparse = derive_target_profile_from_stats({"measurement_frames": frames[:2]})
    assert sparse["profile"]["pitch"] is None
    assert len(sparse["warnings"]) == 4

    # Dialog duplicate-name guard and range validation
    dlg = DeriveTargetProfileDialog(result, existing_names=["Default", "Goal Voice"])
    assert dlg.activate_checkbox.isChecked() is True


# ================= 4. Recording Library Scaling & Operations =================


def test_library_metadata_compat_filtering_trim_batch_and_export(qt_app, tmp_path):
    # Legacy JSON without Tier 2 fields normalizes safely
    legacy = normalize_clip_metadata({"favorite": True, "notes": "old take"})
    assert legacy["tags"] == []
    assert legacy["source"] == "vad"
    assert legacy["exclude_from_trends"] is False

    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    now = datetime(2026, 12, 1, 15, 0, 0)
    p1, j1 = _write_clip(
        rec_dir,
        "rec_20261201_140000_001",
        favorite=True,
        notes="bright morning resonance",
        tags=["Warmup", "milestone", "warmup"],
        source="vad",
    )
    p2, j2 = _write_clip(
        rec_dir,
        "imp_20261115_100000_001",
        favorite=False,
        notes="speaker reference",
        tags=["reference"],
        source="imported",
        exclude_from_trends=True,
    )
    entries = [
        {"path": p1, "base_label": "rec 1", "stats": json.loads(Path(j1).read_text()), "timestamp_dt": now - timedelta(hours=1), "timestamp_str": "2026-12-01 14:00:00"},
        {"path": p2, "base_label": "imp 2", "stats": json.loads(Path(j2).read_text()), "timestamp_dt": now - timedelta(days=20), "timestamp_str": "2026-11-15 10:00:00"},
    ]
    assert len(filter_recording_entries(entries, query="morning")) == 1
    assert len(filter_recording_entries(entries, favorites_only=True)) == 1
    assert len(filter_recording_entries(entries, source_filter="references")) == 1
    assert len(filter_recording_entries(entries, source_filter="my")) == 1
    assert len(filter_recording_entries(entries, required_tags=["warmup"])) == 1
    assert len(filter_recording_entries(entries, date_filter="7d", now=now)) == 1
    assert len(filter_recording_entries(entries, date_filter="30d", now=now)) == 2

    # Trim PCM with click-free ramps
    sr = 16000
    pcm = (0.25 * 32767.0 * np.ones(sr, dtype=np.float32)).astype(np.int16)
    sliced = slice_pcm_audio(pcm, sr, 0.2, 0.7)
    assert abs(len(sliced) - int(0.5 * sr)) <= 2
    assert abs(int(sliced[0])) < 50 and abs(int(sliced[-1])) < 50

    # BatchReanalyzeWorker preserves notes/favorite/tags/source/exclude_from_trends
    win = _isolated_window(qt_app, tmp_path / "win_home")
    try:
        # Put copies in win.recordings_dir
        wp1, jp1 = _write_clip(
            win.recordings_dir,
            "rec_20261201_140000_001",
            favorite=True,
            notes="keep me",
            tags=["milestone"],
            source="manual",
            exclude_from_trends=True,
        )
        wp2, jp2 = _write_clip(win.recordings_dir, "rec_20261201_140500_002")

        worker = BatchReanalyzeWorker([wp1, wp2], win._analyze_clip, win.settings, win.baselines)
        summaries = []
        worker.finished_batch.connect(summaries.append)
        worker.start()
        assert worker.wait(10000) is True
        qt_app.processEvents()
        assert summaries[-1]["succeeded"] == 2
        reloaded = json.loads(Path(jp1).read_text(encoding="utf-8"))
        assert reloaded["favorite"] is True
        assert reloaded["notes"] == "keep me"
        assert reloaded["tags"] == ["milestone"]
        assert reloaded["source"] == "manual"
        assert reloaded["exclude_from_trends"] is True

        # Batch CSV export
        csv_out = tmp_path / "summary.csv"
        win.refresh_recordings_list()
        written_rows = export_summary_csv(str(csv_out), win._all_recording_entries)
        assert written_rows == 2
        with open(csv_out, "r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 2

        # Manual continuous record >10s saves source == "manual"
        win.capture_mode_combo.setCurrentIndex(win.capture_mode_combo.findData("manual"))
        long_pcm = (0.12 * 32767.0 * np.sin(2.0 * np.pi * 210.0 * np.arange(int(12.0 * win.sample_rate)) / win.sample_rate)).astype(
            np.int16
        )
        with patch.object(win, "_analyze_clip", return_value={"duration": 12.0}):
            win._save_speech_segment(long_pcm, allow_echo=False, source="manual")
        for w in list(win.analysis_threads.values()):
            w.wait(5000)
        qt_app.processEvents()
        assert win.last_recording_path is not None
        assert os.path.basename(win.last_recording_path).startswith("man_")
        man_meta = json.loads(
            Path(os.path.splitext(win.last_recording_path)[0] + ".json").read_text(encoding="utf-8")
        )
        assert man_meta["source"] == "manual"
        assert man_meta["duration"] >= 11.5

        # Batch soft-delete moves all selected clips into _trash/
        win.refresh_recordings_list()
        win.recordings_list.selectAll()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            win.delete_selected_recording()
        trash_dir = os.path.join(win.recordings_dir, "_trash")
        assert os.path.isdir(trash_dir)
        assert len([f for f in os.listdir(win.recordings_dir) if f.endswith(".wav")]) == 0
        assert len([f for f in os.listdir(trash_dir) if f.endswith(".wav")]) >= 3
    finally:
        win.close()
        win.p.terminate()


# ================= 5. Tier 2 UI, Shortcuts, Scrubbing & Settings =================


def test_tier2_tabs_shortcuts_search_guard_and_settings_tabs(qt_app, tmp_path):
    win = _isolated_window(qt_app, tmp_path)
    try:
        # 5 tabs when Advanced Analysis visible: Live, Past Recordings, Trends, Drills, Advanced
        assert win.tabs.count() == 5
        assert win._handle_shortcut_key_event(
            win, QKeyEvent(QEvent.KeyPress, Qt.Key_4, Qt.ControlModifier)
        ) is True
        assert win.tabs.currentIndex() == 3  # Drills tab

        # Single-key shortcuts blocked while typing in search or tags QLineEdit
        win.tabs.setCurrentIndex(1)
        for widget in (win.rec_search_edit, win.clip_tags_edit):
            widget.setEnabled(True)
            widget.setFocus()
            qt_app.processEvents()
            assert win._handle_shortcut_key_event(
                widget, QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier)
            ) is False
            assert win._handle_shortcut_key_event(
                widget, QKeyEvent(QEvent.KeyPress, Qt.Key_F, Qt.NoModifier)
            ) is False

        # Scrub/region helpers clamp and sync cleanly on a plotted clip
        _write_clip(win.recordings_dir, "rec_20261201_160000_001", duration_s=2.0)
        win.refresh_recordings_list()
        win.recordings_list.setCurrentRow(0)
        win._seek_selected_clip(1.25)
        assert win._playhead_time_s == pytest.approx(1.25)
        win._seek_selected_clip(99.0)
        assert win._playhead_time_s == pytest.approx(2.0)
        win.clear_loop_region()
        assert win._loop_region is None

        # SettingsDialog keeps all scrollable tabs including Practice Timer & Capture and Backup & Restore
        dlg = SettingsDialog(dict(DEFAULT_SETTINGS), win, [], [])
        assert dlg.tabs.count() == 6
        assert dlg.rest_cue_enabled_checkbox.isChecked() is True
        assert dlg.include_recordings_checkbox.isChecked() is False
        dlg.close()

        # Esc cleanly stops active playback thread
        fake_pb = MagicMock()
        fake_pb.isRunning.return_value = True
        win.playback_thread = fake_pb
        assert win._handle_shortcut_key_event(
            win, QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
        ) is True
        assert fake_pb.stop.called

        # ImportAudioDialog and TrimClipDialog basics
        imp_dlg = ImportAudioDialog("goal.mp3", 150.0, 44100, 2, max_duration_s=120.0)
        assert imp_dlg.get_options()["exclude_from_trends"] is True
        imp_dlg.close()

        trim_dlg = TrimClipDialog("sample.wav", 4.0, start_s=0.5, end_s=2.5)
        assert trim_dlg.get_result() == ("copy", 0.5, 2.5)
        trim_dlg.close()
    finally:
        win.close()
        win.p.terminate()
