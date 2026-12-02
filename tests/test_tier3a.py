import json
import os
from pathlib import Path
import zipfile

import numpy as np
import pytest

from app.analytics import coupling_frames, coupling_statistics
from app.baselines import (
    assign_profile_to_device,
    get_profile,
    load_profile_store,
    make_profile,
    save_profile_store,
    select_matching_profile,
    set_active_profile,
    signature_from_device_info,
)
from app.backup import (
    BackupValidationError,
    export_backup,
    restore_backup,
    validate_backup,
)
from app.practice import (
    add_practice,
    backfill_missing_days,
    calendar_summary,
    load_practice_log,
    save_practice_log,
)


def test_legacy_baseline_migrates_to_default_without_changing_original(tmp_path):
    legacy = tmp_path / "baseline.json"
    store_path = tmp_path / "baselines.json"
    original = {
        "baseline_pitch": 125,
        "baseline_resonance": 1800,
        "baseline_weight": -3,
    }
    legacy.write_text(json.dumps(original), encoding="utf-8")

    store = load_profile_store(str(store_path), str(legacy))
    profile = get_profile(store)

    assert profile["name"] == "Default"
    assert profile["baselines"]["vowel_a"]["pitch"] == 125
    assert profile["baselines"]["vowel_a"]["centroid"] == 1800
    assert json.loads(legacy.read_text(encoding="utf-8")) == original
    assert json.loads(store_path.read_text(encoding="utf-8"))["profiles"][0]["id"] == profile["id"]


def test_device_signature_ignores_indices_and_auto_match_prefers_most_recent(tmp_path):
    info = {
        "name": "  USB   Headset ",
        "hostApi": 1,
        "defaultSampleRate": 48000,
    }
    signature = signature_from_device_info(info, "WASAPI")
    assert signature == {
        "device_name": "usb headset",
        "host_api": "wasapi",
        "nominal_sample_rate_hz": 48000,
    }
    first = make_profile("Mic A", {"speaking": {"pitch": 120}})
    second = make_profile("Mic A recent", {"speaking": {"pitch": 140}})
    store = {
        "active_profile_id": first["id"],
        "profiles": [
            {**first, "device_signature": signature, "last_used_utc": "2025-01-01T00:00:00Z"},
            {**second, "device_signature": signature, "last_used_utc": "2026-01-01T00:00:00Z"},
        ],
    }
    store = save_profile_store(str(tmp_path / "baselines.json"), store)

    matched = select_matching_profile(store, signature, preferred_id=first["id"])
    assert matched["id"] == first["id"]
    auto_selected = select_matching_profile(store, signature)
    assert auto_selected["id"] == second["id"]
    assert select_matching_profile(store, {**signature, "host_api": "alsa"}) is None

    assigned = assign_profile_to_device(store, first["id"], signature)
    selected = set_active_profile(assigned, second["id"])
    assert get_profile(selected)["id"] == second["id"]


def test_coupling_frames_use_independent_validity_gates_and_minimum_n():
    frames = []
    for index in range(25):
        frames.append({
            "f0_hz": 100 + index,
            "voiced": True,
            "validity": True,
            "formant_valid": index % 2 == 0,
            "h1_h2_star_valid": index % 2 == 0,
            "h1_h2_star_db": -4 + index * 0.1 if index % 2 == 0 else None,
            "loudness_dbfs": -25 + index * 0.05,
        })
    result = coupling_frames(frames)
    assert result["weight"]["n"] == 13
    assert result["weight"]["spearman_rho"] is None
    assert result["weight"]["status"] == "insufficient valid frames"
    assert result["loudness"]["n"] == 25
    assert result["loudness"]["spearman_rho"] == pytest.approx(1.0)
    assert coupling_statistics(range(19), range(19))["spearman_rho"] is None


def test_calendar_backfill_streaks_and_excluded_clip_filtering(tmp_path):
    log = {"schema_version": 1, "days": {}}
    clips = [
        {
            "path": str(tmp_path / "rec_20260101_120000.wav"),
            "stats": {
                "duration": 10, "voiced_frame_percentage": 50,
                "session_id": "session-a",
            },
        },
        {
            "path": str(tmp_path / "man_20260102_120000.wav"),
            "stats": {
                "duration": 20, "voiced_frame_percentage": 25,
                "session_id": "session-a", "exclude_from_trends": True,
            },
        },
        {
            "path": str(tmp_path / "rec_20260103_120000.wav"),
            "stats": {
                "duration": 8, "voiced_frame_percentage": 50,
                "session_id": "session-b",
            },
        },
    ]
    log = backfill_missing_days(log, clips, today="2026-01-04")
    assert log["days"]["2026-01-01"]["voiced_seconds"] == pytest.approx(5)
    assert log["days"]["2026-01-01"]["clip_count"] == 1
    assert "2026-01-02" not in log["days"]
    assert log["days"]["2026-01-03"]["session_count"] == 1

    updated = add_practice(log, "2026-01-04", voiced_seconds=30, session_id="live")
    summary = calendar_summary(updated, today="2026-01-04", weeks=8)
    assert summary["current_streak_days"] == 2
    assert summary["longest_streak_days"] == 2
    assert len(summary["activity"]) == 56

    path = tmp_path / "practice_log.json"
    save_practice_log(str(path), updated)
    loaded = load_practice_log(str(path))
    assert loaded["days"]["2026-01-04"]["session_count"] == 1
    assert json.loads(path.read_text(encoding="utf-8"))


def _write_backup_data(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "settings.json").write_text(json.dumps({
        "theme_mode": "Dark",
        "target_profiles": [{"name": "Default", "pitch": [150, 220]}],
        "active_target_profile": "Default",
    }), encoding="utf-8")
    (root / "baselines.json").write_text(json.dumps({
        "schema_version": 1,
        "active_profile_id": "mic-1",
        "profiles": [{
            "id": "mic-1", "name": "Desk Mic", "baselines": {"vowel_a": {"pitch": 120}},
            "device_signature": None,
        }],
    }), encoding="utf-8")
    (root / "reading_prompts.json").write_text(
        json.dumps({"custom_prompts": [{"id": "p1", "text": "Test"}]}),
        encoding="utf-8",
    )
    (root / "practice_log.json").write_text(
        json.dumps({"schema_version": 1, "days": {}}), encoding="utf-8"
    )
    rec = root / "recordings"
    rec.mkdir()
    (rec / "clip.wav").write_bytes(b"audio")
    (rec / "clip.json").write_text(json.dumps({"duration": 1}), encoding="utf-8")
    trash = rec / "_trash"
    trash.mkdir()
    (trash / "deleted.wav").write_bytes(b"not included")


def test_backup_zip_round_trip_and_trash_exclusion(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    _write_backup_data(source)
    destination.mkdir()
    archive_path = tmp_path / "backup.zip"

    exported = export_backup(str(archive_path), str(source), include_recordings=True)
    inspected = validate_backup(str(archive_path))
    assert exported["includes_recordings"] is True
    assert inspected["recording_file_count"] == 2
    assert not any("_trash" in name for name in inspected["member_names"])

    result = restore_backup(str(archive_path), str(destination))
    assert Path(result["pre_restore_backup"]).is_file()
    assert json.loads((destination / "settings.json").read_text())["theme_mode"] == "Dark"
    assert json.loads((destination / "settings.json").read_text())["target_profiles"][0]["name"] == "Default"
    assert (destination / "recordings" / "clip.wav").read_bytes() == b"audio"
    assert not (destination / "recordings" / "_trash" / "deleted.wav").exists()


def test_backup_rejects_zip_slip_and_tampered_checksum(tmp_path):
    source = tmp_path / "source"
    _write_backup_data(source)
    archive_path = tmp_path / "good.zip"
    export_backup(str(archive_path), str(source))

    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(archive_path, "r") as original, zipfile.ZipFile(
        tampered, "w", compression=zipfile.ZIP_DEFLATED
    ) as changed:
        for info in original.infolist():
            payload = original.read(info.filename)
            if info.filename == "data/settings.json":
                payload += b" "
            changed.writestr(info.filename, payload)
    with pytest.raises(BackupValidationError, match="checksum mismatch"):
        validate_backup(str(tampered))

    zip_slip = tmp_path / "slip.zip"
    with zipfile.ZipFile(archive_path, "r") as original, zipfile.ZipFile(
        zip_slip, "w", compression=zipfile.ZIP_DEFLATED
    ) as changed:
        for info in original.infolist():
            changed.writestr(info.filename, original.read(info.filename))
        changed.writestr("../outside.txt", b"no")
    with pytest.raises(BackupValidationError, match="Unsafe archive path"):
        validate_backup(str(zip_slip))


def test_backup_rejects_absolute_windows_paths(tmp_path):
    source = tmp_path / "source"
    _write_backup_data(source)
    archive_path = tmp_path / "backup.zip"
    export_backup(str(archive_path), str(source))
    malicious = tmp_path / "absolute.zip"
    with zipfile.ZipFile(archive_path, "r") as original, zipfile.ZipFile(
        malicious, "w", compression=zipfile.ZIP_DEFLATED
    ) as changed:
        for info in original.infolist():
            changed.writestr(info.filename, original.read(info.filename))
        changed.writestr("C:/Windows/evil.txt", b"no")
    with pytest.raises(BackupValidationError, match="Unsafe archive path"):
        validate_backup(str(malicious))


def test_backup_rejects_spoofed_member_names_and_oversized_archives(tmp_path, monkeypatch):
    source = tmp_path / "source"
    _write_backup_data(source)
    archive_path = tmp_path / "backup.zip"
    export_backup(str(archive_path), str(source))

    spoofed = tmp_path / "spoofed.zip"
    with zipfile.ZipFile(archive_path, "r") as original, zipfile.ZipFile(
        spoofed, "w", compression=zipfile.ZIP_DEFLATED
    ) as changed:
        for info in original.infolist():
            changed.writestr(info.filename, original.read(info.filename))
        changed.writestr("data/settings.json.evil", b"{}")
    with pytest.raises(BackupValidationError, match="Unexpected backup member"):
        validate_backup(str(spoofed))

    import app.backup as backup_mod
    monkeypatch.setattr(backup_mod, "MAX_ARCHIVE_UNCOMPRESSED_BYTES", 50)
    with pytest.raises(BackupValidationError, match="size limit"):
        validate_backup(str(archive_path))


def _isolated_window(qt_app, tmp_path):
    from unittest.mock import patch
    from PyQt5.QtWidgets import QMessageBox
    from app.main import VoiceTrainApp, load_reading_prompts

    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)
    with patch.object(QMessageBox, "warning"), patch.object(
        VoiceTrainApp, "_get_audio_devices", return_value=[]
    ):
        win = VoiceTrainApp()
    win.audio_dir = str(tmp_path)
    win.recordings_dir = str(rec_dir)
    win.settings_path = str(tmp_path / "settings.json")
    win.baseline_path = str(tmp_path / "baseline.json")
    win.baselines_path = str(tmp_path / "baselines.json")
    win.practice_log_path = str(tmp_path / "practice_log.json")
    win.reading_prompts_path = str(tmp_path / "reading_prompts.json")
    win.reading_prompts_store = load_reading_prompts(win.reading_prompts_path)
    win.baseline_store = save_profile_store(
        win.baselines_path,
        {"schema_version": 1, "active_profile_id": "p-default", "profiles": [{
            **make_profile("Default", {"speaking": {"pitch": 130.0}}),
            "id": "p-default",
        }]},
    )
    win.active_baseline_profile_id = "p-default"
    win.baselines = dict(get_profile(win.baseline_store, "p-default")["baselines"])
    win.practice_log = {"schema_version": 1, "days": {}}
    win._rebuild_reading_prompt_combo(select_key="everyday_keys")
    win.refresh_recordings_list()
    return win


def test_app_mic_profile_auto_switch_mismatch_metadata_and_diagnostics(tmp_path):
    from PyQt5.QtWidgets import QApplication
    from app.dialogs import build_diagnostic_report

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_app = QApplication.instance() or QApplication([])
    win = _isolated_window(qt_app, tmp_path)
    try:
        sig_usb = signature_from_device_info(
            {"name": "USB Condenser", "defaultSampleRate": 48000}, "WASAPI"
        )
        sig_headset = signature_from_device_info(
            {"name": "Headset Mic", "defaultSampleRate": 16000}, "WASAPI"
        )
        prof_usb = {
            **make_profile("Studio USB", {"speaking": {"pitch": 190.0}}, sig_usb),
            "id": "p-usb",
        }
        win.baseline_store["profiles"].append(prof_usb)
        win.baseline_store = save_profile_store(win.baselines_path, win.baseline_store)
        win._refresh_baseline_profile_controls()

        # Unmatched mic shows warning + calibrate CTA
        win.settings["auto_switch_calibration_profile"] = True
        with patch_device_signature(win, sig_headset):
            win._handle_input_device_profile_change()
        assert win.settings["baseline_profile_match_status"] in (
            "not assigned to current microphone", "microphone mismatch"
        )
        assert win.baseline_profile_mismatch_label.isHidden() is False
        assert win.calibrate_new_mic_profile_button.isHidden() is False

        # Matched mic auto-switches and hides warning
        with patch_device_signature(win, sig_usb):
            win._handle_input_device_profile_change()
        assert win.active_baseline_profile_id == "p-usb"
        assert win.settings["active_baseline_profile_name"] == "Studio USB"
        assert win.settings["baseline_profile_match_status"] == "matched"
        assert win.baseline_profile_mismatch_label.isHidden() is True
        assert win.calibrate_new_mic_profile_button.isHidden() is True

        # Saving a clip records active calibration profile id & name
        pcm = (0.15 * 32767.0 * np.sin(
            2.0 * np.pi * 200.0 * np.arange(int(0.6 * win.sample_rate)) / win.sample_rate
        )).astype(np.int16)
        win._save_speech_segment(pcm, allow_echo=False, source="vad")
        for w in list(win.analysis_threads.values()):
            w.wait(5000)
        qt_app.processEvents()
        meta_path = os.path.splitext(win.last_recording_path)[0] + ".json"
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        assert meta["calibration_profile_id"] == "p-usb"
        assert meta["calibration_profile_name"] == "Studio USB"

        # Diagnostics report exposes active profile and match status
        report = build_diagnostic_report(win.settings, [], [])
        assert "Studio USB (p-usb)" in report
        assert "Microphone profile match: matched" in report
    finally:
        win.close()
        win.p.terminate()


def patch_device_signature(win, sig):
    from unittest.mock import patch
    return patch.object(win, "_selected_input_device_signature", return_value=sig)


def test_app_coupling_analysis_frames_and_scopes(tmp_path):
    from PyQt5.QtWidgets import QApplication
    from app.dsp import HAS_PARSELMOUTH

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_app = QApplication.instance() or QApplication([])
    win = _isolated_window(qt_app, tmp_path)
    try:
        # Analyze synthetic harmonic speech-like tone (f0=180Hz)
        sr = 16000
        t = np.arange(int(0.8 * sr), dtype=np.float32) / sr
        sig = np.zeros_like(t)
        for h in range(1, 12):
            sig += (0.25 / h) * np.sin(2.0 * np.pi * 180.0 * h * t)
        pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
        stats = win._analyze_clip(pcm, sample_rate=sr, settings=win.settings, baselines=win.baselines)
        frames = stats.get("measurement_frames", [])
        assert len(frames) > 0
        coupled = coupling_frames(frames)
        assert coupled["counts"]["loudness_valid_frames"] > 0
        if HAS_PARSELMOUTH:
            # Verify h1_h2_star_db / h1_h2_star_valid fields are populated cleanly
            assert any("h1_h2_star_valid" in f for f in frames)

        # Save one personal clip and one exclude_from_trends clip and verify scope filtering
        fake_frames = [
            {
                "f0_hz": 180.0 + i,
                "voiced": True,
                "validity": True,
                "formant_valid": True,
                "h1_h2_star_valid": True,
                "h1_h2_star_db": -2.0 + 0.1 * i,
                "loudness_dbfs": -24.0 + 0.1 * i,
            }
            for i in range(22)
        ]
        p_personal = Path(win.recordings_dir) / "rec_20261201_100000.wav"
        p_personal.write_bytes(b"RIFF")
        (Path(win.recordings_dir) / "rec_20261201_100000.json").write_text(
            json.dumps({
                "duration": 1.0,
                "analysis_status": "complete",
                "session_id": win.practice_session_id,
                "exclude_from_trends": False,
                "measurement_frames": fake_frames[:12],
            }),
            encoding="utf-8",
        )
        p_ref = Path(win.recordings_dir) / "imp_20261201_100500.wav"
        p_ref.write_bytes(b"RIFF")
        (Path(win.recordings_dir) / "imp_20261201_100500.json").write_text(
            json.dumps({
                "duration": 1.0,
                "analysis_status": "complete",
                "session_id": win.practice_session_id,
                "exclude_from_trends": True,
                "source": "imported",
                "measurement_frames": fake_frames[12:],
            }),
            encoding="utf-8",
        )
        win.refresh_recordings_list()
        win.coupling_scope_combo.setCurrentIndex(win.coupling_scope_combo.findData("filtered"))
        win.coupling_include_excluded_checkbox.setChecked(False)
        qt_app.processEvents()
        # Only personal clip's 12 frames (< 20) -> rho unavailable
        assert "valid corrected-weight frames 12" in win.coupling_status_label.text()
        assert "rho unavailable (n < 20)" in win.coupling_status_label.text()

        # Including excluded clip reaches 22 frames (>= 20) -> computes rho
        win.coupling_include_excluded_checkbox.setChecked(True)
        qt_app.processEvents()
        assert "valid corrected-weight frames 22" in win.coupling_status_label.text()
        assert "rho=" in win.coupling_status_label.text()
    finally:
        win.close()
        win.p.terminate()


def test_app_backup_restore_reloads_state_without_overwrite(tmp_path):
    from unittest.mock import patch
    from PyQt5.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox
    from app.dialogs import SettingsDialog

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_app = QApplication.instance() or QApplication([])

    backup_src = tmp_path / "backup_src"
    _write_backup_data(backup_src)
    archive_path = tmp_path / "restore_test.zip"
    export_backup(str(archive_path), str(backup_src), include_recordings=True)

    win = _isolated_window(qt_app, tmp_path / "live_app")
    try:
        win.settings["theme_mode"] = "Slate"
        win._save_settings()
        save_practice_log(win.practice_log_path, win.practice_log)

        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(archive_path), "ZIP")), \
             patch.object(QMessageBox, "question", return_value=QMessageBox.Yes), \
             patch.object(QMessageBox, "information"), \
             patch.object(SettingsDialog, "exec_", lambda self: (self._import_backup(), QDialog.Accepted)[1]):
            win.open_settings()

        # Restored settings & calibration profile & pre-restore backup must survive open_settings()
        assert win.settings["theme_mode"] == "Dark"
        assert get_profile(win.baseline_store)["name"] == "Desk Mic"
        backups_dir = Path(win.audio_dir) / "backups"
        assert any(p.name.startswith("pre_restore_") for p in backups_dir.iterdir())
        # Restored setting must also be persisted on disk (not overwritten with "Slate")
        persisted = json.loads(Path(win.settings_path).read_text(encoding="utf-8"))
        assert persisted["theme_mode"] == "Dark"
    finally:
        win.close()
        win.p.terminate()
