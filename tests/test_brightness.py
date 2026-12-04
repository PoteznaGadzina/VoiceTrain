import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import soundfile as sf
from PyQt5.QtWidgets import QApplication
from scipy.signal import butter, lfilter

from app import dsp
from app.dialogs import BrightnessComparisonWidget, DEFAULT_SETTINGS, SettingsDialog
from app.main import VoiceTrainApp


def _synth_vowel(formants, f0=140.0, sr=44100, duration=0.5, amplitude=0.15, tilt_db_per_oct=-6.0):
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n, dtype=np.float64)
    k = 1
    while k * f0 < sr / 2.0 - 100.0:
        gain = 10.0 ** (tilt_db_per_oct * np.log2(k) / 20.0)
        sig += gain * np.sin(2.0 * np.pi * k * f0 * t)
        k += 1
    for freq, bw in formants:
        r = np.exp(-np.pi * bw / sr)
        ang = 2.0 * np.pi * freq / sr
        sig = lfilter([1.0], [1.0, -2.0 * r * np.cos(ang), r * r], sig)
    sig -= np.mean(sig)
    peak = float(np.max(np.abs(sig)))
    return sig * (amplitude / peak) if peak > 0 else sig


def _legacy_unnormalized_centroid(window, sample_rate):
    """Pre-audit centroid behavior for explicit before-and-after comparison."""
    zcr = float(np.mean(np.abs(np.diff(np.signbit(window)))))
    if zcr > 0.15:
        return None
    spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window))))
    freqs = np.fft.rfftfreq(len(window), d=1.0 / sample_rate)
    band = (freqs >= 300.0) & (freqs <= 3500.0)
    band_mag = spectrum[band]
    total_mag = float(np.sum(band_mag))
    return float(np.sum(freqs[band] * band_mag) / total_mag) if total_mag >= 1e-6 else None


class SyntheticBrightnessTests(unittest.TestCase):
    def setUp(self):
        self.sr = 44100
        self.frame_len = 2048
        self.vowel_a = ((730, 80), (1090, 100), (2440, 140), (3400, 200))
        self.vowel_a_bright = ((780, 80), (1320, 100), (2850, 140), (3800, 200))
        self.vowel_i = ((270, 60), (2290, 90), (3010, 140), (3700, 200))
        self.vowel_u = ((300, 65), (870, 90), (2240, 130), (3300, 180))

    def test_energy_distribution_spectral_tilt_and_formant_shifts(self):
        # 1. Low vs high spectral energy distributions
        t = np.arange(self.frame_len, dtype=np.float64) / self.sr
        low_sig = 0.15 * (np.sin(2 * np.pi * 450 * t) + 0.5 * np.sin(2 * np.pi * 650 * t))
        high_sig = 0.15 * (np.sin(2 * np.pi * 2200 * t) + 0.5 * np.sin(2 * np.pi * 3100 * t))
        low_res = dsp.compute_frame_brightness(low_sig, self.sr, pitch_hz=None)
        high_res = dsp.compute_frame_brightness(high_sig, self.sr, pitch_hz=None)
        self.assertTrue(low_res["valid"] and high_res["valid"])
        self.assertLess(low_res["centroid_hz"], 750.0)
        self.assertGreater(high_res["centroid_hz"], 2200.0)
        self.assertGreater(high_res["high_low_ratio_db"], low_res["high_low_ratio_db"])

        # 2. Controlled spectral tilt changes (-12 -> -6 -> -3 dB/oct)
        tilts = (-12.0, -6.0, -3.0)
        centroids = []
        slopes = []
        for tilt in tilts:
            w = _synth_vowel(self.vowel_a, sr=self.sr, tilt_db_per_oct=tilt)[4410:4410 + self.frame_len]
            res = dsp.compute_frame_brightness(w, self.sr, pitch_hz=140.0)
            self.assertTrue(res["valid"])
            centroids.append(res["centroid_hz"])
            slopes.append(res["spectral_slope_db_per_khz"])
        self.assertLess(centroids[0], centroids[1])
        self.assertLess(centroids[1], centroids[2])
        self.assertLess(slopes[0], slopes[1])
        self.assertLess(slopes[1], slopes[2])

        # 3. Controlled formant shift increases centroid
        a_dark = _synth_vowel(self.vowel_a, sr=self.sr)[4410:4410 + self.frame_len]
        a_bright = _synth_vowel(self.vowel_a_bright, sr=self.sr)[4410:4410 + self.frame_len]
        res_dark = dsp.compute_frame_brightness(a_dark, self.sr, pitch_hz=140.0)
        res_bright = dsp.compute_frame_brightness(a_bright, self.sr, pitch_hz=140.0)
        self.assertGreater(res_bright["centroid_hz"], res_dark["centroid_hz"] + 60.0)

    def test_amplitude_sample_rate_and_band_limits(self):
        # Amplitude invariance
        w_quiet = _synth_vowel(self.vowel_a, sr=self.sr, amplitude=0.04)[4410:4410 + self.frame_len]
        w_loud = _synth_vowel(self.vowel_a, sr=self.sr, amplitude=0.60)[4410:4410 + self.frame_len]
        c_quiet = dsp.compute_frame_brightness(w_quiet, self.sr)["centroid_hz"]
        c_loud = dsp.compute_frame_brightness(w_loud, self.sr)["centroid_hz"]
        self.assertLess(abs(c_quiet - c_loud), 0.1)

        # Sample rate consistency (16k, 44.1k, 48k with 46 ms frame)
        sr_centroids = []
        for sr in (16000, 44100, 48000):
            n = int(round(sr * 0.046))
            sig = _synth_vowel(self.vowel_a, sr=sr, duration=0.4)
            w = sig[int(sr * 0.1):int(sr * 0.1) + n]
            res = dsp.compute_frame_brightness(w, sr)
            self.assertTrue(res["valid"])
            sr_centroids.append(res["centroid_hz"])
        self.assertLess(max(sr_centroids) - min(sr_centroids), 30.0)

        # Low sample rate Nyquist clamping
        low_sr = 8000
        sig8k = _synth_vowel(((700, 80), (1100, 100), (2500, 140)), sr=low_sr, duration=0.4)
        res8k = dsp.compute_frame_brightness(sig8k[800:800 + 368], low_sr, fmax_hz=4000.0)
        self.assertTrue(res8k["valid"])
        self.assertLessEqual(res8k["band_hz"][1], low_sr * 0.475)

        # 300-3500 vs 300-4000 Hz upper limit check
        w_ibright = _synth_vowel(((290, 60), (2550, 90), (3350, 140), (3900, 200)), sr=self.sr)[4410:4410 + self.frame_len]
        c3500 = dsp.compute_frame_brightness(w_ibright, self.sr, fmax_hz=3500.0)["centroid_hz"]
        c4000 = dsp.compute_frame_brightness(w_ibright, self.sr, fmax_hz=4000.0)["centroid_hz"]
        self.assertGreater(c4000, c3500)

    def test_f0_variation_and_pitch_comparability(self):
        # Moderate F0 changes with identical spectral envelope stay reasonably close
        c100 = dsp.compute_frame_brightness(
            _synth_vowel(self.vowel_a, f0=100.0, sr=self.sr)[4410:4410 + self.frame_len], self.sr
        )["centroid_hz"]
        c180 = dsp.compute_frame_brightness(
            _synth_vowel(self.vowel_a, f0=180.0, sr=self.sr)[4410:4410 + self.frame_len], self.sr
        )["centroid_hz"]
        self.assertLess(abs(c100 - c180), 40.0)

        # Large pitch shift or crossing 300 Hz boundary flags comparability caution
        comp_ok = dsp.check_pitch_comparability(145.0, 130.0, fmin_hz=300.0)
        self.assertTrue(comp_ok["comparable"])
        comp_missing = dsp.check_pitch_comparability(None, 130.0, fmin_hz=300.0)
        self.assertTrue(comp_missing["comparable"])
        comp_shift = dsp.check_pitch_comparability(320.0, 120.0, fmin_hz=300.0)
        self.assertFalse(comp_shift["comparable"])
        self.assertTrue(comp_shift["crossed_band_edge"])
        self.assertIsNotNone(comp_shift["warning"])

    def test_noise_clipping_silence_and_missing_f0_or_formants(self):
        # Silence & invalid signals never produce extreme values
        for bad in (
            np.zeros(self.frame_len),
            np.full(self.frame_len, 1e-5),
            np.array([np.nan] * self.frame_len),
            np.zeros(32),
        ):
            res = dsp.compute_frame_brightness(bad, self.sr)
            self.assertFalse(res["valid"])
            self.assertIsNone(res["centroid_hz"])

        # Clipping rejected
        clipped = np.clip(
            _synth_vowel(self.vowel_a, sr=self.sr, amplitude=2.0)[4410:4410 + self.frame_len],
            -1.0,
            1.0,
        )
        clip_res = dsp.compute_frame_brightness(clipped, self.sr)
        self.assertTrue(clip_res["clipped"])
        self.assertFalse(clip_res["valid"])
        self.assertIsNone(clip_res["centroid_hz"])

        # Broadband noise degrades quality and pure white noise is rejected in both modes
        rng = np.random.default_rng(12)
        white = 0.1 * rng.normal(size=self.frame_len)
        white_voiced = dsp.compute_frame_brightness(white, self.sr, mode="voiced")
        white_whole = dsp.compute_frame_brightness(white, self.sr, mode="whole_speech")
        self.assertFalse(white_voiced["valid"])
        self.assertFalse(white_whole["valid"])

        clean = _synth_vowel(self.vowel_a, sr=self.sr, amplitude=0.15)[4410:4410 + self.frame_len]
        rms = float(np.sqrt(np.mean(clean ** 2)))
        noise = rng.normal(size=self.frame_len)
        noise /= np.sqrt(np.mean(noise ** 2))
        noisy_20 = clean + noise * rms / 10.0
        noisy_0 = clean + noise * rms
        res_clean = dsp.compute_frame_brightness(clean, self.sr, noise_floor_dbfs=-55.0)
        res_20 = dsp.compute_frame_brightness(noisy_20, self.sr, noise_floor_dbfs=-35.0)
        res_0 = dsp.compute_frame_brightness(noisy_0, self.sr, noise_floor_dbfs=-22.0)
        self.assertTrue(res_clean["valid"] and res_20["valid"])
        self.assertGreater(res_clean["quality"], res_20["quality"])
        self.assertFalse(res_0["valid"])

        # Missing F0 and missing formants do NOT disable absolute brightness
        res_no_f0 = dsp.compute_frame_brightness(clean, self.sr, pitch_hz=None, formant_profile=None)
        self.assertTrue(res_no_f0["valid"])
        self.assertIsNotNone(res_no_f0["centroid_hz"])

    def test_voiced_vs_whole_speech_mode_on_sibilants(self):
        rng = np.random.default_rng(7)
        b, a = butter(4, [2500 / (self.sr / 2), 6500 / (self.sr / 2)], btype="band")
        sib = lfilter(b, a, rng.normal(size=self.frame_len))
        sib *= 0.1 / np.sqrt(np.mean(sib ** 2))

        voiced_res = dsp.compute_frame_brightness(sib, self.sr, mode="voiced")
        whole_res = dsp.compute_frame_brightness(sib, self.sr, mode="whole_speech", speech_active=True)
        self.assertFalse(voiced_res["valid"])
        self.assertIsNone(voiced_res["centroid_hz"])
        self.assertTrue(whole_res["valid"])
        self.assertGreater(whole_res["centroid_hz"], 2500.0)

    def test_before_and_after_held_out_synthetic_signals(self):
        # Held-out 1: DC-offset vowel
        clean = _synth_vowel(self.vowel_a, sr=self.sr)[4410:4410 + self.frame_len]
        dc_biased = clean + 0.25
        # Held-out 2: Clipped vowel
        clipped = np.clip(clean * 15.0, -1.0, 1.0)
        # Held-out 3: Unvoiced fricative /sh/ (bandlimited 2-5 kHz, ZCR can dip near 0.14)
        rng = np.random.default_rng(99)
        b, a = butter(4, [1500 / (self.sr / 2), 4500 / (self.sr / 2)], btype="band")
        fric = lfilter(b, a, rng.normal(size=self.frame_len))
        fric *= 0.1 / np.sqrt(np.mean(fric ** 2))

        old_clip = _legacy_unnormalized_centroid(clipped, self.sr)
        new_clip = dsp.compute_frame_brightness(clipped, self.sr, mode="voiced")
        self.assertIsNotNone(old_clip)  # legacy silently returned a bogus clipped centroid
        self.assertFalse(new_clip["valid"])

        new_dc = dsp.compute_frame_brightness(dc_biased, self.sr, mode="voiced")
        new_clean = dsp.compute_frame_brightness(clean, self.sr, mode="voiced")
        self.assertTrue(new_dc["valid"])
        self.assertLess(abs(new_dc["centroid_hz"] - new_clean["centroid_hz"]), 1.0)

        old_fric = _legacy_unnormalized_centroid(fric, self.sr)
        new_fric_voiced = dsp.compute_frame_brightness(fric, self.sr, mode="voiced")
        new_fric_whole = dsp.compute_frame_brightness(fric, self.sr, mode="whole_speech", speech_active=True)
        self.assertTrue(old_fric is None or old_fric > 2000.0)
        self.assertFalse(new_fric_voiced["valid"])
        self.assertTrue(new_fric_whole["valid"])


class VowelCalibrationAndMatchingTests(unittest.TestCase):
    def test_sustained_vowel_calibration_extracts_stable_middle_and_quality_checks(self):
        sr = 16000
        # Build /a/ with artificial bright onset and dark offset glides around stable middle
        onset = _synth_vowel(((600, 80), (1900, 100), (2800, 140)), sr=sr, duration=0.35)
        middle = _synth_vowel(((730, 80), (1090, 100), (2440, 140)), sr=sr, duration=1.4)
        offset = _synth_vowel(((400, 70), (850, 90), (2100, 130)), sr=sr, duration=0.35)
        vowel_clip = np.concatenate((onset, middle, offset))

        settings = dict(DEFAULT_SETTINGS)
        settings["brightness_max_hz"] = 4000
        baseline = dsp.extract_calibration_brightness_baseline(
            vowel_clip, sr, "vowel_a", settings,
            device_info={"input_device_name": "StudioMic", "input_device_index": 1},
        )
        self.assertTrue(baseline["valid"])
        self.assertIsNotNone(baseline["brightness_voiced_median_hz"])
        self.assertIsNotNone(baseline["brightness_voiced_mean_hz"])
        self.assertIsNotNone(baseline["brightness_voiced_mad_hz"])
        self.assertIsNotNone(baseline["brightness_whole_speech_median_hz"])
        self.assertGreater(baseline["valid_frame_percentage"], 70.0)
        self.assertEqual(baseline["device_metadata"]["input_device_name"], "StudioMic")
        self.assertEqual(baseline["processing_config"]["methodology_version"], dsp.BRIGHTNESS_METHODOLOGY_VERSION)
        self.assertIsNotNone(baseline["stable_region_s"])
        self.assertGreater(baseline["stable_region_s"][0], 0.35)

        # Pure middle reference centroid should closely match extracted stable-middle median
        mid_ref = dsp.compute_frame_brightness(middle[1600:1600 + 736], sr, fmax_hz=4000.0)["centroid_hz"]
        self.assertLess(abs(baseline["brightness_voiced_median_hz"] - mid_ref), 35.0)

        # Clipped calibration triggers retry warning
        clipped_clip = np.clip(middle * 20.0, -1.0, 1.0)
        clip_base = dsp.extract_calibration_brightness_baseline(clipped_clip, sr, "vowel_a", settings)
        self.assertEqual(clip_base["quality_status"], "retry_recommended")
        self.assertTrue(any("clipping" in w.lower() for w in clip_base["warnings"]))

        # Silence triggers invalid / too few voiced frames
        silent_base = dsp.extract_calibration_brightness_baseline(np.zeros(sr), sr, "vowel_a", settings)
        self.assertFalse(silent_base["valid"])

    def test_vowel_aware_reference_matching_never_cross_compares_unrelated_vowels(self):
        baselines = {
            "vowel_a": {
                "f1": 730.0, "f2": 1090.0, "centroid": 950.0,
                "brightness_voiced_median_hz": 950.0,
                "brightness_whole_speech_median_hz": 980.0,
                "device_metadata": {"input_device_name": "MicA"},
                "processing_config": dsp.brightness_processing_config(44100, 300.0, 4000.0),
            },
            "vowel_i": {
                "f1": 270.0, "f2": 2290.0, "centroid": 1250.0,
                "brightness_voiced_median_hz": 1250.0,
                "brightness_whole_speech_median_hz": 1310.0,
            },
            "vowel_u": {
                "f1": 300.0, "f2": 870.0, "centroid": 620.0,
                "brightness_voiced_median_hz": 620.0,
            },
            "speaking": {
                "centroid": 1050.0,
                "brightness_voiced_median_hz": 1050.0,
                "brightness_whole_speech_median_hz": 1400.0,
            },
        }

        # Auto mode matches exact calibrated vowel
        m_a = dsp.resolve_brightness_reference("Ref: Auto (Vowel-Aware)", baselines, 730.0, 1090.0)
        m_i = dsp.resolve_brightness_reference("Ref: Auto (Vowel-Aware)", baselines, 270.0, 2290.0)
        m_u = dsp.resolve_brightness_reference("Ref: Auto (Vowel-Aware)", baselines, 300.0, 870.0)
        self.assertEqual(m_a["tag"], "/a/")
        self.assertEqual(m_a["reference_hz"], 950.0)
        self.assertEqual(m_i["tag"], "/i/")
        self.assertEqual(m_u["tag"], "/u/")

        # Intermediate vowel in Auto mode smoothly blends calibrated vowel references;
        # uncertain/missing formants fall back to speaking when enabled (or return None if disabled).
        blended = dsp.resolve_brightness_reference("Ref: Auto (Vowel-Aware)", baselines, 520.0, 1650.0)
        self.assertEqual(blended["status"], "blended")
        self.assertIsNotNone(blended["reference_hz"])
        self.assertGreater(blended["reference_hz"], 620.0)
        self.assertLess(blended["reference_hz"], 1250.0)

        fb = dsp.resolve_brightness_reference("Ref: Auto (Vowel-Aware)", baselines, np.nan, np.nan, formant_valid=False)
        self.assertEqual(fb["status"], "speaking_fallback")
        self.assertEqual(fb["reference_hz"], 1050.0)

        strict_unknown = dsp.resolve_brightness_reference(
            "Ref: Auto (Vowel-Aware)", baselines, 520.0, 1650.0,
            blend_vowels=False, fallback_to_speaking=False,
        )
        self.assertIsNone(strict_unknown["reference_hz"])
        self.assertEqual(strict_unknown["status"], "unknown_vowel")

        # Speaking mode stays strictly on speaking reference
        spk = dsp.resolve_brightness_reference("Ref: Speaking", baselines, 730.0, 1090.0, analysis_mode="voiced")
        spk_whole = dsp.resolve_brightness_reference("Ref: Speaking", baselines, 730.0, 1090.0, analysis_mode="whole_speech")
        self.assertEqual(spk["tag"], "spk")
        self.assertEqual(spk["reference_hz"], 1050.0)
        self.assertEqual(spk_whole["reference_hz"], 1400.0)

        # Missing whole_speech baseline for /u/ is NOT substituted with voiced baseline
        u_whole = dsp.resolve_brightness_reference("Ref: /u/ (oo)", baselines, analysis_mode="whole_speech")
        self.assertIsNone(u_whole["reference_hz"])

        # Exact relative formula: 100 * (current / ref - 1)
        rel = dsp.compute_relative_brightness(1140.0, 950.0)
        self.assertAlmostEqual(rel["relative_pct"], 20.0, places=6)
        self.assertAlmostEqual(rel["delta_hz"], 190.0, places=6)

        # Compatibility check detects mic, sample rate, and band mismatch
        compat = dsp.check_baseline_compatibility(
            baselines,
            current_device_name="MicB",
            current_sample_rate=48000,
            current_config={"fmin_hz": 300.0, "fmax_hz": 3500.0, "methodology_version": dsp.BRIGHTNESS_METHODOLOGY_VERSION},
        )
        self.assertFalse(compat["compatible"])
        self.assertGreaterEqual(len(compat["warnings"]), 3)


class AppBrightnessIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_analyze_clip_and_trends_and_settings_and_comparison_widget(self):
        with tempfile.TemporaryDirectory() as folder:
            rec_dir = Path(folder) / "recordings"
            rec_dir.mkdir()
            settings = dict(DEFAULT_SETTINGS)
            settings["brightness_max_hz"] = 4000
            settings["brightness_mode"] = "voiced"
            baselines = {
                "vowel_a": {
                    "f1": 730.0, "f2": 1090.0, "pitch": 140.0, "centroid": 900.0,
                    "brightness_voiced_median_hz": 900.0,
                    "brightness_whole_speech_median_hz": 920.0,
                },
                "speaking": {
                    "pitch": 140.0, "centroid": 950.0,
                    "brightness_voiced_median_hz": 950.0,
                    "brightness_whole_speech_median_hz": 1200.0,
                },
            }

            sr = 16000
            vowel_sig = _synth_vowel(((730, 80), (1090, 100), (2440, 140)), sr=sr, duration=0.6)
            pcm = np.clip(vowel_sig * 32767.0, -32768, 32767).astype(np.int16)

            fake_app = SimpleNamespace(
                sample_rate=sr,
                settings=settings,
                baselines=baselines,
                _count_pitch_contours=lambda semitones: VoiceTrainApp._count_pitch_contours(None, semitones),
                _resolve_baseline=lambda f1=np.nan, f2=np.nan, force_auto=False, baselines=None: (
                    dsp.resolve_brightness_reference(
                        "Ref: Auto (Vowel-Aware)", baselines or {}, f1, f2,
                        formant_valid=bool(np.isfinite(f1) and np.isfinite(f2)),
                        analysis_mode="voiced",
                    ).get("entry"),
                    dsp.resolve_brightness_reference(
                        "Ref: Auto (Vowel-Aware)", baselines or {}, f1, f2,
                        formant_valid=bool(np.isfinite(f1) and np.isfinite(f2)),
                        analysis_mode="voiced",
                    ).get("tag"),
                ),
                _processing_signature=VoiceTrainApp._processing_signature,
            )
            stats = VoiceTrainApp._analyze_clip(fake_app, pcm, sample_rate=sr, settings=settings, baselines=baselines)

            self.assertIn("brightness_voiced_median_hz", stats)
            self.assertIn("brightness_whole_speech_median_hz", stats)
            self.assertIn("brightness_methodology", stats)
            self.assertEqual(stats["brightness_methodology"]["version"], dsp.BRIGHTNESS_METHODOLOGY_VERSION)
            # Strict JSON check (no NaN)
            encoded = json.dumps(stats, allow_nan=False)
            self.assertIn("brightness_voiced_hz", encoded)

            # Save two takes and verify BrightnessComparisonWidget persistence & inspection
            wav_a = rec_dir / "rec_20261201_120000_000.wav"
            wav_b = rec_dir / "rec_20261201_120005_000.wav"
            sf.write(wav_a, pcm, sr, subtype="PCM_16")
            sf.write(wav_b, pcm, sr, subtype="PCM_16")
            (rec_dir / "rec_20261201_120000_000.json").write_text(json.dumps(stats), encoding="utf-8")
            stats_b = dict(stats)
            stats_b["brightness_voiced_median_hz"] = float(stats["brightness_voiced_median_hz"]) + 150.0
            (rec_dir / "rec_20261201_120005_000.json").write_text(json.dumps(stats_b), encoding="utf-8")

            comp = BrightnessComparisonWidget(
                recordings_dir=str(rec_dir),
                get_settings=lambda: settings,
                get_baselines=lambda: baselines,
                analyze_clip_fn=lambda s, sample_rate, settings, baselines: stats,
            )
            try:
                idx_a = comp.take_a_combo.findData(str(wav_a))
                idx_b = comp.take_b_combo.findData(str(wav_b))
                comp.take_a_combo.setCurrentIndex(idx_a)
                comp.take_b_combo.setCurrentIndex(idx_b)
                comp.perception_combo.setCurrentText("B sounds brighter")
                comp.notes_edit.setText("Clear /a/ brightness shift")
                comp._save_and_inspect()
                saved = comp.load_comparisons()
                self.assertEqual(len(saved), 1)
                self.assertEqual(saved[0]["judgment"], "B sounds brighter")
                self.assertIn("Matches perception", saved[0]["agreement"])
                self.assertIn("Voiced Brightness (Hz):", comp.acoustic_output.toPlainText())
            finally:
                comp.close()

        # SettingsDialog round-trip for new brightness controls
        s_init = dict(DEFAULT_SETTINGS)
        s_init["brightness_mode"] = "whole_speech"
        s_init["brightness_max_hz"] = 3500
        s_init["brightness_smoothing"] = 4
        s_init["show_brightness_graph"] = False
        s_init["show_brightness_diagnostics"] = True
        dlg = SettingsDialog(s_init)
        try:
            out = dlg.get_settings()
            self.assertEqual(out["brightness_mode"], "whole_speech")
            self.assertEqual(out["brightness_max_hz"], 3500)
            self.assertEqual(out["brightness_smoothing"], 4)
            self.assertFalse(out["show_brightness_graph"])
            self.assertTrue(out["show_brightness_diagnostics"])
            dlg._restore_defaults()
            restored = dlg.get_settings()
            self.assertEqual(restored["brightness_mode"], "voiced")
            self.assertEqual(restored["brightness_max_hz"], 4000)
            self.assertEqual(restored["brightness_smoothing"], DEFAULT_SETTINGS["brightness_smoothing"])
            self.assertEqual(DEFAULT_SETTINGS["pitch_max"], 450)
            self.assertEqual(DEFAULT_SETTINGS["brightness_smoothing"], 7)
            self.assertTrue(restored["show_brightness_graph"])
            self.assertFalse(restored["show_brightness_diagnostics"])
        finally:
            dlg.close()

    def test_trends_filtering_excludes_incompatible_methodology_and_band(self):
        fake = SimpleNamespace(settings=dict(DEFAULT_SETTINGS))
        compatible = {
            "brightness_methodology": {
                "version": dsp.BRIGHTNESS_METHODOLOGY_VERSION,
                "fmin_hz": 300.0,
                "fmax_hz": 4000.0,
            }
        }
        wrong_band = {
            "brightness_methodology": {
                "version": dsp.BRIGHTNESS_METHODOLOGY_VERSION,
                "fmin_hz": 300.0,
                "fmax_hz": 3500.0,
            }
        }
        legacy = {"avg_res_pct": 5.0}
        self.assertTrue(VoiceTrainApp._is_clip_compatible_for_trends(fake, compatible, strict=True))
        self.assertFalse(VoiceTrainApp._is_clip_compatible_for_trends(fake, wrong_band, strict=True))
        self.assertFalse(VoiceTrainApp._is_clip_compatible_for_trends(fake, legacy, strict=True))
        self.assertTrue(VoiceTrainApp._is_clip_compatible_for_trends(fake, legacy, strict=False))


if __name__ == "__main__":
    unittest.main()
