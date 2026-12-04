import unittest

import numpy as np
from scipy.signal import butter, lfilter

from app.dsp import (
    BRIGHTNESS_MODE_VOICED,
    BRIGHTNESS_MODE_WHOLE_SPEECH,
    HAS_PARSELMOUTH,
    IncrementalSpectrogramBuffer,
    LivePitchTracker,
    ResonanceSmoother,
    analyze_live_frame,
    build_frame_measurements,
    check_vowel_nucleus,
    classify_vowel,
    compute_breathiness_metrics,
    compute_corrected_h1_h2,
    compute_delta_f,
    compute_frame_brightness,
    compute_live_formant_profile,
    compute_resonance_shift_pct,
    entry_delta_f,
    extract_live_praat_features,
    filter_pitch_outliers,
    formant_reliability,
    pitch_reliability,
    recommended_formant_ceiling,
    resolve_brightness_reference,
    resolve_resonance_reference,
    resonance_consistency,
    resonance_drift,
    rolling_brightness_stats,
    trimmed_brightness_smooth,
    validate_vowel_triangle,
)


class VoiceMetricTests(unittest.TestCase):
    def setUp(self):
        self.sample_rate = 44100
        self.time = np.arange(4096) / self.sample_rate

    def test_hnr_decreases_with_added_noise_and_level_is_dbfs(self):
        tone = 0.2 * np.sin(2 * np.pi * 140 * self.time)
        noisy = tone + 0.05 * np.random.default_rng(42).normal(size=len(tone))

        tone_hnr, tone_level = compute_breathiness_metrics(
            tone, 140, self.sample_rate
        )
        noisy_hnr, _ = compute_breathiness_metrics(noisy, 140, self.sample_rate)

        self.assertGreater(tone_hnr, noisy_hnr)
        self.assertAlmostEqual(
            tone_level, 20 * np.log10(np.sqrt(np.mean(tone**2))), places=8
        )

    def test_corrected_h1_h2_requires_valid_formants_and_second_harmonic(self):
        profile = (500.0, 60.0, 1500.0, 90.0, 2500.0, 140.0)
        voiced = sum(
            (0.2 / harmonic) * np.sin(2 * np.pi * 140 * harmonic * self.time)
            for harmonic in range(1, 15)
        )
        corrected = compute_corrected_h1_h2(
            voiced, 140, self.sample_rate, profile
        )
        self.assertIsNotNone(corrected)
        self.assertTrue(np.isfinite(corrected))

        tone = 0.2 * np.sin(2 * np.pi * 140 * self.time)
        self.assertIsNone(
            compute_corrected_h1_h2(tone, 140, self.sample_rate, profile)
        )
        incomplete_profile = (500.0, 60.0, np.nan, 90.0, 2500.0, 140.0)
        self.assertIsNone(
            compute_corrected_h1_h2(
                voiced, 140, self.sample_rate, incomplete_profile
            )
        )

    def test_reliability_rejects_implausible_and_quiet_measurements(self):
        good_score, _ = pitch_reliability(140, periodicity=0.9, rms_dbfs=-20)
        bad_score, reasons = pitch_reliability(140, periodicity=0.1, rms_dbfs=-50)
        self.assertGreater(good_score, bad_score)
        self.assertTrue(reasons)
        no_evidence, _ = pitch_reliability(140)
        outside_range, _ = pitch_reliability(
            140, periodicity=0.9, pitch_range=(150, 300)
        )
        self.assertEqual(no_evidence, 0.0)
        self.assertEqual(outside_range, 0.0)

        profile = (500.0, 60.0, 1500.0, 80.0, 2500.0, 100.0)
        good, _ = formant_reliability(profile, periodicity=0.9, rms_dbfs=-20)
        bad, reasons = formant_reliability(profile, periodicity=0.1, rms_dbfs=-50)
        self.assertGreater(good, bad)
        self.assertTrue(reasons)

    def test_vowel_consistency_drift_and_frame_export(self):
        baselines = {
            "vowel_a": {"f1": 700, "f2": 1200},
            "vowel_i": {"f1": 300, "f2": 2200},
            "vowel_u": {"f1": 350, "f2": 800},
        }
        self.assertEqual(classify_vowel(700, 1200, baselines), "/a/")
        consistency = resonance_consistency([5, 6, 7, 8], 5, 8, 2)
        self.assertEqual(consistency["valid_frame_count"], 4)
        self.assertAlmostEqual(consistency["target_percentage"], 100.0)

        drift = resonance_drift([5, 6, 8], [0.0, 1.0, 2.0])
        self.assertEqual(drift["within_phrase_drift"], 3.0)
        frames = build_frame_measurements(
            [0.0, 0.02],
            f0=[140, 142],
            hnr_db=[12, np.nan],
            vowel=["/a/", None],
        )
        self.assertIsNone(frames[1]["hnr_db"])
        self.assertEqual(frames[0]["vowel"], "/a/")

    def test_pitch_outlier_and_octave_jump_suppression(self):
        tracker = LivePitchTracker(
            median_window=3,
            max_jump_semitones=10.5,
            min_voicing_confidence=0.35,
            min_cpp_db=0.40,
        )
        steady = [118.0, 121.0, 120.0, 123.0]
        outputs = [
            tracker.update(p, voicing_confidence=0.85, cpp_db=1.2)
            for p in steady
        ]
        self.assertTrue(all(v is not None for v in outputs))
        self.assertLess(abs(outputs[-1] - 120.5), 2.5)

        # Single-frame C5/G5 octave glitches (520 Hz and 760 Hz) are rejected
        self.assertIsNone(tracker.update(520.0, voicing_confidence=0.90, cpp_db=1.1))
        after_spike = tracker.update(122.0, voicing_confidence=0.85, cpp_db=1.2)
        self.assertIsNotNone(after_spike)
        self.assertLess(abs(after_spike - 122.0), 3.0)

        self.assertIsNone(tracker.update(760.0, voicing_confidence=0.90, cpp_db=1.1))
        # Low voicing confidence or low CPP frames are rejected
        self.assertIsNone(tracker.update(124.0, voicing_confidence=0.20, cpp_db=1.2))
        self.assertIsNone(tracker.update(124.0, voicing_confidence=0.85, cpp_db=0.2))

        # Sustained 2-frame shift to a higher register is accepted on confirmation
        self.assertIsNone(tracker.update(240.0, voicing_confidence=0.85, cpp_db=1.2))
        confirmed = tracker.update(242.0, voicing_confidence=0.85, cpp_db=1.2)
        self.assertIsNotNone(confirmed)
        self.assertGreater(confirmed, 235.0)

        # Offline contour filter suppresses isolated 500-780 Hz dots in 110-130 Hz speech
        raw_contour = [115.0, 118.0, 680.0, 121.0, 124.0, 540.0, 122.0, np.nan, 126.0, 128.0, 740.0]
        filtered = filter_pitch_outliers(raw_contour)
        self.assertTrue(np.isnan(filtered[2]))
        self.assertTrue(np.isnan(filtered[5]))
        self.assertTrue(np.isnan(filtered[7]))
        self.assertTrue(np.isnan(filtered[10]))
        finite = filtered[np.isfinite(filtered)]
        self.assertTrue(np.all((finite >= 110.0) & (finite <= 135.0)))

    def test_sibilant_and_high_frequency_noise_rejection_for_brightness(self):
        sr = self.sample_rate
        n = 2048
        t = np.arange(n, dtype=np.float64) / sr
        rng = np.random.default_rng(17)

        # Clean voiced vowel /a/ should pass in voiced mode
        sig = sum((1.0 / (h ** 1.4)) * np.sin(2.0 * np.pi * 120.0 * h * t) for h in range(1, 20))
        for freq, bw in ((720.0, 80.0), (1150.0, 100.0), (2500.0, 140.0)):
            r = np.exp(-np.pi * bw / sr)
            ang = 2.0 * np.pi * freq / sr
            sig = lfilter([1.0], [1.0, -2.0 * r * np.cos(ang), r ** 2], sig)
        sig *= 0.15 / float(np.max(np.abs(sig)))
        vowel_res = compute_frame_brightness(sig, sr, mode=BRIGHTNESS_MODE_VOICED)
        self.assertTrue(vowel_res["valid"])

        # Voiced sibilants (/z/, /ż/) with 120 Hz periodicity + >3.5 kHz frication are rejected
        voice_bar = 0.10 * (
            np.sin(2.0 * np.pi * 120.0 * t)
            + 0.4 * np.sin(2.0 * np.pi * 240.0 * t)
            + 0.15 * np.sin(2.0 * np.pi * 360.0 * t)
        )
        b_s, a_s = butter(4, [3800.0 / (sr / 2.0), 7500.0 / (sr / 2.0)], btype="band")
        fric_z = lfilter(b_s, a_s, rng.normal(size=n))
        fric_z *= 0.08 / float(np.sqrt(np.mean(fric_z ** 2)))
        voiced_z_res = compute_frame_brightness(
            voice_bar + fric_z, sr, pitch_hz=120.0, voiced=True, mode=BRIGHTNESS_MODE_VOICED
        )
        self.assertFalse(voiced_z_res["valid"])
        self.assertIsNone(voiced_z_res["centroid_hz"])

        # Unvoiced sibilant /s/ is rejected in voiced mode, accepted in whole_speech mode
        unvoiced_s_res = compute_frame_brightness(fric_z, sr, mode=BRIGHTNESS_MODE_VOICED)
        self.assertFalse(unvoiced_s_res["valid"])
        whole_s_res = compute_frame_brightness(
            fric_z, sr, speech_active=True, mode=BRIGHTNESS_MODE_WHOLE_SPEECH
        )
        self.assertTrue(whole_s_res["valid"])

        # Trimmed smoother rejects single-frame +35% outlier and bridges brief 1-frame gaps
        self.assertAlmostEqual(
            trimmed_brightness_smooth([1.0, -2.0, 0.5, 38.0, 2.0, -1.0, 0.0]),
            0.5,
            places=6,
        )
        rolled = rolling_brightness_stats([0.0, 1.0, -1.0, 35.0, np.nan, 0.5, -0.5, 1.0], window_size=7)
        self.assertTrue(np.isnan(rolled[4]))
        self.assertLess(abs(rolled[-1]), 3.0)

    def test_blended_vowel_matching_pitch_ceiling_and_collapsed_triangle(self):
        # Pitch-aware formant ceiling selection
        self.assertEqual(recommended_formant_ceiling(120.0), 5000.0)
        self.assertEqual(recommended_formant_ceiling(210.0), 5500.0)
        self.assertEqual(recommended_formant_ceiling(None, default_ceiling=5300.0), 5300.0)

        baselines = {
            "vowel_a": {"f1": 720.0, "f2": 1180.0, "centroid": 950.0, "brightness_voiced_median_hz": 950.0},
            "vowel_i": {"f1": 280.0, "f2": 2250.0, "centroid": 1350.0, "brightness_voiced_median_hz": 1350.0},
            "vowel_u": {"f1": 330.0, "f2": 850.0, "centroid": 650.0, "brightness_voiced_median_hz": 650.0},
            "speaking": {"centroid": 1000.0, "brightness_voiced_median_hz": 1000.0},
        }
        # Exact vertex returns exact baseline centroid
        exact_a = resolve_brightness_reference(
            "Ref: Auto (Vowel-Aware)", baselines, f1_hz=720.0, f2_hz=1180.0
        )
        self.assertAlmostEqual(exact_a["reference_hz"], 950.0, places=3)
        self.assertEqual(exact_a["tag"], "/a/")

        # Mid-space vowel smoothly blends calibrated baselines without hard switching
        mid = resolve_brightness_reference(
            "Ref: Auto (Vowel-Aware)", baselines, f1_hz=500.0, f2_hz=1700.0
        )
        self.assertEqual(mid["status"], "blended")
        self.assertGreater(mid["reference_hz"], 650.0)
        self.assertLess(mid["reference_hz"], 1350.0)
        self.assertAlmostEqual(sum(mid["weights"].values()), 1.0, places=6)

        # Uncertain / missing formants fall back cleanly to Speaking
        fallback = resolve_brightness_reference(
            "Ref: Auto (Vowel-Aware)", baselines, f1_hz=np.nan, f2_hz=np.nan, formant_valid=False
        )
        self.assertEqual(fallback["status"], "speaking_fallback")
        self.assertEqual(fallback["tag"], "spk (fallback)")
        self.assertAlmostEqual(fallback["reference_hz"], 1000.0, places=3)

        # Collapsed triangle detection: /a/ mis-tracked at F1=460 Hz near /u/
        collapsed = validate_vowel_triangle({
            "vowel_a": {"f1": 460.0, "f2": 920.0},
            "vowel_i": {"f1": 285.0, "f2": 2250.0},
            "vowel_u": {"f1": 390.0, "f2": 860.0},
        })
        self.assertFalse(collapsed["valid"])
        self.assertTrue(collapsed["collapsed"])
        self.assertTrue(collapsed["a_f1_too_low"])
        self.assertTrue(collapsed["au_too_close"])
        self.assertTrue(collapsed["warnings"])

        # Well-separated triangle passes validation
        good_tri = validate_vowel_triangle(baselines)
        self.assertTrue(good_tri["valid"])
        self.assertFalse(good_tri["collapsed"])
        self.assertEqual(good_tri["warnings"], [])

    def test_delta_f_calculation_and_invalid_formant_rejection(self):
        # Exact formula: (0.5 * f1 + 1.5 * f2 + 2.5 * f3) / 8.75
        expected = (0.5 * 500.0 + 1.5 * 1500.0 + 2.5 * 2500.0) / 8.75
        self.assertAlmostEqual(compute_delta_f(500.0, 1500.0, 2500.0), expected, places=6)

        # Out-of-range formants rejected
        self.assertIsNone(compute_delta_f(120.0, 1500.0, 2500.0))  # F1 < 150
        self.assertIsNone(compute_delta_f(1200.0, 1500.0, 2500.0))  # F1 > 1150
        self.assertIsNone(compute_delta_f(400.0, 520.0, 2500.0))  # F2 < 550
        self.assertIsNone(compute_delta_f(400.0, 3250.0, 3600.0))  # F2 > 3200
        self.assertIsNone(compute_delta_f(400.0, 1200.0, 1550.0))  # F3 < 1600
        self.assertIsNone(compute_delta_f(400.0, 1200.0, 4100.0))  # F3 > 4000
        self.assertIsNone(compute_delta_f(500.0, np.nan, 2500.0))

        # Inverted or too-narrow formant spacing rejected
        self.assertIsNone(compute_delta_f(800.0, 750.0, 2500.0))  # f2 <= f1
        self.assertIsNone(compute_delta_f(500.0, 620.0, 2500.0))  # f2 - f1 < 150
        self.assertIsNone(compute_delta_f(500.0, 1800.0, 1700.0))  # f3 <= f2
        self.assertIsNone(compute_delta_f(500.0, 1800.0, 2000.0))  # f3 - f2 < 250

        # Backward-compatible entry_delta_f
        self.assertAlmostEqual(entry_delta_f({"delta_f": 1020.5}), 1020.5, places=6)
        self.assertAlmostEqual(
            entry_delta_f({"f1": 500.0, "f2": 1500.0, "f3": 2500.0}), expected, places=6
        )
        self.assertIsNone(entry_delta_f({"centroid": 1100.0}))

    def test_vowel_aware_delta_f_scale_invariance_and_15_pct_brightening(self):
        vowels = {
            "vowel_a": (720.0, 1180.0, 2500.0),
            "vowel_i": (280.0, 2250.0, 3000.0),
            "vowel_u": (330.0, 850.0, 2250.0),
        }
        baselines = {}
        for key, (f1, f2, f3) in vowels.items():
            baselines[key] = {
                "f1": f1,
                "f2": f2,
                "f3": f3,
                "delta_f": compute_delta_f(f1, f2, f3),
            }
        baselines["speaking"] = {"delta_f": 1050.0}

        # Baseline speech across /a/, /i/, /u/ stays centered at 0%
        for key, (f1, f2, f3) in vowels.items():
            live_df = compute_delta_f(f1, f2, f3)
            resolved = resolve_resonance_reference(
                "Ref: Auto (Vowel-Aware)", baselines, f1_hz=f1, f2_hz=f2, f3_hz=f3
            )
            shift = compute_resonance_shift_pct(live_df, resolved["reference_hz"])
            self.assertAlmostEqual(shift, 0.0, places=3)

        # Uniform 1.15x upward formant scaling preserves f2/f1 & f3/f1 ratios -> +15.0% shift!
        for key, (f1, f2, f3) in vowels.items():
            s_f1, s_f2, s_f3 = f1 * 1.15, f2 * 1.15, f3 * 1.15
            live_df = compute_delta_f(s_f1, s_f2, s_f3)
            resolved = resolve_resonance_reference(
                "Ref: Auto (Vowel-Aware)", baselines, f1_hz=s_f1, f2_hz=s_f2, f3_hz=s_f3
            )
            shift = compute_resonance_shift_pct(live_df, resolved["reference_hz"])
            self.assertAlmostEqual(shift, 15.0, places=3)

        # Missing formants fall back cleanly to speaking delta_f
        fb = resolve_resonance_reference(
            "Ref: Auto (Vowel-Aware)", baselines, f1_hz=np.nan, f2_hz=np.nan, formant_valid=False
        )
        self.assertEqual(fb["status"], "speaking_fallback")
        self.assertAlmostEqual(fb["reference_hz"], 1050.0, places=3)

    def test_i_u_calibration_checks_vowel_nucleus_gating_and_smoother(self):
        # /i/ mis-tracked as "eh" (F1 > 480 or F2 < 1800)
        bad_i = validate_vowel_triangle({
            "vowel_a": {"f1": 720.0, "f2": 1180.0},
            "vowel_i": {"f1": 530.0, "f2": 1620.0},
            "vowel_u": {"f1": 330.0, "f2": 850.0},
        })
        self.assertFalse(bad_i["valid"])
        self.assertTrue(bad_i["i_invalid"])
        self.assertFalse(bad_i["u_invalid"])

        # /u/ mis-tracked too open/front (F1 > 520 or F2 > 1400)
        bad_u = validate_vowel_triangle({
            "vowel_a": {"f1": 720.0, "f2": 1180.0},
            "vowel_i": {"f1": 290.0, "f2": 2250.0},
            "vowel_u": {"f1": 350.0, "f2": 1520.0},
        })
        self.assertFalse(bad_u["valid"])
        self.assertTrue(bad_u["u_invalid"])
        self.assertFalse(bad_u["i_invalid"])

        # Vowel-nucleus gating
        ok, reason = check_vowel_nucleus(
            voiced=True, zcr=0.04, sibilant_ratio=0.05, hnr_db=14.0, cpp_db=0.9,
            delta_f_hz=1000.0, prev_delta_f_hz=980.0,
        )
        self.assertTrue(ok)
        self.assertIsNone(reason)

        self.assertFalse(check_vowel_nucleus(voiced=False)[0])
        self.assertFalse(check_vowel_nucleus(voiced=True, zcr=0.16)[0])
        self.assertFalse(check_vowel_nucleus(voiced=True, zcr=0.04, sibilant_ratio=0.45)[0])
        self.assertFalse(check_vowel_nucleus(voiced=True, zcr=0.04, hnr_db=4.0)[0])
        self.assertFalse(check_vowel_nucleus(voiced=True, zcr=0.04, cpp_db=0.2)[0])
        self.assertFalse(
            check_vowel_nucleus(voiced=True, delta_f_hz=1350.0, prev_delta_f_hz=1000.0)[0]
        )

        # ResonanceSmoother: median+EMA, >25% spike guard, consonant hold, & >0.4s silence reset
        smoother = ResonanceSmoother(median_window=5, ema_alpha=0.30, max_jump_pct=25.0, hold_max_ticks=4)
        for _ in range(3):
            hz, pct = smoother.push_valid(1000.0, 0.0, delta_f_hz=1000.0)
        self.assertAlmostEqual(hz, 1000.0, places=3)
        self.assertAlmostEqual(pct, 0.0, places=3)
        self.assertTrue(smoother.is_delta_f_spike(1350.0))

        # Holds smoothed value across brief consonants/pauses (ticks 1..4)
        for _ in range(4):
            held = smoother.on_non_vowel(is_silence=True)
            self.assertTrue(held["held"])
            self.assertTrue(held["active"])
            self.assertAlmostEqual(held["pct"], 0.0, places=3)

        # Deactivates and resets after > 4 ticks (~0.4s+) of silence
        ended = smoother.on_non_vowel(is_silence=True)
        self.assertFalse(ended["held"])
        self.assertFalse(ended["active"])
        self.assertIsNone(ended["pct"])

    def test_incremental_spectrogram_ring_buffer_continuity_and_zero_growth(self):
        sr = 44100
        rng = np.random.default_rng(123)
        t = np.arange(sr * 2, dtype=np.float64) / sr
        audio = (0.25 * np.sin(2.0 * np.pi * 220.0 * t) + 0.05 * rng.normal(size=t.size)).astype(
            np.float32
        )

        ref_buf = IncrementalSpectrogramBuffer(
            sample_rate=sr, display_seconds=3.0, n_fft=2048, hop_length=512, max_freq=4000.0
        )
        ref_cols = ref_buf.append_audio(audio)
        self.assertGreater(ref_cols, 100)
        self.assertEqual(ref_buf.buffer.dtype, np.float32)

        stream_buf = IncrementalSpectrogramBuffer(
            sample_rate=sr, display_seconds=3.0, n_fft=2048, hop_length=512, max_freq=4000.0
        )
        initial_ptr = stream_buf.buffer.ctypes.data
        initial_shape = stream_buf.buffer.shape

        chunk_sizes = (512, 1024, 1537, 2048, 777)
        pos = 0
        idx = 0
        total_cols = 0
        while pos < audio.size:
            sz = chunk_sizes[idx % len(chunk_sizes)]
            total_cols += stream_buf.append_audio(audio[pos : pos + sz])
            pos += sz
            idx += 1
            self.assertEqual(stream_buf.buffer.shape, initial_shape)
            self.assertEqual(stream_buf.buffer.ctypes.data, initial_ptr)

        self.assertEqual(total_cols, ref_cols)
        np.testing.assert_allclose(stream_buf.buffer, ref_buf.buffer, rtol=1e-5, atol=1e-4)

        # Verify zero memory reallocation across 100 consecutive chunks
        chunk = audio[:1024]
        for _ in range(100):
            stream_buf.append_audio(chunk)
        self.assertEqual(stream_buf.buffer.ctypes.data, initial_ptr)
        self.assertEqual(stream_buf.buffer.shape, initial_shape)

    def test_single_sound_praat_extraction_and_live_gating(self):
        sr = 44100
        n = 4096
        src = np.zeros(n, dtype=np.float64)
        src[:: round(sr / 130.0)] = 1.0
        sig = src
        for freq, bw in ((520.0, 70.0), (1500.0, 100.0), (2500.0, 140.0)):
            r = np.exp(-np.pi * bw / sr)
            ang = 2.0 * np.pi * freq / sr
            sig = lfilter([1.0], [1.0, -2.0 * r * np.cos(ang), r ** 2], sig)
        clean = (sig * (0.18 / float(np.max(np.abs(sig))))).astype(np.float32)
        noisy = (clean + 0.04 * np.random.default_rng(7).normal(size=n)).astype(np.float32)

        if HAS_PARSELMOUTH:
            from unittest.mock import patch
            from app import dsp as dsp_mod

            orig_sound = dsp_mod.parselmouth.Sound
            sound_calls = []

            def _counting_sound(*args, **kwargs):
                sound_calls.append(1)
                return orig_sound(*args, **kwargs)

            with patch.object(dsp_mod.parselmouth, "Sound", side_effect=_counting_sound):
                res = extract_live_praat_features(
                    clean, sr, pitch_min=65.0, pitch_max=450.0, formant_ceiling=5500.0
                )
            self.assertEqual(len(sound_calls), 1)
            expected_prof = compute_live_formant_profile(
                clean,
                sr,
                5500.0,
                periodicity=res["periodicity"],
                rms_dbfs=res["loudness_dbfs"],
            )
            np.testing.assert_allclose(res["formant_profile"], expected_prof, equal_nan=True)

            noisy_res = extract_live_praat_features(
                noisy, sr, pitch_min=65.0, pitch_max=450.0, formant_ceiling=5500.0
            )
            self.assertIsNotNone(res["hnr_db"])
            self.assertIsNotNone(noisy_res["hnr_db"])
            self.assertGreater(res["hnr_db"], noisy_res["hnr_db"])

        cfg = {
            "sample_rate": sr,
            "analysis_frame_ms": 46,
            "pitch_min": 65.0,
            "pitch_max": 450.0,
            "noise_gate_rms": 0.012,
            "formant_ceiling": 5500.0,
            "formant_time_step_ms": 20,
            "formant_window_ms": 25,
            "formant_pre_emphasis_hz": 50,
            "formant_count": 5,
            "minimum_pitch_reliability": 0.35,
            "minimum_formant_reliability": 0.35,
            "brightness_min_hz": 300.0,
            "brightness_max_hz": 4000.0,
            "brightness_mode": BRIGHTNESS_MODE_VOICED,
        }
        live_res = analyze_live_frame(clean, cfg)
        self.assertEqual(live_res["status"], "ok")
        self.assertIsNotNone(live_res["cand_pitch"])
        self.assertLess(abs(live_res["cand_pitch"] - 130.0), 4.0)

        # Octave-jump protection + vowel-nucleus gating remain intact
        tracker = LivePitchTracker()
        self.assertIsNotNone(tracker.update(live_res["cand_pitch"], voicing_confidence=0.9, cpp_db=1.2))
        self.assertIsNone(tracker.update(live_res["cand_pitch"] * 4.0, voicing_confidence=0.9, cpp_db=1.2))
        ok, _ = check_vowel_nucleus(
            voiced=True,
            zcr=live_res["b_res"].get("zcr"),
            sibilant_ratio=live_res["b_res"].get("sibilant_energy_ratio"),
            hnr_db=live_res["hnr_db"],
            cpp_db=live_res["cpp_db"],
            delta_f_hz=1100.0,
        )
        self.assertTrue(ok)

    def test_live_dsp_tick_timing_benchmark(self):
        import time

        sr = 44100
        n = 4096
        src = np.zeros(n, dtype=np.float64)
        src[:: round(sr / 140.0)] = 1.0
        sig = src
        for freq, bw in ((500.0, 70.0), (1500.0, 100.0), (2500.0, 140.0)):
            r = np.exp(-np.pi * bw / sr)
            ang = 2.0 * np.pi * freq / sr
            sig = lfilter([1.0], [1.0, -2.0 * r * np.cos(ang), r ** 2], sig)
        frame = (sig * (0.2 / float(np.max(np.abs(sig))))).astype(np.float32)
        chunk = frame[-1024:]

        cfg = {
            "sample_rate": sr,
            "analysis_frame_ms": 46,
            "pitch_min": 65.0,
            "pitch_max": 450.0,
            "noise_gate_rms": 0.012,
            "formant_ceiling": 5500.0,
            "formant_time_step_ms": 20,
            "formant_window_ms": 25,
            "formant_pre_emphasis_hz": 50,
            "formant_count": 5,
            "minimum_pitch_reliability": 0.35,
            "minimum_formant_reliability": 0.35,
            "brightness_min_hz": 300.0,
            "brightness_max_hz": 4000.0,
            "brightness_mode": BRIGHTNESS_MODE_VOICED,
        }
        spec_buf = IncrementalSpectrogramBuffer(sr, 3.0, n_fft=2048, hop_length=512, max_freq=4000.0)
        # Warmup
        for _ in range(3):
            spec_buf.append_audio(chunk)
            analyze_live_frame(frame, cfg)

        timings_ms = []
        for _ in range(25):
            t0 = time.perf_counter()
            spec_buf.append_audio(chunk)
            analyze_live_frame(frame, cfg)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

        median_ms = float(np.median(timings_ms))
        self.assertLess(median_ms, 20.0, f"Median live DSP tick too slow: {median_ms:.2f} ms")


if __name__ == "__main__":
    unittest.main()
