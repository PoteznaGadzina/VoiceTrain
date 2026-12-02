import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import librosa
import numpy as np
from scipy.signal import lfilter

from app import dsp
from app.main import VoiceTrainApp


SAMPLE_RATE = 16000


def harmonic_signal(f0, duration=0.8, amplitude=0.1, harmonic_weights=None):
    count = int(SAMPLE_RATE * duration)
    time = np.arange(count, dtype=np.float64) / SAMPLE_RATE
    if harmonic_weights is None:
        harmonic_weights = [1.0 / harmonic for harmonic in range(1, 16)]
    signal = sum(
        weight * np.sin(2.0 * np.pi * f0 * harmonic * time)
        for harmonic, weight in enumerate(harmonic_weights, start=1)
    )
    peak = float(np.max(np.abs(signal)))
    return signal * (amplitude / peak) if peak else signal


def source_filter_signal(formants, f0=125.0, duration=0.8, amplitude=0.1, noise=0.0):
    count = int(SAMPLE_RATE * duration)
    source = np.zeros(count, dtype=np.float64)
    source[::round(SAMPLE_RATE / f0)] = 1.0
    signal = source
    for frequency, bandwidth in formants:
        radius = np.exp(-np.pi * bandwidth / SAMPLE_RATE)
        angle = 2.0 * np.pi * frequency / SAMPLE_RATE
        signal = lfilter(
            [1.0],
            [1.0, -2.0 * radius * np.cos(angle), radius**2],
            signal,
        )
    peak = float(np.max(np.abs(signal)))
    signal = signal * (amplitude / peak) if peak else signal
    if noise:
        signal = signal + np.random.default_rng(42).normal(
            scale=noise, size=count
        )
    return signal


class SyntheticPitchValidationTests(unittest.TestCase):
    def test_harmonic_check_recovers_supported_subharmonics_and_rejects_ambiguity(self):
        for expected_f0 in (80.0, 125.0, 220.0, 440.0):
            signal = harmonic_signal(expected_f0)
            estimate, diagnostics = dsp.refine_pitch_candidate(
                signal[:2048], expected_f0 * 0.5, SAMPLE_RATE, (65.0, 800.0)
            )
            self.assertIsNotNone(estimate)
            self.assertLess(abs(estimate - expected_f0), 2.0)
            self.assertIsNone(diagnostics["reason"])

        weights = [0.0 if harmonic % 2 else 1.0 / harmonic
                   for harmonic in range(1, 16)]
        missing_fundamental = harmonic_signal(120.0, harmonic_weights=weights)
        estimate, diagnostics = dsp.refine_pitch_candidate(
            missing_fundamental[:2048], 120.0, SAMPLE_RATE, (65.0, 800.0)
        )
        self.assertIsNone(estimate)
        self.assertEqual(
            diagnostics["reason"], "Ambiguous harmonic or subharmonic candidates"
        )

    def test_low_snr_high_pitch_keeps_ambiguous_frames_missing(self):
        for expected_f0 in (220.0, 440.0):
            clean = harmonic_signal(expected_f0)
            rms = float(np.sqrt(np.mean(clean**2)))
            noisy = clean + np.random.default_rng(int(expected_f0)).normal(
                scale=rms, size=len(clean)
            )
            estimates = librosa.yin(
                noisy, sr=SAMPLE_RATE, fmin=65, fmax=800,
                frame_length=2048, hop_length=256, center=False,
            )
            accepted = []
            rejected = 0
            for index, estimate in enumerate(estimates):
                frame = noisy[index * 256:index * 256 + 2048]
                refined, _ = dsp.refine_pitch_candidate(
                    frame, float(estimate), SAMPLE_RATE, (65.0, 800.0)
                )
                if refined is None:
                    rejected += 1
                else:
                    accepted.append(refined)
            self.assertGreater(len(accepted), 0)
            self.assertGreater(rejected, 0)
            self.assertTrue(all(abs(value - expected_f0) < 5.0 for value in accepted))

    def test_constant_and_changing_pitch_error(self):
        for expected_f0 in (80.0, 125.0, 220.0, 440.0):
            signal = harmonic_signal(expected_f0)
            estimated = librosa.yin(
                signal,
                fmin=65,
                fmax=800,
                sr=SAMPLE_RATE,
                frame_length=2048,
                hop_length=256,
                center=False,
            )
            self.assertLess(abs(float(np.median(estimated)) - expected_f0), 1.0)

        duration = 0.8
        time = np.arange(int(SAMPLE_RATE * duration)) / SAMPLE_RATE
        instantaneous_f0 = np.linspace(100.0, 200.0, len(time))
        phase = 2.0 * np.pi * np.cumsum(instantaneous_f0) / SAMPLE_RATE
        chirp = sum(
            0.1 / harmonic * np.sin(harmonic * phase)
            for harmonic in range(1, 12)
        )
        estimated = librosa.yin(
            chirp,
            fmin=65,
            fmax=400,
            sr=SAMPLE_RATE,
            frame_length=2048,
            hop_length=160,
            center=False,
        )
        frame_times = (
            np.arange(len(estimated)) * 160 + 1024
        ) / SAMPLE_RATE
        expected = np.interp(frame_times, time, instantaneous_f0)
        self.assertLess(float(np.median(np.abs(estimated - expected))), 1.0)

    def test_missing_fundamental_exposes_unobservable_octave_ambiguity(self):
        weights = [0.0 if harmonic % 2 else 1.0 / harmonic
                   for harmonic in range(1, 16)]
        signal = harmonic_signal(120.0, harmonic_weights=weights)
        estimated = librosa.yin(
            signal,
            fmin=65,
            fmax=800,
            sr=SAMPLE_RATE,
            frame_length=2048,
            hop_length=256,
            center=False,
        )
        # With only even harmonics, the sampled waveform itself repeats at 240 Hz.
        self.assertLess(abs(float(np.median(estimated)) - 240.0), 2.0)

    def test_autocorrelation_hnr_tracks_moderate_known_snr(self):
        clean = harmonic_signal(120.0, duration=4096 / SAMPLE_RATE, amplitude=0.15)
        clean_power = float(np.mean(clean**2))
        for snr_db in (0.0, 10.0, 20.0):
            noise_rms = np.sqrt(clean_power / 10.0 ** (snr_db / 10.0))
            noisy = clean + np.random.default_rng(42).normal(
                scale=noise_rms, size=len(clean)
            )
            measured, _ = dsp.compute_breathiness_metrics(
                noisy, 120.0, SAMPLE_RATE
            )
            self.assertIsNotNone(measured)
            self.assertLess(abs(measured - snr_db), 3.0)

        quiet = dsp.compute_breathiness_metrics(np.zeros(4096), 120, SAMPLE_RATE)
        self.assertIsNone(quiet[0])

    def test_pitch_quality_tracks_noise_for_one_controlled_periodic_source(self):
        clean = harmonic_signal(125.0, duration=0.8, amplitude=0.1)
        clean_rms = float(np.sqrt(np.mean(clean**2)))
        measured = {}
        for snr_db in (-10, 0, 10):
            signal = clean + np.random.default_rng(snr_db + 20).normal(
                scale=clean_rms / 10.0 ** (snr_db / 20.0), size=len(clean)
            )
            estimates = librosa.yin(
                signal, sr=SAMPLE_RATE, fmin=65, fmax=800,
                frame_length=2048, hop_length=256, center=False,
            )
            errors = []
            scores = []
            for index, estimate in enumerate(estimates):
                frame = signal[index * 256:index * 256 + 2048]
                hnr, _ = dsp.compute_breathiness_metrics(
                    frame, float(estimate), SAMPLE_RATE
                )
                score, _ = dsp.pitch_reliability(
                    estimate, periodicity=dsp.periodicity_from_hnr(hnr),
                    rms_dbfs=20.0 * np.log10(max(float(np.sqrt(np.mean(frame**2))), 1e-6)),
                    pitch_range=(65, 800),
                )
                errors.append(abs(float(estimate) - 125.0))
                scores.append(score)
            measured[snr_db] = (float(np.median(errors)), float(np.mean(scores)))

        self.assertGreater(measured[-10][0], measured[10][0])
        self.assertLess(measured[-10][1], measured[10][1])
        self.assertLess(measured[-10][1], 0.2)
        self.assertGreater(measured[10][1], 0.8)


class SyntheticFormantAndQualityTests(unittest.TestCase):
    def test_burg_formants_against_known_source_filter_resonances(self):
        if not dsp.HAS_PARSELMOUTH:
            self.skipTest("praat-parselmouth is unavailable")
        configurations = (
            ((700, 80), (1200, 100), (2600, 150)),
            ((300, 70), (2300, 100), (3000, 150)),
            ((350, 70), (900, 90), (2200, 140)),
        )
        measured_errors = []
        for expected in configurations:
            profile = dsp.compute_formant_profile(
                source_filter_signal(expected), SAMPLE_RATE
            )
            errors = [
                abs(profile[index * 2] - expected[index][0])
                if np.isfinite(profile[index * 2]) else np.inf
                for index in range(3)
            ]
            measured_errors.append(errors)
            self.assertLess(errors[0], 150.0)
            self.assertLess(errors[1], 400.0)

        self.assertGreater(measured_errors[0][2], 400.0)

    def test_formant_scale_invariance_and_missing_bandwidth_handling(self):
        resonance = ((350, 70), (900, 90), (2200, 140))
        quiet_profile = dsp.compute_formant_profile(
            source_filter_signal(resonance, amplitude=0.03), SAMPLE_RATE
        )
        loud_profile = dsp.compute_formant_profile(
            source_filter_signal(resonance, amplitude=0.1), SAMPLE_RATE
        )
        if dsp.HAS_PARSELMOUTH:
            for index in (0, 2):
                self.assertLess(abs(quiet_profile[index] - loud_profile[index]), 2.0)
            short_profile = dsp.compute_formant_profile(
                source_filter_signal(resonance, duration=0.03), SAMPLE_RATE
            )
            self.assertTrue(np.isfinite(short_profile[0]))
            self.assertTrue(np.isfinite(short_profile[2]))

        score, _ = dsp.formant_reliability(
            (500, np.nan, 1500, np.nan, 2500, np.nan),
            periodicity=0.9,
            rms_dbfs=-20,
        )
        self.assertEqual(score, 0.0)
        self.assertTrue(any("bandwidth is missing" in reason for reason in _))
        per_formant, per_formant_reasons = dsp.formant_reliability_by_formant(
            (500, 60, 1500, np.nan, 2500, 600), periodicity=0.9, rms_dbfs=-20
        )
        self.assertGreater(per_formant["f1"], 0.8)
        self.assertEqual(per_formant["f2"], 0.0)
        self.assertEqual(per_formant["f3"], 0.0)
        self.assertTrue(any("missing" in reason for reason in per_formant_reasons["f2"]))
        self.assertTrue(any("broad" in reason.lower() for reason in per_formant_reasons["f3"]))
        no_voicing_score, _ = dsp.formant_reliability(
            (500, 60, 1500, 90, 2500, 140), periodicity=None
        )
        self.assertEqual(no_voicing_score, 0.0)

    def test_noisy_formant_profile_with_unverified_bandwidths_is_rejected(self):
        if not dsp.HAS_PARSELMOUTH:
            self.skipTest("praat-parselmouth is unavailable")
        expected = ((350, 70), (900, 90), (2200, 140))
        signal = source_filter_signal(expected, noise=0.005)
        profile = dsp.compute_formant_profile(signal, SAMPLE_RATE)
        hnr, _ = dsp.compute_breathiness_metrics(
            signal[:4096], 125.0, SAMPLE_RATE
        )
        rms_dbfs = 20.0 * np.log10(
            float(np.sqrt(np.mean(signal[:4096] ** 2)))
        )
        score, _ = dsp.formant_reliability(
            profile,
            periodicity=dsp.periodicity_from_hnr(hnr),
            rms_dbfs=rms_dbfs,
        )
        errors = [
            abs(profile[index * 2] - expected[index][0])
            for index in range(3)
        ]
        self.assertGreater(max(errors), 1000.0)
        self.assertLess(score, 0.35)
        self.assertTrue(any("bandwidth" in reason.lower() for reason in _))

    def test_corrected_h1_h2_recovers_known_source_ratio_and_cpp_is_scale_invariant(self):
        duration = 0.8
        time = np.arange(int(SAMPLE_RATE * duration)) / SAMPLE_RATE
        f0 = 120.0
        source = sum(
            0.1 / harmonic * np.sin(2 * np.pi * f0 * harmonic * time)
            for harmonic in range(1, 30)
        )
        profile = []
        filtered = source.copy()
        for frequency, bandwidth in ((500, 70), (1500, 100), (2500, 150)):
            profile.extend((frequency, bandwidth))
            radius = np.exp(-np.pi * bandwidth / SAMPLE_RATE)
            angle = 2 * np.pi * frequency / SAMPLE_RATE
            filtered = lfilter(
                [1.0], [1.0, -2 * radius * np.cos(angle), radius**2], filtered
            )
        source_h1_h2 = dsp.compute_voice_metrics(source, f0, SAMPLE_RATE)[2]
        corrected = dsp.compute_corrected_h1_h2(
            filtered, f0, SAMPLE_RATE, tuple(profile)
        )
        self.assertAlmostEqual(corrected, source_h1_h2, delta=0.1)

        spectrum = np.abs(np.fft.rfft(source * np.hanning(len(source))))
        cpp_values = [dsp.compute_cpp(spectrum * scale, SAMPLE_RATE)
                      for scale in (1.0, 0.1, 0.01)]
        self.assertLess(max(cpp_values) - min(cpp_values), 1e-8)
        self.assertIsNone(dsp.compute_cpp(np.zeros(16), SAMPLE_RATE))

    def test_reference_vowel_labels_require_calibration_and_unknowns_stay_unknown(self):
        self.assertIsNone(dsp.classify_vowel(700, 1200))
        baselines = {
            "vowel_a": {"f1": 700, "f2": 1200},
            "vowel_i": {"f1": 300, "f2": 2300},
            "vowel_u": {"f1": 350, "f2": 900},
        }
        self.assertEqual(dsp.classify_vowel(700, 1200, baselines), "/a/")
        self.assertIsNone(dsp.classify_vowel(950, 2100, baselines))

    def test_short_audio_returns_shape_compatible_missing_measurements(self):
        result = dsp.analyze_speech(
            np.zeros(1023), SAMPLE_RATE,
            frame_length=1024, hop_length=256,
        )
        self.assertEqual(result["times_s"], [])
        self.assertEqual(result["raw"], {"f1": [], "f2": [], "f3": []})
        self.assertEqual(result["zcr"], [])
        self.assertEqual(result["hnr_db"], [])

    def test_stationary_white_noise_is_not_reported_as_a_speech_region(self):
        noise = 0.05 * np.random.default_rng(43).normal(size=SAMPLE_RATE)
        result = dsp.analyze_speech(
            noise, SAMPLE_RATE, pitch_min=65, pitch_max=400,
            frame_length=1024, hop_length=256,
        )
        self.assertFalse(result["speech_regions"])
        self.assertLess(float(np.mean(result["speech_active"])), 0.05)
        self.assertIsNotNone(result["noise_floor_dbfs"])

    def test_connected_vowels_reject_unverifiable_formant_segments(self):
        if not dsp.HAS_PARSELMOUTH:
            self.skipTest("praat-parselmouth is unavailable")
        baselines = {
            "vowel_a": {"f1": 700, "f2": 1200},
            "vowel_i": {"f1": 300, "f2": 2300},
            "vowel_u": {"f1": 350, "f2": 900},
        }
        connected = np.concatenate((
            source_filter_signal(((700, 80), (1200, 100), (2600, 150)), duration=0.5),
            source_filter_signal(((300, 70), (2300, 100), (3000, 150)), duration=0.5),
        ))
        result = dsp.analyze_speech(
            connected, SAMPLE_RATE, baselines=baselines,
            pitch_min=65, pitch_max=800, frame_length=1024, hop_length=160,
            speech_rms_threshold=0.005,
        )
        accepted = [segment for segment in result["vowel_segments"] if segment["accepted"]]
        self.assertEqual([segment["vowel"] for segment in accepted], ["/a/"])
        self.assertEqual(len(result["vowel_segments"]), 2)
        self.assertIsNone(result["vowel_segments"][1]["vowel"])
        self.assertEqual(
            result["vowel_segments"][1]["rejection_reason"],
            "Insufficient formant reliability",
        )
        self.assertGreater(accepted[0]["f1_center_hz"], 600.0)
        self.assertLess(accepted[0]["f2_center_hz"], 1400.0)


class SyntheticResonanceAndAlignmentTests(unittest.TestCase):
    def test_consistency_is_mad_about_the_median_and_drift_respects_time_gaps(self):
        summary = dsp.resonance_consistency(
            [1, 1, 1, 9], target_min=0, target_max=2, total_frame_count=8
        )
        self.assertEqual(summary["median_resonance_shift_pct"], 1.0)
        self.assertEqual(summary["median_absolute_deviation_pct"], 0.0)
        self.assertEqual(summary["consistency_median_deviation"], 0.0)
        self.assertEqual(summary["target_percentage"], 75.0)
        self.assertEqual(summary["usable_frame_percentage"], 50.0)

        drift = dsp.resonance_drift(
            [0, 0, 0, 10, 10], [0.0, 0.1, 0.2, 1.0, 1.1],
            stable_threshold=1.0,
        )
        self.assertEqual(drift["within_phrase_drift"], 10.0)
        self.assertAlmostEqual(drift["stable_duration_s"], 0.2)
        self.assertEqual(drift["overall_resonance_deviation"], 0.0)

    def test_dtw_handles_identical_speed_change_noise_and_unrelated_features(self):
        t = np.linspace(0.0, 4.0 * np.pi, 80)
        base = np.column_stack((np.sin(t), np.cos(t)))
        identical = dsp.automatic_feature_alignment(base, base.copy())
        self.assertTrue(identical["reliable"])
        self.assertAlmostEqual(identical["normalized_mean_cost"], 0.0, places=6)

        slower = dsp.automatic_feature_alignment(base, np.repeat(base, 2, axis=0))
        self.assertTrue(slower["reliable"])
        self.assertEqual(slower["recording_length_ratio"], 2.0)

        noisy = dsp.automatic_feature_alignment(
            base, base + np.random.default_rng(2).normal(scale=0.05, size=base.shape)
        )
        self.assertTrue(noisy["reliable"])
        unrelated = dsp.automatic_feature_alignment(
            base,
            np.random.default_rng(3).normal(size=base.shape),
        )
        self.assertFalse(unrelated["reliable"])
        self.assertIn("inspect", unrelated["status"])
        too_slow = dsp.automatic_feature_alignment(
            base, np.repeat(base, 3, axis=0)
        )
        self.assertFalse(too_slow["reliable"])
        with self.assertRaises(ValueError):
            dsp.automatic_feature_alignment(
                np.asarray([[np.nan]]), np.asarray([[0.0]])
            )
        silence = dsp.automatic_feature_alignment(
            np.ones((16, 13)), np.ones((20, 13))
        )
        self.assertFalse(silence["features_informative"])
        self.assertFalse(silence["reliable"])
        held_feature = np.vstack((
            base[:30], np.repeat(base[30:31], 40, axis=0), base[30:]
        ))
        pathological = dsp.automatic_feature_alignment(base, held_feature)
        self.assertGreater(pathological["max_consecutive_warp_steps"], 30)
        self.assertFalse(pathological["reliable"])
        self.assertIn("excessive local warping", pathological["status"])

    def test_audio_dtw_reports_cost_for_same_slowed_paused_noisy_and_unrelated_clips(self):
        def tone(frequency, duration=0.35):
            t = np.arange(int(SAMPLE_RATE * duration)) / SAMPLE_RATE
            return 0.12 * (
                np.sin(2 * np.pi * frequency * t)
                + 0.25 * np.sin(4 * np.pi * frequency * t)
            )

        pause = np.zeros(int(0.15 * SAMPLE_RATE))
        original = np.concatenate((tone(120), pause, tone(190), pause, tone(260)))
        same = dsp.automatic_audio_alignment(
            original, SAMPLE_RATE, original.copy(), SAMPLE_RATE
        )
        self.assertTrue(same["reliable"])
        self.assertAlmostEqual(same["normalized_mean_cost"], 0.0, places=6)

        slowed = np.concatenate((
            np.zeros(int(0.25 * SAMPLE_RATE)),
            librosa.effects.time_stretch(original, rate=0.8),
            np.zeros(int(0.1 * SAMPLE_RATE)),
        ))
        time_warped = dsp.automatic_audio_alignment(
            original, SAMPLE_RATE, slowed, SAMPLE_RATE
        )
        self.assertTrue(time_warped["reliable"])
        self.assertGreater(time_warped["recording_length_ratio"], 1.0)
        self.assertLessEqual(time_warped["recording_length_ratio"], 2.0)

        noisy = original + np.random.default_rng(4).normal(
            scale=0.005, size=len(original)
        )
        noisy_result = dsp.automatic_audio_alignment(
            original, SAMPLE_RATE, noisy, SAMPLE_RATE
        )
        self.assertFalse(noisy_result["reliable"])


class BackwardCompatibilityValidationTests(unittest.TestCase):
    def test_old_settings_and_flat_calibration_migrate(self):
        with tempfile.TemporaryDirectory() as folder:
            settings_path = Path(folder) / "settings.json"
            baseline_path = Path(folder) / "baseline.json"
            settings_path.write_text(
                json.dumps({"pitch_min": 90, "theme_mode": "White"}),
                encoding="utf-8",
            )
            baseline_path.write_text(
                json.dumps({
                    "baseline_pitch": 125,
                    "baseline_resonance": 1800,
                    "baseline_weight": -3,
                }),
                encoding="utf-8",
            )
            settings = VoiceTrainApp._load_settings(
                SimpleNamespace(settings_path=str(settings_path))
            )
            baseline = VoiceTrainApp._load_baselines(
                SimpleNamespace(baseline_path=str(baseline_path))
            )

        self.assertEqual(settings["pitch_min"], 90)
        self.assertEqual(settings["theme_mode"], "White")
        self.assertIn("formant_ceiling", settings)
        self.assertEqual(baseline["vowel_a"]["pitch"], 125)
        self.assertEqual(baseline["vowel_a"]["centroid"], 1800)

    def test_invalid_frame_values_export_as_strict_json_nulls(self):
        frames = dsp.build_frame_measurements(
            [0.0, 0.02],
            f0=[120.0, np.nan],
            f1=[500.0, np.nan],
            hnr_db=[12.0, None],
            vowel=["/a/", None],
            voiced=np.asarray([True, False], dtype=np.bool_),
        )
        encoded = json.dumps(frames, allow_nan=False)
        self.assertIn('"f0_hz": null', encoded)
        self.assertIsNone(frames[1]["f1_hz"])

    def test_deleting_recording_removes_its_metadata_sidecar(self):
        class RecordingItem:
            def __init__(self, path):
                self.path = path

            def data(self, _role):
                return {"path": self.path}

        class RecordingList:
            def __init__(self, item):
                self.item = item

            def currentItem(self):
                return self.item

        class StatusLabel:
            def setText(self, text):
                self.text = text

        with tempfile.TemporaryDirectory() as folder:
            audio_path = Path(folder) / "clip.wav"
            metadata_path = Path(folder) / "clip.json"
            audio_path.write_bytes(b"test audio placeholder")
            metadata_path.write_text('{"analysis_status":"complete"}', encoding="utf-8")
            fake = SimpleNamespace(
                recordings_list=RecordingList(RecordingItem(str(audio_path))),
                stop_playback=lambda: None,
                ab_paths={"A": str(audio_path), "B": None},
                ab_status_label=StatusLabel(),
                refresh_recordings_list=lambda: None,
            )

            VoiceTrainApp.delete_selected_recording(fake)

            self.assertFalse(audio_path.exists())
            self.assertFalse(metadata_path.exists())
            self.assertIsNone(fake.ab_paths["A"])


if __name__ == "__main__":
    unittest.main()
