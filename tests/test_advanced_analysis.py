import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from app import dsp


class SpeechSegmentationTests(unittest.TestCase):
    def setUp(self):
        self.sample_rate = 16000

    def test_speech_activity_separates_voiced_unvoiced_and_silence(self):
        rng = np.random.default_rng(7)
        voiced_t = np.arange(int(0.35 * self.sample_rate)) / self.sample_rate
        voiced = 0.18 * np.sin(2 * np.pi * 140 * voiced_t)
        unvoiced_noise = rng.normal(size=int(0.25 * self.sample_rate))
        unvoiced = np.convolve(
            unvoiced_noise, np.ones(8) / 8.0, mode="same"
        )
        unvoiced *= 0.08 / np.sqrt(np.mean(unvoiced**2))
        silence = np.zeros(int(0.2 * self.sample_rate))
        signal = np.concatenate((voiced, silence, unvoiced, silence, voiced))
        result = dsp.analyze_speech(
            signal, self.sample_rate,
            pitch_min=80, pitch_max=250,
            frame_length=1024, hop_length=256,
            speech_rms_threshold=0.01,
        )

        self.assertGreaterEqual(len(result["speech_regions"]), 2)
        voiced_states = np.asarray(result["voiced"], dtype=bool)
        active_states = np.asarray(result["speech_active"], dtype=bool)
        self.assertTrue(np.any(voiced_states))
        self.assertTrue(np.any(active_states & ~voiced_states))
        self.assertTrue(np.any(~active_states))
        self.assertEqual(len(result["times_s"]), len(result["speech_active"]))

    def test_missing_praat_leaves_formants_missing_without_disabling_vad(self):
        time = np.arange(self.sample_rate) / self.sample_rate
        signal = 0.15 * np.sin(2 * np.pi * 150 * time)
        with patch.object(dsp, "HAS_PARSELMOUTH", False):
            result = dsp.analyze_speech(
                signal, self.sample_rate, pitch_min=80, pitch_max=250,
                frame_length=1024, hop_length=256,
            )
        self.assertFalse(result["available"])
        self.assertTrue(result["speech_regions"])
        self.assertTrue(all(value is None for value in result["raw"]["f1"]))
        self.assertFalse(any(result["valid"]))


class FormantAndVowelTests(unittest.TestCase):
    def test_vowel_reference_classification_has_unknown_rejection(self):
        baselines = {
            "vowel_a": {"f1": 700, "f2": 1200},
            "vowel_i": {"f1": 300, "f2": 2300},
            "vowel_u": {"f1": 350, "f2": 900},
        }
        close = dsp.classify_vowel_reference(700, 1200, baselines)
        far = dsp.classify_vowel_reference(950, 2100, baselines)
        ambiguous = dsp.classify_vowel_reference(
            500, 1400,
            {
                "vowel_a": {"f1": 550, "f2": 1300},
                "vowel_i": {"f1": 500, "f2": 1500},
            },
        )
        self.assertEqual(close["label"], "/a/")
        self.assertAlmostEqual(close["reliability"], 1.0)
        self.assertIsNone(far["label"])
        self.assertIsNone(ambiguous["label"])
        self.assertIn("Ambiguous", ambiguous["reason"])
        self.assertIsNone(
            dsp.classify_vowel_reference(500, 1500, {})["label"]
        )

    def test_smoothing_preserves_gaps_and_discontinuities_are_located(self):
        raw = np.asarray([500, 510, 520, np.nan, 530, 1200, 1210], dtype=float)
        smoothed = dsp.smooth_formant_track(raw, 3)
        self.assertTrue(np.isnan(smoothed[3]))
        self.assertFalse(np.isnan(smoothed[4]))
        jumps = dsp.detect_tracking_discontinuities(
            np.arange(len(raw)) * 0.01, {"f1": raw}
        )
        self.assertEqual([jump["index"] for jump in jumps], [5])
        self.assertEqual(jumps[0]["formant"], "f1")

    def test_formant_tracks_include_raw_smoothed_bandwidth_and_validity(self):
        sample_rate = 16000
        duration = 0.8
        time = np.arange(int(sample_rate * duration)) / sample_rate
        # A harmonic source passed through broad resonances, suitable for a pipeline check.
        source = sum(
            (0.12 / harmonic) * np.sin(2 * np.pi * 125 * harmonic * time)
            for harmonic in range(1, 25)
        )
        result = dsp.analyze_speech(
            source, sample_rate,
            baselines={
                "vowel_a": {"f1": 700, "f2": 1200},
                "vowel_i": {"f1": 300, "f2": 2300},
                "vowel_u": {"f1": 350, "f2": 900},
            },
            pitch_min=70, pitch_max=300,
            formant_ceiling=5000,
            frame_length=1024, hop_length=256,
            smoothing_frames=3,
        )
        self.assertEqual(len(result["raw"]["f1"]), len(result["times_s"]))
        self.assertEqual(len(result["smoothed"]["f2"]), len(result["times_s"]))
        self.assertEqual(len(result["bandwidth_hz"]["f1"]), len(result["times_s"]))
        self.assertEqual(len(result["formant_reliability"]), len(result["times_s"]))
        self.assertTrue(all(value is None or value > 0 for value in result["raw"]["f1"]))
        self.assertEqual(result["valid"], [value >= 0.35 for value in result["formant_reliability"]])
        if result["available"]:
            self.assertTrue(any(value is not None for value in result["bandwidth_hz"]["f1"]))
        for segment in result["vowel_segments"]:
            self.assertIn("f1_onset_hz", segment)
            self.assertIn("f1_center_hz", segment)
            self.assertIn("f1_offset_hz", segment)
            self.assertIn("f2_movement_hz", segment)


class AlignmentAndRepeatabilityTests(unittest.TestCase):
    def test_manual_alignment_is_monotonic_and_maps_multiple_anchors(self):
        result = dsp.manual_alignment_map(
            [0.0, 0.5, 1.0, 1.5],
            [(0.0, 0.0), (1.0, 0.8), (2.0, 1.6)],
        )
        np.testing.assert_allclose(result, [0.0, 0.4, 0.8, 1.2])
        with self.assertRaises(ValueError):
            dsp.manual_alignment_map([0, 1], [(0, 0), (1, 0.5), (0.5, 0.8)])

    def test_automatic_alignment_reliability_and_bounds(self):
        features = np.asarray([[0, 1], [1, 0], [1, 1], [0, 0]], dtype=float)
        aligned = dsp.automatic_feature_alignment(features, features.copy())
        self.assertTrue(aligned["reliable"])
        self.assertEqual(aligned["normalized_mean_cost"], 0.0)
        unrelated = dsp.automatic_feature_alignment(
            np.asarray([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=float),
            np.asarray([[1, 1], [1, 0], [0, 0], [0, 1]], dtype=float),
        )
        self.assertFalse(unrelated["reliable"])
        self.assertIn("inspect", unrelated["status"])
        with self.assertRaises(ValueError):
            dsp.automatic_feature_alignment(np.ones((1500, 2)), np.ones((1500, 2)))

    def test_aligned_playback_preserves_inputs_and_returns_stereo_safe_mono(self):
        sample_rate = 8000
        time = np.arange(sample_rate) / sample_rate
        a = (0.1 * np.sin(2 * np.pi * 180 * time)).astype(np.float32)
        b = (0.1 * np.sin(2 * np.pi * 190 * time)).astype(np.float32)
        before_a, before_b = a.copy(), b.copy()
        output, output_rate = dsp.build_aligned_alternating_audio(
            a, sample_rate, b, sample_rate, [(0, 0), (1, 1)]
        )
        self.assertEqual(output_rate, sample_rate)
        self.assertGreater(len(output), len(a))
        np.testing.assert_array_equal(a, before_a)
        np.testing.assert_array_equal(b, before_b)

    def test_repeatability_requires_matching_recording_conditions(self):
        rows = [
            {
                "session_id": "s1", "avg_pitch": 140, "avg_f1": 500,
                "sample_rate": 16000, "input_device_name": "mic",
                "processing_signature": "p1", "calibration_version": "c1",
                "valid_frame_percentage": 90,
            },
            {
                "session_id": "s1", "avg_pitch": 142, "avg_f1": 520,
                "sample_rate": 16000, "input_device_name": "mic",
                "processing_signature": "p1", "calibration_version": "c1",
                "valid_frame_percentage": 80,
            },
            {
                "session_id": "s2", "avg_pitch": 150, "avg_f1": 540,
                "sample_rate": 16000, "input_device_name": "mic",
                "processing_signature": "p1", "calibration_version": "c1",
            },
            {"avg_pitch": 130},
        ]
        result = dsp.summarize_repeatability(rows)
        sessions = {session["session_id"]: session for session in result["sessions"]}
        self.assertEqual(sessions["s1"]["metrics"]["avg_pitch"], 141)
        self.assertTrue(sessions["s1"]["conditions_consistent_within_session"])
        self.assertEqual(result["between_session"]["avg_pitch"]["comparable_session_count"], 2)
        self.assertEqual(result["excluded_condition_mismatch_count"], 1)


class TargetProfilePersistenceTests(unittest.TestCase):
    def test_profile_validation_round_trip_and_optional_ranges(self):
        profile = dsp.validate_target_profile({
            "name": "Custom",
            "pitch": [130, 180],
            "resonance": None,
            "weight": [-4, 2],
            "hnr": None,
            "cpp": [4, 14],
            "consistency": [0, 8],
            "target_percentage": [70, 100],
        })
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "profiles.json")
            dsp.save_target_profiles(path, [profile])
            loaded = dsp.load_target_profiles(path)
        self.assertEqual(loaded, [profile])
        with self.assertRaises(ValueError):
            dsp.validate_target_profile({"name": "Bad", "pitch": [200, 100]})
        with self.assertRaises(OSError):
            dsp.load_target_profiles(os.path.join(os.path.dirname(path), "missing.json"))

    def test_legacy_recording_metadata_remains_groupable(self):
        summary = dsp.summarize_repeatability([
            {"recording_id": "legacy-a", "avg_pitch": 130},
            {"recording_id": "legacy-b", "avg_pitch": 140},
        ])
        self.assertEqual(len(summary["sessions"]), 2)
        self.assertFalse(summary["between_session"])


if __name__ == "__main__":
    unittest.main()
