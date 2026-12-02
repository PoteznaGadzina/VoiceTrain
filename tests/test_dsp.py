import unittest

import numpy as np

from app.dsp import (
    build_frame_measurements,
    compute_breathiness_metrics,
    compute_corrected_h1_h2,
    classify_vowel,
    formant_reliability,
    pitch_reliability,
    resonance_consistency,
    resonance_drift,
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


if __name__ == "__main__":
    unittest.main()
