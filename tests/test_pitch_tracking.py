import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PyQt5.QtWidgets import QApplication
from scipy.signal import lfilter

from app import dsp


def _realistic_speech(f0_hz, sample_rate, duration_s=0.6, snr_db=14.0, seed=7):
    """Synthesize realistic source-filter speech with glottal roll-off and formants."""
    n = int(round(sample_rate * duration_s))
    t = np.arange(n, dtype=np.float64) / sample_rate
    # Glottal-like harmonic series with natural 1/h^1.4 spectral tilt
    signal = sum(
        (1.0 / (h ** 1.4)) * np.sin(2.0 * np.pi * f0_hz * h * t)
        for h in range(1, 20)
        if f0_hz * h < sample_rate * 0.45
    )
    # Neutral vowel vocal-tract filter
    for freq, bw in ((500.0, 70.0), (1500.0, 100.0), (2500.0, 140.0)):
        r = np.exp(-np.pi * bw / sample_rate)
        ang = 2.0 * np.pi * freq / sample_rate
        signal = lfilter([1.0], [1.0, -2.0 * r * np.cos(ang), r ** 2], signal)
    peak = float(np.max(np.abs(signal)))
    if peak > 0:
        signal = signal * (0.15 / peak)
    sig_rms = float(np.sqrt(np.mean(signal ** 2)))
    noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    rng = np.random.default_rng(seed)
    return (signal + rng.normal(scale=noise_rms, size=n)).astype(np.float32)


class PitchTrackingAndAntiFlickerTests(unittest.TestCase):
    def test_44100_and_48000_realistic_speech_pitch_tracking(self):
        for sr in (44100, 48000):
            win_len = dsp.recommended_pitch_window_length(sr, 65.0)
            self.assertGreaterEqual(win_len, 4096)
            for target_f0 in (95.0, 140.0, 210.0, 280.0):
                audio = _realistic_speech(target_f0, sr, duration_s=0.65, snr_db=14.0, seed=int(target_f0))
                step = int(round(sr * 0.05))
                accepted = []
                total = 0
                for end in range(win_len, len(audio), step):
                    total += 1
                    seg = audio[end - win_len : end]
                    raw_p = dsp.estimate_pitch_yin(seg, sr, 65.0, 800.0)
                    cand, _ = dsp.refine_pitch_candidate(seg, raw_p, sr, (65.0, 800.0))
                    if cand is not None:
                        hnr, db = dsp.compute_breathiness_metrics(seg, cand, sr)
                        per = dsp.periodicity_from_hnr(hnr)
                        pq, _ = dsp.pitch_reliability(
                            cand, periodicity=per, rms_dbfs=db, pitch_range=(65.0, 800.0)
                        )
                        if pq >= 0.35:
                            accepted.append(cand)
                self.assertGreater(len(accepted) / max(1, total), 0.85)
                self.assertLess(abs(float(np.median(accepted)) - target_f0), 3.0)

    def test_analyze_speech_detects_44100_and_48000_voiced_pitch(self):
        for sr in (44100, 48000):
            audio = _realistic_speech(110.0, sr, duration_s=0.8, snr_db=15.0, seed=110)
            res = dsp.analyze_speech(
                audio, sr, pitch_min=65.0, pitch_max=800.0, speech_rms_threshold=0.012
            )
            voiced = np.asarray(res["voiced"], dtype=bool)
            pitches = np.asarray(res["pitch_hz"], dtype=float)
            valid = pitches[voiced & np.isfinite(pitches)]
            self.assertGreater(int(np.sum(voiced)), 20)
            self.assertLess(abs(float(np.median(valid)) - 110.0), 3.0)

    def test_live_pitch_display_holds_across_brief_unvoiced_dip_without_flickering(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"VOICETRAIN_DATA_DIR": os.path.join(tmp, "audio")}):
                with patch("app.main.pyaudio.PyAudio", side_effect=OSError("no audio")):
                    from app.main import VoiceTrainApp

                    win = VoiceTrainApp()
                    try:
                        win.sample_rate = 44100
                        voiced_pcm = (
                            np.clip(_realistic_speech(125.0, 44100, duration_s=0.35), -1.0, 1.0)
                            * 32767.0
                        ).astype(np.int16)
                        win.update_pitch_resonance_weight(voiced_pcm)
                        held_text = win.pitch_display.text()
                        self.assertNotIn("--", held_text)
                        self.assertIn("Hz", held_text)

                        # Brief 1-tick unvoiced noise dip holds UI label while plot logs NaN
                        rng = np.random.default_rng(1)
                        unvoiced_pcm = (rng.normal(scale=0.03, size=8192) * 32767.0).astype(np.int16)
                        win.update_pitch_resonance_weight(unvoiced_pcm)
                        self.assertEqual(win.pitch_display.text(), held_text)
                        self.assertTrue(np.isnan(win.pitch_history[-1]))

                        # Sustained silence (> 3 hold ticks) clears readout cleanly
                        silence_pcm = np.zeros(8192, dtype=np.int16)
                        for _ in range(4):
                            win.update_pitch_resonance_weight(silence_pcm)
                        self.assertIn("--", win.pitch_display.text())
                    finally:
                        win.close()

    def test_compute_live_formant_profile_reliable_on_44100_speech(self):
        if not dsp.HAS_PARSELMOUTH:
            self.skipTest("praat-parselmouth is unavailable")
        sr = 44100
        n = int(round(sr * 0.25))
        src = np.zeros(n, dtype=np.float64)
        src[:: round(sr / 120.0)] = 1.0
        sig = src
        for freq, bw in ((500.0, 70.0), (1500.0, 100.0), (2500.0, 140.0)):
            r = np.exp(-np.pi * bw / sr)
            ang = 2.0 * np.pi * freq / sr
            sig = lfilter([1.0], [1.0, -2.0 * r * np.cos(ang), r ** 2], sig)
        sig = sig * (0.15 / float(np.max(np.abs(sig))))
        sig_rms = float(np.sqrt(np.mean(sig ** 2)))
        sig = sig + np.random.default_rng(42).normal(scale=sig_rms / (10.0 ** (25.0 / 20.0)), size=n)
        seg = sig[-4096:]
        profile = dsp.compute_live_formant_profile(
            seg, sr, 5500.0, periodicity=0.85, rms_dbfs=-20.0
        )
        qualities, _ = dsp.formant_reliability_by_formant(
            profile, periodicity=0.85, rms_dbfs=-20.0
        )
        self.assertTrue(np.isfinite(profile[0]))
        self.assertTrue(np.isfinite(profile[2]))
        self.assertGreaterEqual(qualities["f1"], 0.35)
        self.assertGreaterEqual(qualities["f2"], 0.35)

    def test_live_brightness_speaking_default_and_auto_fallback_and_formant_display(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"VOICETRAIN_DATA_DIR": os.path.join(tmp, "audio")}):
                with patch("app.main.pyaudio.PyAudio", side_effect=OSError("no audio")):
                    from app.main import VoiceTrainApp

                    win = VoiceTrainApp()
                    try:
                        win.sample_rate = 44100
                        # Default reference mode is Speaking so live brightness works immediately
                        self.assertEqual(win.ref_mode_combo.currentText(), "Ref: Speaking")

                        # Simulate user baselines where vowel_a/i/u lack f1/f2 (pre-fix calibration)
                        # while speaking has a valid centroid
                        win.baselines = {
                            "vowel_a": {"f1": None, "f2": None, "centroid": 1050.0, "brightness_voiced_median_hz": 1050.0},
                            "speaking": {"pitch": 125.0, "centroid": 950.0, "brightness_voiced_median_hz": 950.0},
                        }
                        voiced_pcm = (
                            np.clip(_realistic_speech(125.0, 44100, duration_s=0.35), -1.0, 1.0)
                            * 32767.0
                        ).astype(np.int16)

                        # 1. Default Ref: Speaking renders active brightness & formants
                        win.update_pitch_resonance_weight(voiced_pcm)
                        self.assertTrue(win.resonance_meter.active)
                        self.assertIn("%", win.resonance_display.text())
                        self.assertTrue(np.isfinite(win.brightness_raw_pct_history[-1]))
                        if dsp.HAS_PARSELMOUTH:
                            self.assertNotEqual(win.formant_display.text(), "F1: -- | F2: -- | F3: -- Hz")
                            self.assertTrue(np.isfinite(win.f1_history[-1]) or np.isfinite(win.f2_history[-1]))

                        # 2. Even if switched to Ref: Auto (Vowel-Aware) with f1=None baselines,
                        # live view gracefully falls back to speaking baseline instead of going blank
                        win.ref_mode_combo.setCurrentText("Ref: Auto (Vowel-Aware)")
                        win.update_pitch_resonance_weight(voiced_pcm)
                        self.assertTrue(win.resonance_meter.active)
                        self.assertIn("spk (fallback)", win.resonance_display.text())
                        self.assertTrue(np.isfinite(win.brightness_raw_pct_history[-1]))
                    finally:
                        win.close()


if __name__ == "__main__":
    unittest.main()
