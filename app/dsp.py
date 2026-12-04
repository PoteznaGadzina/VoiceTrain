from collections import deque
from datetime import datetime, timezone
import json

import librosa
import numpy as np

PITCH_HARMONIC_SCORE_MIN_DB = 5.5
PITCH_HARMONIC_OVERRIDE_SCORE_MIN_DB = 8.0
PITCH_HARMONIC_MARGIN_MIN_DB = 4.0

BRIGHTNESS_METHODOLOGY_VERSION = "brightness_v2"
DEFAULT_BRIGHTNESS_MIN_HZ = 300.0
DEFAULT_BRIGHTNESS_MAX_HZ = 4000.0
BRIGHTNESS_MODE_VOICED = "voiced"
BRIGHTNESS_MODE_WHOLE_SPEECH = "whole_speech"
CLIPPING_PEAK_THRESHOLD = 0.985

try:
    import parselmouth
    HAS_PARSELMOUTH = True
except ImportError:
    parselmouth = None
    HAS_PARSELMOUTH = False


def clamp01(value):
    """Clamp a finite numeric value to a 0-1 score."""
    if not np.isfinite(value):
        return 0.0
    return float(np.clip(value, 0.0, 1.0))


def periodicity_from_hnr(hnr_db):
    """Convert the autocorrelation HNR ratio back to its periodicity coefficient."""
    hnr = _finite_or_none(hnr_db)
    if hnr is None:
        return None
    ratio = float(10.0 ** (hnr / 10.0))
    return ratio / (1.0 + ratio)


def pitch_reliability(pitch_hz, periodicity=None, rms_dbfs=None, voicing_probability=None,
                      pitch_range=(40.0, 1200.0)):
    """Return an uncalibrated signal-quality heuristic, not pitch-error probability."""
    reasons = []
    pitch_hz = _finite_or_none(pitch_hz)
    if pitch_hz is None or pitch_hz <= 0:
        return 0.0, ["No plausible pitch estimate"]

    fmin, fmax = pitch_range
    if periodicity is None and voicing_probability is None:
        return 0.0, ["No voicing evidence available"]

    score = 1.0
    if pitch_hz < fmin or pitch_hz > fmax:
        return 0.0, ["Pitch outside configured range"]
    if periodicity is not None:
        p = clamp01(float(periodicity))
        score *= p
        if p < 0.55:
            reasons.append("Weak periodicity")
    if voicing_probability is not None:
        vp = clamp01(float(voicing_probability))
        score *= vp
        if vp < 0.55:
            reasons.append("Low voicing confidence")
    if rms_dbfs is not None and np.isfinite(rms_dbfs) and rms_dbfs < -45:
        score *= 0.6
        reasons.append("Low signal level")
    if not reasons:
        reasons.append("Plausible voiced estimate")
    return clamp01(score), reasons


def recommended_pitch_window_length(sample_rate, pitch_min=65.0):
    """Return a power-of-two analysis window covering >=3 periods of pitch_min (min 2048)."""
    sr = max(1, int(round(float(sample_rate))))
    pmin = max(float(pitch_min), 40.0)
    min_samples = max(2048, int(np.ceil(sr * max(0.065, 3.0 / pmin))))
    return 1 << int(np.ceil(np.log2(min_samples)))


def estimate_pitch_yin(window, sample_rate, pitch_min, pitch_max):
    """Run uncentered YIN with a sample-rate-scaled frame length and return median F0 (Hz)."""
    samples = np.asarray(window, dtype=np.float32).reshape(-1)
    if (
        samples.size < 2048
        or sample_rate <= 0
        or not np.all(np.isfinite(samples))
    ):
        return None
    fmin = float(pitch_min)
    fmax = float(pitch_max)
    if not 0.0 < fmin < fmax:
        return None
    frame_len = min(int(samples.size), recommended_pitch_window_length(sample_rate, fmin))
    frame_len = max(2048, frame_len)
    hop_len = max(256, frame_len // 4)
    y_in = samples[-frame_len:] if samples.size < frame_len + hop_len else samples
    estimates = librosa.yin(
        y_in,
        fmin=fmin,
        fmax=fmax,
        sr=int(sample_rate),
        frame_length=frame_len,
        hop_length=hop_len,
        center=False,
    )
    finite = np.asarray(estimates, dtype=np.float64)
    finite = finite[np.isfinite(finite) & (finite > 0.0)]
    if finite.size == 0:
        return None
    return float(np.median(finite))


def refine_pitch_candidate(frame, candidate_hz, sample_rate,
                           pitch_range=(40.0, 1200.0)):
    """Check a YIN candidate against its harmonic/subharmonic alternatives.

    Uses inter-harmonic valley floors so dense low-F0 harmonics at 44.1/48 kHz
    do not contaminate adjacent floor probes, while rejecting genuine octave
    ambiguity such as missing-fundamental signals.
    """
    samples = np.asarray(frame, dtype=np.float64).reshape(-1)
    candidate_hz = _finite_or_none(candidate_hz)
    if (
        candidate_hz is None or candidate_hz <= 0 or sample_rate <= 0
        or samples.size < 256 or not np.all(np.isfinite(samples))
    ):
        return None, {
            "candidate_hz": None, "score_db": None, "margin_db": None,
            "reason": "Invalid pitch input",
        }

    fmin, fmax = (float(pitch_range[0]), float(pitch_range[1]))
    if not 0 < fmin < fmax:
        return None, {
            "candidate_hz": None, "score_db": None, "margin_db": None,
            "reason": "Invalid pitch range",
        }

    factors = [1.0]
    factors.extend(float(multiplier) for multiplier in range(2, 9))
    factors.extend(1.0 / divisor for divisor in range(2, 5))
    candidates = sorted({
        candidate_hz * factor for factor in factors
        if fmin <= candidate_hz * factor <= fmax
    })
    centered = samples - np.mean(samples)
    windowed = centered * np.hanning(centered.size)
    fft_size = 1 << int(np.ceil(np.log2(centered.size * 4)))
    spectrum = np.abs(np.fft.rfft(windowed, n=fft_size))
    bin_hz = float(sample_rate) / fft_size
    bandwidth_hz = float(sample_rate) / centered.size
    scored = []
    details = {}

    for frequency in candidates:
        harmonic_scores = []
        harmonic_count = min(
            15, int((sample_rate / 2.0 - 2.0 * bandwidth_hz) / frequency)
        )
        peak_radius = max(
            1, int(np.ceil(min(1.5 * bandwidth_hz, 0.25 * frequency) / bin_hz))
        )
        valley_radius = max(
            1, int(np.ceil(min(1.0 * bandwidth_hz, 0.15 * frequency) / bin_hz))
        )
        for harmonic in range(1, harmonic_count + 1):
            center = int(round(harmonic * frequency / bin_hz))
            left = max(1, center - peak_radius)
            right = min(spectrum.size, center + peak_radius + 1)
            if left >= right:
                continue
            peak = float(np.max(spectrum[left:right]))
            valleys = []
            for valley_mult in (harmonic - 0.5, harmonic + 0.5):
                if valley_mult <= 0.2:
                    continue
                v_center = int(round(valley_mult * frequency / bin_hz))
                v_left = max(1, v_center - valley_radius)
                v_right = min(spectrum.size, v_center + valley_radius + 1)
                if v_left < v_right:
                    valleys.append(float(np.median(spectrum[v_left:v_right])))
            if not valleys:
                continue
            floor = float(np.median(valleys))
            harmonic_scores.append(
                20.0 * np.log10((peak + 1e-12) / (floor + 1e-12))
            )
        if len(harmonic_scores) >= 4:
            core = harmonic_scores[:6]
            core_mean = float(np.mean(core))
            all_mean = float(np.mean(harmonic_scores[:12]))
            score = 0.7 * core_mean + 0.3 * all_mean
            odd_core = float(np.mean(core[0::2]))
            even_core = float(np.mean(core[1::2])) if len(core) >= 2 else core_mean
            strong_count = sum(1 for val in harmonic_scores if val >= 8.0)
            strong_ratio = float(strong_count) / float(len(harmonic_scores))
            scored.append((frequency, score))
            details[frequency] = {
                "core": core,
                "odd_core": odd_core,
                "even_core": even_core,
                "strong_count": strong_count,
                "strong_ratio": strong_ratio,
            }

    scored.sort(key=lambda item: item[1], reverse=True)
    if not scored:
        return None, {
            "candidate_hz": None,
            "score_db": None,
            "margin_db": None,
            "reason": "Insufficient harmonic candidates",
        }
    if len(scored) == 1:
        frequency, score = scored[0]
        accepted = (
            abs(frequency - candidate_hz) <= max(0.5, candidate_hz * 0.005)
            and score >= PITCH_HARMONIC_SCORE_MIN_DB
        )
        return (
            float(frequency) if accepted else None,
            {
                "candidate_hz": frequency,
                "score_db": score,
                "margin_db": None,
                "reason": None if accepted else "Insufficient harmonic candidates",
                "selection": "Only in-range supported candidate" if accepted else None,
            },
        )

    def _effective_margin(target_f, target_score):
        info = details[target_f]
        is_true_fund = (
            info["odd_core"] >= 5.0
            and (info["even_core"] - info["odd_core"]) < 10.0
        )
        rivals = []
        for f_other, s_other in scored:
            if abs(f_other - target_f) <= 1e-6:
                continue
            if f_other > target_f and is_true_fund:
                ratio = f_other / target_f
                nearest_int = int(round(ratio))
                if (
                    nearest_int >= 3
                    and (nearest_int % 2 == 1)
                    and abs(ratio - nearest_int) < 0.03
                ):
                    non_mult = [
                        info["core"][idx]
                        for idx in range(len(info["core"]))
                        if (idx + 1) % nearest_int != 0
                    ]
                    if non_mult and float(np.mean(non_mult)) >= 5.0:
                        continue
            rivals.append((f_other, s_other))
        if not rivals:
            return None
        return target_score - rivals[0][1]

    best_frequency, best_score = scored[0]
    margin = _effective_margin(best_frequency, best_score)
    orig_entry = next(
        (
            (frequency, score)
            for frequency, score in scored
            if abs(frequency - candidate_hz) <= max(0.5, candidate_hz * 0.005)
        ),
        None,
    )
    if orig_entry is not None:
        orig_freq, orig_score = orig_entry
        orig_info = details[orig_freq]
        if (
            orig_score >= PITCH_HARMONIC_SCORE_MIN_DB
            and orig_info["odd_core"] >= 3.5
            and (orig_info["even_core"] - orig_info["odd_core"]) < 8.0
            and (best_score - orig_score) < 3.5
        ):
            orig_margin = _effective_margin(orig_freq, orig_score)
            return float(orig_freq), {
                "candidate_hz": float(orig_freq),
                "score_db": orig_score,
                "margin_db": orig_margin,
                "reason": None,
                "selection": "YIN candidate retained under harmonic support",
            }

    best_info = details[best_frequency]
    if best_score < PITCH_HARMONIC_OVERRIDE_SCORE_MIN_DB:
        reason = "Weak harmonic support"
    elif margin is not None and margin < PITCH_HARMONIC_MARGIN_MIN_DB:
        reason = "Ambiguous harmonic or subharmonic candidates"
    elif (
        orig_entry is not None
        and best_frequency > orig_entry[0] * 1.5
        and best_info["strong_count"] <= details[orig_entry[0]]["strong_count"]
        and best_info["strong_ratio"] <= 0.55
    ):
        reason = "Ambiguous harmonic or subharmonic candidates"
    else:
        reason = None
    return (
        float(best_frequency) if reason is None else None,
        {
            "candidate_hz": best_frequency,
            "score_db": best_score,
            "margin_db": margin,
            "reason": reason,
            "selection": "Harmonic candidate" if reason is None else None,
        },
    )


def formant_reliability_by_formant(formant_profile, periodicity=None, rms_dbfs=None):
    """Return per-formant heuristic scores; these are not error probabilities."""
    profile = np.asarray(formant_profile, dtype=np.float64).reshape(-1)
    names = ("f1", "f2", "f3")
    bounds = ((150.0, 1200.0), (500.0, 3200.0), (1500.0, 4000.0))
    scores = {name: 0.0 for name in names}
    reasons = {name: [] for name in names}
    if profile.size < 6:
        return scores, {name: ["Incomplete formant profile"] for name in names}

    frequencies = profile[0::2][:3]
    bandwidths = profile[1::2][:3]
    periodicity_value = _finite_or_none(periodicity)
    if periodicity_value is None:
        return scores, {name: ["No voiced-periodicity evidence available"] for name in names}

    for index, name in enumerate(names):
        frequency = _finite_or_none(frequencies[index])
        bandwidth = _finite_or_none(bandwidths[index])
        low, high = bounds[index]
        if frequency is None or not low <= frequency <= high:
            reasons[name].append("Formant frequency is missing or out of range")
            continue
        if bandwidth is None or bandwidth <= 0 or bandwidth > 1000:
            reasons[name].append("Formant bandwidth is missing or out of range")
            continue
        if bandwidth > 500:
            reasons[name].append("Very broad formant bandwidth")
            continue
        if index and np.isfinite(frequencies[index - 1]) and frequency <= frequencies[index - 1]:
            reasons[name].append("Formant ordering is implausible")
            continue
        if index < 2 and np.isfinite(frequencies[index + 1]) and frequencies[index + 1] <= frequency:
            reasons[name].append("Formant ordering is implausible")
            continue
        score = clamp01(periodicity_value)
        if periodicity_value < 0.55:
            reasons[name].append("Weak voiced periodicity")
        if rms_dbfs is not None and np.isfinite(rms_dbfs) and rms_dbfs < -45:
            score *= 0.6
            reasons[name].append("Low signal level")
        scores[name] = clamp01(score)
        if not reasons[name]:
            reasons[name].append("Plausible formant configuration; accuracy unverified")
    return scores, reasons


def formant_reliability(formant_profile, periodicity=None, rms_dbfs=None):
    """Return a heuristic formant-quality score; it is not an error probability."""
    scores, per_formant_reasons = formant_reliability_by_formant(
        formant_profile, periodicity=periodicity, rms_dbfs=rms_dbfs
    )
    score = min(scores["f1"], scores["f2"])
    reasons = sorted({
        reason
        for name in ("f1", "f2")
        for reason in per_formant_reasons[name]
    })
    return clamp01(score), reasons


def voice_quality_reliability(voiced_ratio, rms_dbfs=None, periodicity=None):
    """Reliability of aggregate voice-quality calculations, not acoustic quality itself."""
    reasons = []
    ratio = clamp01(voiced_ratio)
    score = ratio
    if ratio < 0.3:
        reasons.append("Insufficient voiced material")
    if rms_dbfs is not None and np.isfinite(rms_dbfs) and rms_dbfs < -45:
        score *= 0.6
        reasons.append("Low signal level")
    if periodicity is not None:
        p = clamp01(float(periodicity))
        score *= p
        if p < 0.55:
            reasons.append("Unstable periodicity")
    if not reasons:
        reasons.append("Enough reliable voiced material")
    return clamp01(score), reasons


def classify_vowel(f1_hz, f2_hz, baselines=None):
    """Compatibility wrapper: classify only against calibrated references."""
    return classify_vowel_reference(f1_hz, f2_hz, baselines or {})["label"]


def resonance_consistency(resonance_shifts, target_min=None, target_max=None,
                          window_size=12, total_frame_count=None):
    """Summarize resonance-shift location, robust spread, and target-zone membership."""
    values = np.asarray([
        numeric for numeric in (_finite_or_none(value) for value in resonance_shifts)
        if numeric is not None
    ], dtype=np.float64)
    if values.size == 0:
        return {
            "valid_frame_count": 0,
            "usable_frame_percentage": 0.0 if total_frame_count else None,
            "median_resonance_shift_pct": None,
            "median_absolute_deviation_pct": None,
            "consistency_median_deviation": None,
            "consistency_variation": None,
            "target_percentage": None,
            "rolling_values": [],
        }

    median = float(np.median(values))
    deviations = np.abs(values - median)
    median_deviation = float(np.median(deviations))
    rolling = []
    size = max(1, int(window_size))
    for i in range(size - 1, values.size):
        rolling.append(float(np.median(values[max(0, i - size + 1):i + 1])))

    target_pct = None
    if target_min is not None and target_max is not None:
        in_zone = (values >= float(target_min)) & (values <= float(target_max))
        target_pct = float(np.mean(in_zone) * 100.0)

    return {
        "valid_frame_count": int(values.size),
        "usable_frame_percentage": (
            100.0 * int(values.size) / int(total_frame_count)
            if total_frame_count and int(total_frame_count) > 0 else None
        ),
        "median_resonance_shift_pct": median,
        "median_absolute_deviation_pct": median_deviation,
        "consistency_median_deviation": median_deviation,
        "consistency_variation": median_deviation,
        "target_percentage": target_pct,
        "rolling_values": rolling,
    }


def resonance_drift(resonance_shifts, times=None, stable_threshold=3.0):
    """Calculate endpoint shift, total drift, robust spread, and sampled stable duration."""
    pairs = []
    for index, value in enumerate(resonance_shifts):
        numeric = _finite_or_none(value)
        if numeric is None:
            continue
        timestamp = None
        if times is not None and index < len(times):
            timestamp = _finite_or_none(times[index])
        pairs.append((numeric, timestamp))
    values = np.asarray([value for value, _ in pairs], dtype=np.float64)
    if values.size == 0:
        return {
            "starting_resonance": None,
            "ending_resonance": None,
            "median_resonance_shift_pct": None,
            "median_absolute_deviation_pct": None,
            "overall_resonance_deviation": None,
            "within_phrase_drift": None,
            "drift_direction": "Unknown",
            "stable_duration_s": None,
        }
    start = float(values[0])
    end = float(values[-1])
    drift = float(end - start)
    direction = "Flat"
    if abs(drift) >= float(stable_threshold):
        direction = "Rising" if drift > 0 else "Falling"

    median = float(np.median(values))
    median_deviation = float(np.median(np.abs(values - median)))
    stable_duration = None
    timed_pairs = [(value, timestamp) for value, timestamp in pairs if timestamp is not None]
    if len(timed_pairs) > 1:
        timed_values = np.asarray([value for value, _ in timed_pairs], dtype=np.float64)
        timed_stable = np.abs(timed_values - median) <= float(stable_threshold)
        valid_times = np.asarray([timestamp for _, timestamp in timed_pairs], dtype=np.float64)
        time_deltas = np.diff(valid_times)
        positive_deltas = time_deltas[time_deltas > 0]
        if positive_deltas.size:
            typical_step = float(np.median(positive_deltas))
            contiguous = (
                (time_deltas > 0)
                & (time_deltas <= typical_step * 1.5)
                & timed_stable[:-1]
                & timed_stable[1:]
            )
            stable_duration = float(np.sum(time_deltas[contiguous]))

    return {
        "starting_resonance": start,
        "ending_resonance": end,
        "median_resonance_shift_pct": median,
        "median_absolute_deviation_pct": median_deviation,
        "overall_resonance_deviation": median_deviation,
        "within_phrase_drift": drift,
        "drift_direction": direction,
        "stable_duration_s": stable_duration,
    }


def build_frame_measurements(times, f0=None, f1=None, f2=None, f3=None,
                             bandwidths=None, reliability=None, **values):
    """Create a uniform timestamped frame table; invalid values remain None/NaN-safe."""
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    numeric_sources = {}
    for name, source in (
        ("f0_hz", f0), ("f1_hz", f1), ("f2_hz", f2), ("f3_hz", f3),
        ("pitch_reliability", reliability),
    ):
        numeric_sources[name] = (
            None if source is None else np.asarray(source, dtype=np.float64).reshape(-1)
        )
    bandwidth_sources = (
        [None, None, None] if bandwidths is None else [
            None if source is None else np.asarray(source, dtype=np.float64).reshape(-1)
            for source in bandwidths
        ]
    )
    value_sources = {
        name: None if source is None else list(source)
        for name, source in values.items()
    }
    result = []
    for i, timestamp in enumerate(times):
        row = {"timestamp_s": None if not np.isfinite(timestamp) else float(timestamp)}
        for name, source in numeric_sources.items():
            if source is None:
                row[name] = None
            else:
                row[name] = None if i >= len(source) or not np.isfinite(source[i]) else float(source[i])
        if bandwidths is not None:
            for j, key in enumerate(("b1_hz", "b2_hz", "b3_hz")):
                source = bandwidth_sources[j] if j < len(bandwidth_sources) else None
                row[key] = None if source is None or i >= len(source) or not np.isfinite(source[i]) else float(source[i])
        for name, source in value_sources.items():
            if source is None:
                row[name] = None
            else:
                source = list(source)
                if i >= len(source):
                    row[name] = None
                else:
                    item = source[i]
                    if isinstance(item, (str, np.str_)):
                        row[name] = str(item)
                    elif isinstance(item, (bool, np.bool_)):
                        row[name] = bool(item)
                    elif item is None:
                        row[name] = None
                    else:
                        row[name] = None if not np.isfinite(item) else float(item)
        result.append(row)
    return result


def recommended_formant_ceiling(
    median_pitch_hz,
    default_ceiling=5500.0,
    pitch_threshold_hz=165.0,
    low_pitch_ceiling=5000.0,
    high_pitch_ceiling=5500.0,
):
    """Choose a pitch-aware Praat maximum_formant ceiling (5000 Hz for deeper voices)."""
    pitch = _finite_or_none(median_pitch_hz)
    if pitch is not None and pitch > 0.0:
        if pitch < float(pitch_threshold_hz):
            return float(low_pitch_ceiling)
        return float(high_pitch_ceiling)
    return float(default_ceiling)


def validate_vowel_triangle(
    baselines,
    min_a_f1_hz=550.0,
    min_au_distance=0.18,
    min_au_f1_gap_hz=120.0,
    min_triangle_area_hz2=45000.0,
    max_i_f1_hz=480.0,
    min_i_f2_hz=1800.0,
    max_u_f1_hz=520.0,
    max_u_f2_hz=1400.0,
):
    """Detect collapsed or mis-tracked F1/F2 vowel triangles across /a/, /i/, and /u/."""
    baselines = baselines if isinstance(baselines, dict) else {}

    def _get_f1_f2(key):
        entry = baselines.get(key)
        if not isinstance(entry, dict):
            return None, None
        f1 = _finite_or_none(entry.get("f1"))
        f2 = _finite_or_none(entry.get("f2"))
        if f1 is None or f2 is None or f1 <= 0.0 or f2 <= 0.0:
            return None, None
        return float(f1), float(f2)

    a_f1, a_f2 = _get_f1_f2("vowel_a")
    i_f1, i_f2 = _get_f1_f2("vowel_i")
    u_f1, u_f2 = _get_f1_f2("vowel_u")

    warnings = []
    a_f1_too_low = False
    au_too_close = False
    i_invalid = False
    u_invalid = False
    collapsed = False
    au_distance = None
    au_f1_gap = None
    triangle_area = None

    if a_f1 is not None and a_f1 < float(min_a_f1_hz):
        a_f1_too_low = True
        collapsed = True
        warnings.append(
            f"/a/ F1 is unusually low ({a_f1:.0f} Hz < {min_a_f1_hz:.0f} Hz). "
            "Try a wider, unrounded 'ah' (as in 'mama') or lower the Formant Ceiling (e.g. 5000 Hz) and re-record /a/."
        )

    if i_f1 is not None and (i_f1 > float(max_i_f1_hz) or i_f2 < float(min_i_f2_hz)):
        i_invalid = True
        warnings.append(
            f"/i/ formants look mid/central (F1={i_f1:.0f} Hz, F2={i_f2:.0f} Hz; "
            f"expected F1 <= {max_i_f1_hz:.0f} Hz and F2 >= {min_i_f2_hz:.0f} Hz). "
            "Try a tighter, brighter 'ee' (not 'eh') and re-record /i/."
        )

    if u_f1 is not None and (u_f1 > float(max_u_f1_hz) or u_f2 > float(max_u_f2_hz)):
        u_invalid = True
        warnings.append(
            f"/u/ formants look unrounded/front (F1={u_f1:.0f} Hz, F2={u_f2:.0f} Hz; "
            f"expected F1 <= {max_u_f1_hz:.0f} Hz and F2 <= {max_u_f2_hz:.0f} Hz). "
            "Try a more rounded, back 'oo' (as in 'boot') and re-record /u/."
        )

    if a_f1 is not None and u_f1 is not None:
        au_f1_gap = float(a_f1 - u_f1)
        mean_f1 = max(0.5 * (a_f1 + u_f1), 150.0)
        mean_f2 = max(0.5 * (a_f2 + u_f2), 500.0)
        au_distance = float(
            np.hypot((a_f1 - u_f1) / mean_f1, (a_f2 - u_f2) / mean_f2) / np.sqrt(2.0)
        )
        if au_distance < float(min_au_distance) or au_f1_gap < float(min_au_f1_gap_hz):
            au_too_close = True
            collapsed = True
            warnings.append(
                f"Collapsed vowel triangle: /a/ ({a_f1:.0f}/{a_f2:.0f} Hz) is too close to "
                f"/u/ ({u_f1:.0f}/{u_f2:.0f} Hz). Re-record /a/ with a wider jaw opening "
                "or lower the Formant Ceiling."
            )

    if a_f1 is not None and i_f1 is not None and u_f1 is not None:
        triangle_area = float(
            0.5
            * abs(
                a_f1 * (i_f2 - u_f2)
                + i_f1 * (u_f2 - a_f2)
                + u_f1 * (a_f2 - i_f2)
            )
        )
        if triangle_area < float(min_triangle_area_hz2):
            collapsed = True
            if not warnings:
                warnings.append(
                    f"Vowel triangle area is very small ({triangle_area:.0f} Hz^2). "
                    "Re-record /a/ with a clear wide-open 'ah' or lower the Formant Ceiling."
                )

    return {
        "valid": len(warnings) == 0,
        "collapsed": bool(collapsed),
        "a_f1_too_low": bool(a_f1_too_low),
        "au_too_close": bool(au_too_close),
        "i_invalid": bool(i_invalid),
        "u_invalid": bool(u_invalid),
        "au_distance": au_distance,
        "au_f1_gap_hz": au_f1_gap,
        "triangle_area_hz2": triangle_area,
        "warnings": warnings,
    }


class LivePitchTracker:
    """3-frame median smoother with isolated octave-jump and confidence/CPP guards."""

    def __init__(
        self,
        median_window=3,
        max_jump_semitones=10.5,
        min_voicing_confidence=0.35,
        min_cpp_db=0.40,
        max_gap_frames=5,
        confirm_jump_tolerance_st=4.0,
    ):
        self.median_window = max(1, int(median_window))
        self.max_jump_semitones = float(max_jump_semitones)
        self.min_voicing_confidence = float(min_voicing_confidence)
        self.min_cpp_db = float(min_cpp_db)
        self.max_gap_frames = max(0, int(max_gap_frames))
        self.confirm_jump_tolerance_st = float(confirm_jump_tolerance_st)
        self._recent = deque(maxlen=self.median_window)
        self._pending_jump = None
        self._miss_count = 0

    def reset(self):
        self._recent.clear()
        self._pending_jump = None
        self._miss_count = 0

    def update(
        self,
        pitch_hz,
        voicing_confidence=None,
        cpp_db=None,
        min_voicing_confidence=None,
    ):
        pitch = _finite_or_none(pitch_hz)
        if pitch is None or pitch <= 0.0:
            self._miss_count += 1
            if self._miss_count > self.max_gap_frames:
                self.reset()
            return None

        conf = _finite_or_none(voicing_confidence)
        cpp = _finite_or_none(cpp_db)
        min_conf = (
            self.min_voicing_confidence
            if min_voicing_confidence is None
            else float(min_voicing_confidence)
        )
        if conf is not None and conf < min_conf:
            self._miss_count += 1
            if self._miss_count > self.max_gap_frames:
                self.reset()
            return None
        if cpp is not None and cpp < self.min_cpp_db:
            self._miss_count += 1
            if self._miss_count > self.max_gap_frames:
                self.reset()
            return None
        if cpp is not None and conf is not None and cpp < 0.75 and conf < 0.55:
            self._miss_count += 1
            if self._miss_count > self.max_gap_frames:
                self.reset()
            return None

        if self._recent:
            ref_pitch = float(np.median(self._recent))
            jump_st = abs(12.0 * np.log2(pitch / ref_pitch))
            if jump_st > self.max_jump_semitones:
                if (
                    self._pending_jump is not None
                    and abs(12.0 * np.log2(pitch / self._pending_jump))
                    <= self.confirm_jump_tolerance_st
                ):
                    self._recent.clear()
                    self._recent.append(self._pending_jump)
                    self._recent.append(float(pitch))
                    self._pending_jump = None
                    self._miss_count = 0
                    return float(np.median(self._recent))
                self._pending_jump = float(pitch)
                return None

        self._pending_jump = None
        self._miss_count = 0
        self._recent.append(float(pitch))
        return float(np.median(self._recent))


def filter_pitch_outliers(
    pitches,
    max_jump_semitones=10.5,
    median_window=3,
    max_gap_frames=5,
):
    """Reject isolated octave-jump spikes and apply a 3-frame rolling median over voiced runs."""
    arr = np.asarray(
        [np.nan if _finite_or_none(v) is None else float(v) for v in pitches],
        dtype=np.float64,
    )
    arr[(~np.isfinite(arr)) | (arr <= 0.0)] = np.nan
    n = arr.size
    if n == 0:
        return arr

    # First pass: reject isolated single-frame spikes that jump > max_jump_semitones
    # away from adjacent voiced context (without dropping genuine sustained register shifts).
    cleaned = arr.copy()
    valid_idx = np.flatnonzero(np.isfinite(cleaned))
    if valid_idx.size >= 3:
        for k, idx in enumerate(valid_idx):
            val = cleaned[idx]
            prev_vals = []
            for j in range(k - 1, max(-1, k - 4), -1):
                p_idx = valid_idx[j]
                if idx - p_idx <= max_gap_frames + 2 and np.isfinite(cleaned[p_idx]):
                    prev_vals.append(cleaned[p_idx])
                    if len(prev_vals) >= 2:
                        break
            next_vals = []
            for j in range(k + 1, min(valid_idx.size, k + 4)):
                n_idx = valid_idx[j]
                if n_idx - idx <= max_gap_frames + 2 and np.isfinite(cleaned[n_idx]):
                    next_vals.append(cleaned[n_idx])
                    if len(next_vals) >= 2:
                        break

            if prev_vals and next_vals:
                prev_med = float(np.median(prev_vals))
                next_med = float(np.median(next_vals))
                jump_prev = abs(12.0 * np.log2(val / prev_med))
                jump_next = abs(12.0 * np.log2(val / next_med))
                neighbor_diff = abs(12.0 * np.log2(prev_med / next_med))
                if (
                    jump_prev > float(max_jump_semitones)
                    and jump_next > float(max_jump_semitones)
                    and neighbor_diff <= float(max_jump_semitones)
                ):
                    cleaned[idx] = np.nan
            elif prev_vals and not next_vals:
                # Trailing isolated single-frame spike at end of voiced run
                prev_med = float(np.median(prev_vals))
                if abs(12.0 * np.log2(val / prev_med)) > float(max_jump_semitones):
                    cleaned[idx] = np.nan
            elif next_vals and not prev_vals:
                # Leading isolated single-frame spike at onset of voiced run
                next_med = float(np.median(next_vals))
                if abs(12.0 * np.log2(val / next_med)) > float(max_jump_semitones):
                    cleaned[idx] = np.nan

    # Second pass: causal 3-frame rolling median (preserving NaN gaps cleanly)
    win = max(1, int(median_window))
    if win <= 1:
        return cleaned
    out = np.full(n, np.nan, dtype=np.float64)
    buf = deque(maxlen=win)
    gap = 0
    for idx, val in enumerate(cleaned):
        if not np.isfinite(val):
            gap += 1
            if gap > int(max_gap_frames):
                buf.clear()
            continue
        gap = 0
        buf.append(float(val))
        out[idx] = float(np.median(buf))
    return out


def compute_cpp(spectrum, sample_rate):
    """Return a basic cepstral peak-prominence estimate, not standardized CPPS."""
    spectrum = np.asarray(spectrum, dtype=np.float64).reshape(-1)
    if (
        sample_rate <= 0
        or spectrum.size < 8
        or not np.all(np.isfinite(spectrum))
        or float(np.max(np.abs(spectrum))) <= 1e-12
    ):
        return None
    relative_floor = max(float(np.max(spectrum)) * 1e-6, 1e-12)
    log_mag = 20.0 * np.log10(np.maximum(spectrum, relative_floor))
    cepstrum = np.fft.irfft(log_mag)

    q_min = max(1, int(sample_rate / 500.0))
    q_max = min(len(cepstrum) // 2, int(sample_rate / 60.0))
    if q_max <= q_min + 2:
        return None

    region = cepstrum[q_min:q_max]
    q_idx = np.arange(len(region), dtype=np.float32)
    slope, intercept = np.polyfit(q_idx, region, 1)
    trend = slope * q_idx + intercept

    peak_i = int(np.argmax(region))
    cpp_val = float(region[peak_i] - trend[peak_i])
    return cpp_val if np.isfinite(cpp_val) else None


def brightness_processing_config(
    sample_rate,
    fmin_hz=DEFAULT_BRIGHTNESS_MIN_HZ,
    fmax_hz=DEFAULT_BRIGHTNESS_MAX_HZ,
    frame_ms=46.0,
    hop_ms=12.0,
    mode=BRIGHTNESS_MODE_VOICED,
):
    """Return canonical brightness processing configuration metadata."""
    sr = int(sample_rate) if sample_rate and sample_rate > 0 else 0
    fmin = float(fmin_hz)
    fmax = float(fmax_hz)
    effective_fmax = min(fmax, sr * 0.475) if sr > 0 else fmax
    return {
        "methodology_version": BRIGHTNESS_METHODOLOGY_VERSION,
        "fmin_hz": fmin,
        "fmax_hz": fmax,
        "effective_fmax_hz": float(effective_fmax),
        "window": "hann",
        "weighting": "magnitude",
        "dc_removed": True,
        "pre_emphasis": False,
        "frame_ms": float(frame_ms),
        "hop_ms": float(hop_ms),
        "sample_rate": sr,
        "analysis_mode": str(mode),
    }


def _frame_periodicity_estimate(x_dc, sample_rate):
    """Estimate maximum normalized autocorrelation periodicity in 50-1000 Hz."""
    n = int(x_dc.size)
    if n < 64 or sample_rate <= 0:
        return 0.0
    energy = float(np.sum(x_dc ** 2))
    if energy <= 1e-12:
        return 0.0
    lag_min = max(2, int(sample_rate / 1000.0))
    lag_max = min(n // 2, int(sample_rate / 50.0))
    if lag_max <= lag_min:
        return 0.0
    fft = np.fft.rfft(x_dc, n=2 * n)
    autocorr = np.fft.irfft(fft * np.conjugate(fft))[:n]
    peak_lag = lag_min + int(np.argmax(autocorr[lag_min:lag_max]))
    first = x_dc[:-peak_lag]
    second = x_dc[peak_lag:]
    denom = float(np.sqrt(np.sum(first ** 2) * np.sum(second ** 2)))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(autocorr[peak_lag] / denom, 0.0, 1.0))


def _invalid_brightness_result(mode, fmin_hz, effective_fmax, reason, clipped=False,
                               rms=0.0, rms_dbfs=-120.0, zcr=0.0, periodicity=None):
    return {
        "centroid_hz": None,
        "valid": False,
        "quality": 0.0,
        "quality_label": "Invalid",
        "rejection_reason": reason,
        "clipped": bool(clipped),
        "rms": float(rms),
        "rms_dbfs": float(rms_dbfs),
        "zcr": float(zcr),
        "spectral_flatness": None,
        "periodicity": periodicity,
        "snr_est_db": None,
        "sibilant_energy_ratio": None,
        "cpp_db": None,
        "high_low_ratio_db": None,
        "spectral_slope_db_per_khz": None,
        "high_freq_harmonic_ratio": None,
        "formant_context": {"f1_hz": None, "f2_hz": None, "f3_hz": None},
        "band_hz": [float(fmin_hz), float(effective_fmax)],
        "mode": str(mode),
    }


def compute_frame_brightness(
    window,
    sample_rate,
    fmin_hz=DEFAULT_BRIGHTNESS_MIN_HZ,
    fmax_hz=DEFAULT_BRIGHTNESS_MAX_HZ,
    noise_gate_rms=0.01,
    pitch_hz=None,
    hnr_db=None,
    voiced=None,
    speech_active=None,
    mode=BRIGHTNESS_MODE_VOICED,
    noise_floor_dbfs=None,
    formant_profile=None,
):
    """Compute audited linear-magnitude spectral centroid and quality diagnostics.

    Brightness is independent of F0 tracking and Praat formant extraction so that
    missing pitch or formants never disable absolute spectral brightness.
    """
    mode = str(mode or BRIGHTNESS_MODE_VOICED)
    if mode not in (BRIGHTNESS_MODE_VOICED, BRIGHTNESS_MODE_WHOLE_SPEECH):
        mode = BRIGHTNESS_MODE_VOICED

    arr = np.asarray(window).reshape(-1)
    if np.issubdtype(arr.dtype, np.integer):
        x = arr.astype(np.float64) / 32768.0
    else:
        x = arr.astype(np.float64)

    sr = float(sample_rate) if sample_rate is not None else 0.0
    fmin = float(fmin_hz)
    effective_fmax = min(float(fmax_hz), sr * 0.475) if sr > 0 else float(fmax_hz)

    if sr <= 0 or x.size < 64 or not np.all(np.isfinite(x)) or not (0.0 < fmin < effective_fmax):
        return _invalid_brightness_result(
            mode, fmin, effective_fmax, "Invalid frame or frequency band"
        )

    clipped_samples = int(np.sum(np.abs(x) >= CLIPPING_PEAK_THRESHOLD))
    clipped = bool(clipped_samples >= 3 or (clipped_samples / float(x.size)) >= 0.002)

    x_dc = x - float(np.mean(x))
    rms = float(np.sqrt(np.mean(x_dc ** 2)))
    rms_dbfs = float(20.0 * np.log10(max(rms, 1e-6)))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x_dc))))) if x_dc.size > 1 else 0.0

    gate = max(float(noise_gate_rms), 1e-4)
    if rms < gate:
        return _invalid_brightness_result(
            mode, fmin, effective_fmax, "Below noise gate / silence",
            clipped=clipped, rms=rms, rms_dbfs=rms_dbfs, zcr=zcr,
        )

    if clipped:
        return _invalid_brightness_result(
            mode, fmin, effective_fmax, "Signal clipped",
            clipped=True, rms=rms, rms_dbfs=rms_dbfs, zcr=zcr,
        )

    win = np.hanning(x_dc.size)
    win_sum = float(np.sum(win))
    spectrum = np.abs(np.fft.rfft(x_dc * win)) / max(win_sum, 1e-12)
    freqs = np.fft.rfftfreq(x_dc.size, d=1.0 / sr)

    band_mask = (freqs >= fmin) & (freqs <= effective_fmax)
    band_freqs = freqs[band_mask]
    band_mag = spectrum[band_mask]
    total_mag = float(np.sum(band_mag))
    if band_freqs.size == 0 or total_mag <= 1e-12:
        return _invalid_brightness_result(
            mode, fmin, effective_fmax, "No in-band spectral energy",
            clipped=clipped, rms=rms, rms_dbfs=rms_dbfs, zcr=zcr,
        )

    band_power = band_mag ** 2
    mean_band_power = float(np.mean(band_power))
    band_flatness = (
        float(np.exp(np.mean(np.log(np.maximum(band_power, 1e-24)))) / mean_band_power)
        if mean_band_power > 1e-24
        else 1.0
    )

    full_power = spectrum[1:] ** 2
    mean_full_power = float(np.mean(full_power)) if full_power.size else 0.0
    full_flatness = (
        float(np.exp(np.mean(np.log(np.maximum(full_power, 1e-24)))) / mean_full_power)
        if mean_full_power > 1e-24
        else 1.0
    )

    periodicity = periodicity_from_hnr(hnr_db) if hnr_db is not None else None
    ac_peak = (
        _frame_periodicity_estimate(x_dc, sr)
        if (periodicity is None or voiced is None or voiced is False)
        else periodicity
    )
    eff_periodicity = periodicity if periodicity is not None else ac_peak

    snr_est_db = (
        float(rms_dbfs - float(noise_floor_dbfs))
        if noise_floor_dbfs is not None and np.isfinite(noise_floor_dbfs)
        else None
    )

    cpp_db = compute_cpp(spectrum, sr)
    sibilant_ratio = None
    if sr >= 10000.0:
        mid_mask = (freqs >= 300.0) & (freqs <= 3500.0)
        hi_mask = (freqs > 3500.0) & (freqs <= sr * 0.475)
        if np.any(mid_mask) and np.any(hi_mask):
            e_mid = float(np.sum(spectrum[mid_mask] ** 2))
            e_hi = float(np.sum(spectrum[hi_mask] ** 2))
            sibilant_ratio = float(e_hi / max(e_mid, 1e-24))

    rejection_reason = None
    if mode == BRIGHTNESS_MODE_VOICED:
        is_periodic = (ac_peak >= 0.45) or (
            voiced is True and (periodicity is None or periodicity >= 0.40)
        )
        if zcr > 0.20:
            rejection_reason = "High zero-crossing rate (unvoiced/noise)"
        elif band_flatness >= 0.45:
            rejection_reason = "Noise-like spectrum (high flatness)"
        elif not is_periodic:
            rejection_reason = "Unvoiced or weak periodicity"
        elif sibilant_ratio is not None and (
            sibilant_ratio >= 0.35
            or (sibilant_ratio >= 0.20 and eff_periodicity < 0.72)
        ):
            rejection_reason = "Sibilant or high-frequency frication noise"
        elif eff_periodicity < 0.65 and cpp_db is not None and cpp_db < 0.85:
            rejection_reason = "Weak vocal periodicity / fricative noise"
        elif (
            hnr_db is not None
            and np.isfinite(hnr_db)
            and float(hnr_db) < 2.0
            and sibilant_ratio is not None
            and sibilant_ratio >= 0.15
        ):
            rejection_reason = "Sibilant or noisy voiced consonant"
        elif snr_est_db is not None and snr_est_db < 6.0:
            rejection_reason = "Low SNR near background noise floor"
    else:
        if speech_active is False:
            rejection_reason = "Inactive / non-speech frame"
        elif speech_active is None and ac_peak < 0.35 and full_flatness >= 0.45:
            rejection_reason = "Broadband noise"
        elif snr_est_db is not None and snr_est_db < 4.0:
            rejection_reason = "Low SNR near background noise floor"

    if rejection_reason is not None:
        res = _invalid_brightness_result(
            mode, fmin, effective_fmax, rejection_reason,
            clipped=clipped, rms=rms, rms_dbfs=rms_dbfs, zcr=zcr,
            periodicity=eff_periodicity,
        )
        res["spectral_flatness"] = band_flatness
        res["snr_est_db"] = snr_est_db
        res["sibilant_energy_ratio"] = sibilant_ratio
        res["cpp_db"] = cpp_db
        return res

    centroid_hz = float(np.sum(band_freqs * band_mag) / total_mag)

    # Supporting diagnostic 1: High-to-low spectral energy ratio (1500 Hz split)
    split_hz = min(1500.0, (fmin + effective_fmax) * 0.5)
    low_mask = band_freqs < split_hz
    high_mask = band_freqs >= split_hz
    high_low_ratio_db = None
    if np.any(low_mask) and np.any(high_mask):
        low_e = float(np.sum(band_power[low_mask]))
        high_e = float(np.sum(band_power[high_mask]))
        high_low_ratio_db = float(10.0 * np.log10((high_e + 1e-24) / (low_e + 1e-24)))

    # Supporting diagnostic 2: Spectral slope (dB/kHz) over active band
    spectral_slope_db_per_khz = None
    if band_freqs.size >= 4:
        peak_mag = float(np.max(band_mag))
        log_mag = 20.0 * np.log10(np.maximum(band_mag, peak_mag * 1e-4))
        slope, _ = np.polyfit(band_freqs / 1000.0, log_mag, 1)
        if np.isfinite(slope):
            spectral_slope_db_per_khz = float(slope)

    # Supporting diagnostic 3: Relative high-frequency harmonic energy (>= 1500 Hz)
    high_freq_harmonic_ratio = None
    pitch_val = _finite_or_none(pitch_hz)
    if pitch_val is not None and pitch_val > 0.0:
        bin_hz = sr / float(x_dc.size)
        radius_hz = max(bin_hz, 0.08 * pitch_val)
        harm_freqs = []
        harm_mags = []
        k = 1
        while k * pitch_val <= effective_fmax:
            hf = k * pitch_val
            if hf >= fmin:
                h_mask = (band_freqs >= hf - radius_hz) & (band_freqs <= hf + radius_hz)
                if np.any(h_mask):
                    harm_freqs.append(hf)
                    harm_mags.append(float(np.max(band_mag[h_mask])))
            k += 1
        if harm_mags:
            total_h = float(np.sum(harm_mags))
            if total_h > 1e-12:
                hi_h = float(sum(m for f_h, m in zip(harm_freqs, harm_mags) if f_h >= 1500.0))
                high_freq_harmonic_ratio = float(np.clip(hi_h / total_h, 0.0, 1.0))

    # Supporting diagnostic 4: Formant context (optional, never required)
    formant_context = {"f1_hz": None, "f2_hz": None, "f3_hz": None}
    if formant_profile is not None and len(formant_profile) >= 5:
        formant_context = {
            "f1_hz": _finite_or_none(formant_profile[0]),
            "f2_hz": _finite_or_none(formant_profile[2]),
            "f3_hz": _finite_or_none(formant_profile[4]),
        }

    # Heuristic measurement quality (0..1, not a probability)
    level_score = clamp01((rms_dbfs + 55.0) / 30.0)
    tonality_score = clamp01(1.0 - band_flatness / 0.6)
    quality = level_score * (0.45 + 0.55 * tonality_score)
    if mode == BRIGHTNESS_MODE_VOICED:
        quality *= clamp01(eff_periodicity)
    if snr_est_db is not None:
        quality *= clamp01((snr_est_db - 2.0) / 18.0)
    quality = clamp01(quality)
    if quality >= 0.7:
        quality_label = "Good"
    elif quality >= 0.4:
        quality_label = "Fair"
    else:
        quality_label = "Poor"

    return {
        "centroid_hz": centroid_hz,
        "valid": True,
        "quality": float(quality),
        "quality_label": quality_label,
        "rejection_reason": None,
        "clipped": False,
        "rms": rms,
        "rms_dbfs": rms_dbfs,
        "zcr": zcr,
        "spectral_flatness": band_flatness,
        "periodicity": eff_periodicity,
        "snr_est_db": snr_est_db,
        "sibilant_energy_ratio": sibilant_ratio,
        "cpp_db": cpp_db,
        "high_low_ratio_db": high_low_ratio_db,
        "spectral_slope_db_per_khz": spectral_slope_db_per_khz,
        "high_freq_harmonic_ratio": high_freq_harmonic_ratio,
        "formant_context": formant_context,
        "band_hz": [fmin, effective_fmax],
        "mode": mode,
    }


def compute_relative_brightness(current_centroid_hz, reference_centroid_hz):
    """Return consistent percentage_change = 100 * (current / reference - 1) and delta_hz."""
    cur = _finite_or_none(current_centroid_hz)
    ref = _finite_or_none(reference_centroid_hz)
    if cur is None or ref is None or cur <= 0.0 or ref <= 0.0:
        return {"relative_pct": None, "delta_hz": None}
    return {
        "relative_pct": float(100.0 * (cur / ref - 1.0)),
        "delta_hz": float(cur - ref),
    }


def check_pitch_comparability(
    current_f0_hz,
    reference_f0_hz,
    fmin_hz=DEFAULT_BRIGHTNESS_MIN_HZ,
    max_semitones=7.0,
):
    """Assess whether F0 changed enough to shift harmonic sampling within the centroid band."""
    cur = _finite_or_none(current_f0_hz)
    ref = _finite_or_none(reference_f0_hz)
    if cur is None or ref is None or cur <= 0.0 or ref <= 0.0:
        return {
            "comparable": True,
            "status": "f0_unavailable",
            "pitch_shift_st": None,
            "crossed_band_edge": False,
            "warning": None,
        }
    shift_st = float(12.0 * np.log2(cur / ref))
    crossed_edge = bool((cur < float(fmin_hz)) != (ref < float(fmin_hz)))
    if abs(shift_st) > float(max_semitones) or crossed_edge:
        reasons = []
        if abs(shift_st) > float(max_semitones):
            reasons.append(f"F0 shifted {shift_st:+.1f} st vs reference")
        if crossed_edge:
            reasons.append(f"F0 crossed {int(round(fmin_hz))} Hz band boundary")
        return {
            "comparable": False,
            "status": "caution_pitch_shift",
            "pitch_shift_st": shift_st,
            "crossed_band_edge": crossed_edge,
            "warning": "; ".join(reasons) + " (harmonic sampling may shift centroid)",
        }
    return {
        "comparable": True,
        "status": "comparable",
        "pitch_shift_st": shift_st,
        "crossed_band_edge": False,
        "warning": None,
    }


def _entry_brightness_centroid(entry, analysis_mode=BRIGHTNESS_MODE_VOICED):
    """Extract the mode-appropriate baseline centroid without mixing voiced and whole-speech."""
    if not isinstance(entry, dict):
        return None
    if analysis_mode == BRIGHTNESS_MODE_WHOLE_SPEECH:
        return _finite_or_none(entry.get("brightness_whole_speech_median_hz"))
    val = _finite_or_none(entry.get("brightness_voiced_median_hz"))
    if val is not None:
        return val
    return _finite_or_none(entry.get("centroid"))


def blend_vowel_baselines(
    f1_hz,
    f2_hz,
    baselines,
    analysis_mode=BRIGHTNESS_MODE_VOICED,
    power=2.0,
    max_distance=0.75,
):
    """Smoothly blend calibrated /a/, /i/, /u/ baselines by inverse distance in F1/F2 space."""
    f1 = _finite_or_none(f1_hz)
    f2 = _finite_or_none(f2_hz)
    if f1 is None or f2 is None or f1 <= 0.0 or f2 <= 0.0 or not isinstance(baselines, dict):
        return None

    candidates = []
    for key, tag in (("vowel_a", "/a/"), ("vowel_i", "/i/"), ("vowel_u", "/u/")):
        entry = baselines.get(key)
        if not isinstance(entry, dict):
            continue
        ref_f1 = _finite_or_none(entry.get("f1"))
        ref_f2 = _finite_or_none(entry.get("f2"))
        ref_hz = _entry_brightness_centroid(entry, analysis_mode)
        if (
            ref_f1 is None
            or ref_f2 is None
            or ref_f1 <= 0.0
            or ref_f2 <= 0.0
            or ref_hz is None
            or ref_hz <= 0.0
        ):
            continue
        distance = float(
            np.hypot(
                (f1 - ref_f1) / max(ref_f1, 150.0),
                (f2 - ref_f2) / max(ref_f2, 500.0),
            )
            / np.sqrt(2.0)
        )
        candidates.append((distance, key, tag, entry, float(ref_hz)))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])
    min_dist = candidates[0][0]
    if min_dist > float(max_distance):
        return None

    if min_dist <= 1e-4:
        raw_weights = [1.0 if idx == 0 else 0.0 for idx in range(len(candidates))]
    else:
        raw_weights = [
            1.0 / ((dist + 0.03) ** float(power))
            for dist, _, _, _, _ in candidates
        ]
    weight_sum = float(sum(raw_weights))
    if weight_sum <= 0.0:
        return None

    norm_weights = [w / weight_sum for w in raw_weights]
    blended_hz = sum(
        w * ref_hz for w, (_, _, _, _, ref_hz) in zip(norm_weights, candidates)
    )

    def _blend_optional(field):
        num = 0.0
        den = 0.0
        for w, (_, _, _, entry, _) in zip(norm_weights, candidates):
            val = _finite_or_none(entry.get(field))
            if val is not None:
                num += w * val
                den += w
        return float(num / den) if den > 0.0 else None

    blended_entry = {
        "centroid": float(blended_hz),
        "pitch": _blend_optional("pitch"),
        "weight": _blend_optional("weight"),
        "h1_h2_star": _blend_optional("h1_h2_star"),
    }
    if analysis_mode == BRIGHTNESS_MODE_WHOLE_SPEECH:
        blended_entry["brightness_whole_speech_median_hz"] = float(blended_hz)
    else:
        blended_entry["brightness_voiced_median_hz"] = float(blended_hz)

    weighted_rows = sorted(
        [
            (w, key, tag)
            for w, (_, key, tag, _, _) in zip(norm_weights, candidates)
        ],
        key=lambda item: item[0],
        reverse=True,
    )
    weights_dict = {tag: float(w) for w, _, tag in weighted_rows}
    dom_w, dom_key, dom_tag = weighted_rows[0]
    if dom_w >= 0.75 or len(weighted_rows) == 1:
        tag = dom_tag
        key = dom_key
        status = "matched"
    else:
        second_tag = weighted_rows[1][2]
        tag = f"{dom_tag}–{second_tag}"
        key = "vowel_blend"
        status = "blended"

    return {
        "entry": blended_entry,
        "tag": tag,
        "key": key,
        "reference_hz": float(blended_hz),
        "status": status,
        "weights": weights_dict,
        "min_distance": float(min_dist),
    }


def resolve_brightness_reference(
    mode_name,
    baselines,
    f1_hz=np.nan,
    f2_hz=np.nan,
    formant_valid=True,
    analysis_mode=BRIGHTNESS_MODE_VOICED,
    blend_vowels=True,
    fallback_to_speaking=True,
):
    """Resolve calibrated reference smoothly across calibrated vowels or explicit baselines."""
    baselines = baselines if isinstance(baselines, dict) else {}
    tag_map = {
        "vowel_a": "/a/",
        "vowel_i": "/i/",
        "vowel_u": "/u/",
        "speaking": "spk",
    }
    explicit_map = {
        "Ref: Speaking": "speaking",
        "Ref: /a/ (ah)": "vowel_a",
        "Ref: /i/ (ee)": "vowel_i",
        "Ref: /u/ (oo)": "vowel_u",
    }
    label_to_key = {"/a/": "vowel_a", "/i/": "vowel_i", "/u/": "vowel_u"}

    if not baselines:
        return {
            "entry": None,
            "tag": None,
            "key": None,
            "reference_hz": None,
            "status": "uncalibrated",
            "classification": None,
        }

    if mode_name in explicit_map:
        key = explicit_map[mode_name]
        entry = baselines.get(key)
        ref_hz = _entry_brightness_centroid(entry, analysis_mode)
        if not isinstance(entry, dict) or ref_hz is None or ref_hz <= 0:
            return {
                "entry": None,
                "tag": None,
                "key": key,
                "reference_hz": None,
                "status": "missing_reference",
                "classification": None,
            }
        return {
            "entry": entry,
            "tag": tag_map[key],
            "key": key,
            "reference_hz": ref_hz,
            "status": "matched",
            "classification": None,
        }

    # Auto (Vowel-Aware) mode: smoothly blend calibrated vowels by inverse F1/F2 distance
    # when formants are valid; fall back cleanly to Speaking when formants are uncertain.
    f1 = _finite_or_none(f1_hz)
    f2 = _finite_or_none(f2_hz)
    has_formants = bool(formant_valid and f1 is not None and f2 is not None and f1 > 0 and f2 > 0)
    classification = (
        classify_vowel_reference(f1, f2, baselines)
        if has_formants
        else {"label": None, "reliability": 0.0, "reason": "Formants unavailable"}
    )

    if has_formants and blend_vowels:
        blended = blend_vowel_baselines(f1, f2, baselines, analysis_mode=analysis_mode)
        if blended is not None:
            blended["classification"] = classification
            return blended
    elif has_formants:
        label = classification.get("label")
        reliability = float(classification.get("reliability") or 0.0)
        key = label_to_key.get(label) if label and reliability >= 0.35 else None
        if key is not None:
            entry = baselines.get(key)
            ref_hz = _entry_brightness_centroid(entry, analysis_mode)
            if isinstance(entry, dict) and ref_hz is not None and ref_hz > 0:
                return {
                    "entry": entry,
                    "tag": tag_map[key],
                    "key": key,
                    "reference_hz": ref_hz,
                    "status": "matched",
                    "classification": classification,
                }

    if fallback_to_speaking:
        spk_entry = baselines.get("speaking")
        spk_hz = _entry_brightness_centroid(spk_entry, analysis_mode)
        if isinstance(spk_entry, dict) and spk_hz is not None and spk_hz > 0:
            return {
                "entry": spk_entry,
                "tag": "spk (fallback)",
                "key": "speaking",
                "reference_hz": spk_hz,
                "status": "speaking_fallback",
                "weights": {},
                "classification": classification,
            }

    return {
        "entry": None,
        "tag": None,
        "key": None,
        "reference_hz": None,
        "status": "unknown_vowel",
        "classification": classification,
    }


def compute_delta_f(f1_hz, f2_hz, f3_hz):
    """Compute formant-spacing resonance estimate ΔF from strictly validated F1, F2, F3."""
    f1 = _finite_or_none(f1_hz)
    f2 = _finite_or_none(f2_hz)
    f3 = _finite_or_none(f3_hz)
    if f1 is None or f2 is None or f3 is None:
        return None
    if not (150.0 <= f1 <= 1150.0 and 550.0 <= f2 <= 3200.0 and 1600.0 <= f3 <= 4000.0):
        return None
    if (f2 - f1) < 150.0 or (f3 - f2) < 250.0:
        return None
    return float((0.5 * f1 + 1.5 * f2 + 2.5 * f3) / 8.75)


def entry_delta_f(entry):
    """Extract ΔF from a baseline entry, deriving from F1/F2/F3 for older baselines."""
    if not isinstance(entry, dict):
        return None
    stored = _finite_or_none(entry.get("delta_f"))
    if stored is not None and stored > 0.0:
        return float(stored)
    return compute_delta_f(entry.get("f1"), entry.get("f2"), entry.get("f3"))


def compute_resonance_shift_pct(live_delta_f, ref_delta_f):
    """Return percentage shift ((live_delta_f - ref_delta_f) / ref_delta_f) * 100."""
    live = _finite_or_none(live_delta_f)
    ref = _finite_or_none(ref_delta_f)
    if live is None or ref is None or live <= 0.0 or ref <= 0.0:
        return None
    return float(((live - ref) / ref) * 100.0)


def blend_vowel_delta_f(
    f1_hz,
    f2_hz,
    baselines,
    f3_hz=np.nan,
    power=2.0,
    max_log_distance=1.5,
):
    """Blend calibrated /a/, /i/, /u/ ΔF baselines via scale-invariant log(F2/F1) distance."""
    f1 = _finite_or_none(f1_hz)
    f2 = _finite_or_none(f2_hz)
    f3 = _finite_or_none(f3_hz)
    if f1 is None or f2 is None or f1 <= 0.0 or f2 <= 0.0 or not isinstance(baselines, dict):
        return None

    candidates = []
    for key, tag in (("vowel_a", "/a/"), ("vowel_i", "/i/"), ("vowel_u", "/u/")):
        entry = baselines.get(key)
        if not isinstance(entry, dict):
            continue
        ref_f1 = _finite_or_none(entry.get("f1"))
        ref_f2 = _finite_or_none(entry.get("f2"))
        ref_f3 = _finite_or_none(entry.get("f3"))
        ref_df = entry_delta_f(entry)
        if (
            ref_f1 is None
            or ref_f2 is None
            or ref_f1 <= 0.0
            or ref_f2 <= 0.0
            or ref_df is None
            or ref_df <= 0.0
        ):
            continue
        d_f21 = float(np.log(f2 / f1) - np.log(ref_f2 / ref_f1))
        if f3 is not None and f3 > 0.0 and ref_f3 is not None and ref_f3 > 0.0:
            d_f31 = float(np.log(f3 / f1) - np.log(ref_f3 / ref_f1))
            distance = float(np.hypot(d_f21, 0.5 * d_f31))
        else:
            distance = abs(d_f21)
        candidates.append((distance, key, tag, entry, float(ref_df)))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])
    min_dist = candidates[0][0]
    if min_dist > float(max_log_distance):
        return None

    if min_dist <= 1e-4:
        raw_weights = [1.0 if idx == 0 else 0.0 for idx in range(len(candidates))]
    else:
        raw_weights = [
            1.0 / ((dist + 0.05) ** float(power))
            for dist, _, _, _, _ in candidates
        ]
    weight_sum = float(sum(raw_weights))
    if weight_sum <= 0.0:
        return None

    norm_weights = [w / weight_sum for w in raw_weights]
    blended_df = sum(
        w * ref_df for w, (_, _, _, _, ref_df) in zip(norm_weights, candidates)
    )

    def _blend_optional(field):
        num = 0.0
        den = 0.0
        for w, (_, _, _, entry, _) in zip(norm_weights, candidates):
            val = _finite_or_none(entry.get(field))
            if val is not None:
                num += w * val
                den += w
        return float(num / den) if den > 0.0 else None

    blended_entry = {
        "delta_f": float(blended_df),
        "pitch": _blend_optional("pitch"),
        "weight": _blend_optional("weight"),
        "h1_h2_star": _blend_optional("h1_h2_star"),
    }

    weighted_rows = sorted(
        [
            (w, key, tag)
            for w, (_, key, tag, _, _) in zip(norm_weights, candidates)
        ],
        key=lambda item: item[0],
        reverse=True,
    )
    weights_dict = {tag: float(w) for w, _, tag in weighted_rows}
    dom_w, dom_key, dom_tag = weighted_rows[0]
    if dom_w >= 0.75 or len(weighted_rows) == 1:
        tag = dom_tag
        key = dom_key
        status = "matched"
    else:
        second_tag = weighted_rows[1][2]
        tag = f"{dom_tag}–{second_tag}"
        key = "vowel_blend"
        status = "blended"

    return {
        "entry": blended_entry,
        "tag": tag,
        "key": key,
        "reference_hz": float(blended_df),
        "status": status,
        "weights": weights_dict,
        "min_distance": float(min_dist),
    }


def resolve_resonance_reference(
    mode_name,
    baselines,
    f1_hz=np.nan,
    f2_hz=np.nan,
    f3_hz=np.nan,
    formant_valid=True,
    fallback_to_speaking=True,
):
    """Resolve calibrated ΔF resonance reference using scale-invariant vowel blending."""
    baselines = baselines if isinstance(baselines, dict) else {}
    tag_map = {
        "vowel_a": "/a/",
        "vowel_i": "/i/",
        "vowel_u": "/u/",
        "speaking": "spk",
    }
    explicit_map = {
        "Ref: Speaking": "speaking",
        "Ref: /a/ (ah)": "vowel_a",
        "Ref: /i/ (ee)": "vowel_i",
        "Ref: /u/ (oo)": "vowel_u",
    }

    if not baselines:
        return {
            "entry": None,
            "tag": None,
            "key": None,
            "reference_hz": None,
            "status": "uncalibrated",
        }

    if mode_name in explicit_map:
        key = explicit_map[mode_name]
        entry = baselines.get(key)
        ref_df = entry_delta_f(entry)
        if not isinstance(entry, dict) or ref_df is None or ref_df <= 0.0:
            return {
                "entry": None,
                "tag": None,
                "key": key,
                "reference_hz": None,
                "status": "missing_reference",
            }
        return {
            "entry": entry,
            "tag": tag_map[key],
            "key": key,
            "reference_hz": ref_df,
            "status": "matched",
        }

    f1 = _finite_or_none(f1_hz)
    f2 = _finite_or_none(f2_hz)
    f3 = _finite_or_none(f3_hz)
    has_formants = bool(formant_valid and f1 is not None and f2 is not None and f1 > 0.0 and f2 > 0.0)
    if has_formants:
        blended = blend_vowel_delta_f(f1, f2, baselines, f3_hz=f3)
        if blended is not None:
            return blended

    if fallback_to_speaking:
        spk_entry = baselines.get("speaking")
        spk_df = entry_delta_f(spk_entry)
        if isinstance(spk_entry, dict) and spk_df is not None and spk_df > 0.0:
            return {
                "entry": spk_entry,
                "tag": "spk (fallback)",
                "key": "speaking",
                "reference_hz": spk_df,
                "status": "speaking_fallback",
                "weights": {},
            }

    return {
        "entry": None,
        "tag": None,
        "key": None,
        "reference_hz": None,
        "status": "unknown_vowel",
    }


def check_vowel_nucleus(
    voiced,
    zcr=None,
    sibilant_ratio=None,
    hnr_db=None,
    cpp_db=None,
    delta_f_hz=None,
    prev_delta_f_hz=None,
    max_zcr=0.12,
    max_sibilant_ratio=0.30,
    min_hnr_db=7.0,
    min_cpp_db=0.45,
    max_delta_f_jump_pct=25.0,
):
    """Gate frames to clean voiced vowel nuclei before updating resonance/brightness."""
    if not voiced:
        return False, "Unvoiced / below noise gate"
    zcr_val = _finite_or_none(zcr)
    if zcr_val is not None and zcr_val > float(max_zcr):
        return False, "High ZCR (consonant/fricative)"
    sib_val = _finite_or_none(sibilant_ratio)
    if sib_val is not None and sib_val > float(max_sibilant_ratio):
        return False, "Sibilant / high-frequency noise"
    hnr_val = _finite_or_none(hnr_db)
    if hnr_val is not None and hnr_val < float(min_hnr_db):
        return False, "Low HNR (weak periodicity)"
    cpp_val = _finite_or_none(cpp_db)
    if cpp_val is not None and cpp_val < float(min_cpp_db):
        return False, "Low CPP (weak periodicity)"
    cur_df = _finite_or_none(delta_f_hz)
    prev_df = _finite_or_none(prev_delta_f_hz)
    if cur_df is not None and prev_df is not None and prev_df > 0.0:
        jump_pct = abs(cur_df - prev_df) / prev_df * 100.0
        if jump_pct > float(max_delta_f_jump_pct):
            return False, "Single-frame formant jump (>25%)"
    return True, None


class ResonanceSmoother:
    """Rolling median + EMA smoother with consonant/pause hold and formant-jump guard."""

    def __init__(
        self,
        median_window=5,
        ema_alpha=0.30,
        max_jump_pct=25.0,
        hold_max_ticks=4,
    ):
        self.median_window = max(1, int(median_window))
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self.max_jump_pct = float(max_jump_pct)
        self.hold_max_ticks = max(0, int(hold_max_ticks))
        self._hz_buf = deque(maxlen=self.median_window)
        self._pct_buf = deque(maxlen=self.median_window)
        self._ema_hz = None
        self._ema_pct = None
        self.last_delta_f = None
        self._pending_delta_f = None
        self._miss_ticks = 0

    def reset(self):
        self._hz_buf.clear()
        self._pct_buf.clear()
        self._ema_hz = None
        self._ema_pct = None
        self.last_delta_f = None
        self._pending_delta_f = None
        self._miss_ticks = 0

    def set_median_window(self, window_size):
        win = max(1, int(window_size))
        self.median_window = win
        self._hz_buf = deque(self._hz_buf, maxlen=win)
        self._pct_buf = deque(self._pct_buf, maxlen=win)

    def is_delta_f_spike(self, delta_f_hz):
        cur = _finite_or_none(delta_f_hz)
        if cur is None or cur <= 0.0:
            return True
        if self.last_delta_f is None or self.last_delta_f <= 0.0:
            return False
        jump_pct = abs(cur - self.last_delta_f) / self.last_delta_f * 100.0
        if jump_pct <= self.max_jump_pct:
            self._pending_delta_f = None
            return False
        if self._pending_delta_f is not None and self._pending_delta_f > 0.0:
            confirm_pct = abs(cur - self._pending_delta_f) / self._pending_delta_f * 100.0
            if confirm_pct <= 12.0:
                self._pending_delta_f = None
                return False
        self._pending_delta_f = float(cur)
        return True

    def push_valid(self, raw_hz, shift_pct=None, delta_f_hz=None):
        self._miss_ticks = 0
        self._pending_delta_f = None
        df = _finite_or_none(delta_f_hz)
        if df is not None and df > 0.0:
            self.last_delta_f = float(df)

        hz_val = _finite_or_none(raw_hz)
        if hz_val is not None and hz_val > 0.0:
            self._hz_buf.append(float(hz_val))
            med_hz = float(np.median(self._hz_buf))
            if self._ema_hz is None:
                self._ema_hz = med_hz
            else:
                self._ema_hz = self.ema_alpha * med_hz + (1.0 - self.ema_alpha) * self._ema_hz

        pct_val = _finite_or_none(shift_pct)
        if pct_val is not None:
            self._pct_buf.append(float(pct_val))
            med_pct = float(np.median(self._pct_buf))
            if self._ema_pct is None:
                self._ema_pct = med_pct
            else:
                self._ema_pct = self.ema_alpha * med_pct + (1.0 - self.ema_alpha) * self._ema_pct

        return self._ema_hz, self._ema_pct

    def on_non_vowel(self, is_silence=False):
        self._miss_ticks += 1
        if (
            self._miss_ticks <= self.hold_max_ticks
            and self._ema_hz is not None
            and self._ema_pct is not None
        ):
            return {
                "held": True,
                "active": True,
                "hz": float(self._ema_hz),
                "pct": float(self._ema_pct),
            }
        if is_silence:
            self.reset()
        return {
            "held": False,
            "active": False,
            "hz": None,
            "pct": None,
        }


def check_baseline_compatibility(
    baselines,
    current_device_name=None,
    current_sample_rate=None,
    current_config=None,
):
    """Warn if calibrated references used a different mic, sample rate, or brightness config."""
    if not isinstance(baselines, dict) or not baselines:
        return {"compatible": True, "warnings": [], "legacy_baseline": False}

    warnings = []
    legacy_baseline = False
    cur_cfg = current_config or {}
    cur_fmin = _finite_or_none(cur_cfg.get("fmin_hz"))
    cur_fmax = _finite_or_none(cur_cfg.get("fmax_hz"))
    cur_method = cur_cfg.get("methodology_version")

    seen_warnings = set()
    for key, entry in baselines.items():
        if not isinstance(entry, dict):
            continue
        dev = entry.get("device_metadata") or {}
        proc = entry.get("processing_config") or {}
        if not proc:
            legacy_baseline = True
            msg = "Calibration predates brightness v2 metadata; recalibrate for exact band & mode baselines"
            if msg not in seen_warnings:
                seen_warnings.add(msg)
                warnings.append(msg)
            continue
        base_dev_name = dev.get("input_device_name")
        if (
            current_device_name
            and base_dev_name
            and str(base_dev_name) != str(current_device_name)
        ):
            msg = f"Microphone changed since calibration ({base_dev_name} → {current_device_name})"
            if msg not in seen_warnings:
                seen_warnings.add(msg)
                warnings.append(msg)
        base_sr = proc.get("sample_rate") or dev.get("sample_rate")
        if (
            current_sample_rate
            and base_sr
            and int(base_sr) != int(current_sample_rate)
        ):
            msg = f"Sample rate changed since calibration ({base_sr} → {current_sample_rate} Hz)"
            if msg not in seen_warnings:
                seen_warnings.add(msg)
                warnings.append(msg)
        base_fmin = _finite_or_none(proc.get("fmin_hz"))
        base_fmax = _finite_or_none(proc.get("fmax_hz"))
        if (
            cur_fmin is not None
            and cur_fmax is not None
            and base_fmin is not None
            and base_fmax is not None
            and (abs(base_fmin - cur_fmin) > 1.0 or abs(base_fmax - cur_fmax) > 1.0)
        ):
            msg = (
                f"Brightness frequency band changed ({base_fmin:.0f}–{base_fmax:.0f} Hz → "
                f"{cur_fmin:.0f}–{cur_fmax:.0f} Hz); recalibration recommended"
            )
            if msg not in seen_warnings:
                seen_warnings.add(msg)
                warnings.append(msg)
        if cur_method and proc.get("methodology_version") and proc.get("methodology_version") != cur_method:
            msg = "Calibration methodology version differs; recalibration recommended"
            if msg not in seen_warnings:
                seen_warnings.add(msg)
                warnings.append(msg)

    return {
        "compatible": len(warnings) == 0,
        "warnings": warnings,
        "legacy_baseline": legacy_baseline,
    }


def trimmed_brightness_smooth(values, trim_fraction=0.2):
    """Return a trimmed mean (falling back to median for small buffers) over finite values."""
    vals = sorted(
        numeric for numeric in (_finite_or_none(v) for v in values)
        if numeric is not None
    )
    if not vals:
        return None
    if len(vals) <= 2:
        return float(np.median(vals))
    k = max(1, int(np.floor(len(vals) * float(trim_fraction))))
    if 2 * k >= len(vals):
        return float(np.median(vals))
    return float(np.mean(vals[k:-k]))


def rolling_brightness_stats(values, window_size=7, max_gap_frames=2):
    """Causal rolling trimmed/median smoother over finite values without filling invalid gaps."""
    arr = np.asarray([
        np.nan if _finite_or_none(v) is None else float(v)
        for v in values
    ], dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    win = max(1, int(window_size))
    buf = []
    gap_count = 0
    for idx, val in enumerate(arr):
        if not np.isfinite(val):
            gap_count += 1
            if gap_count > int(max_gap_frames):
                buf.clear()
            continue
        gap_count = 0
        buf.append(float(val))
        if len(buf) > win:
            buf.pop(0)
        smoothed = trimmed_brightness_smooth(buf)
        if smoothed is not None:
            out[idx] = smoothed
    return out


def extract_calibration_brightness_baseline(
    samples,
    sample_rate,
    step_key,
    settings,
    device_info=None,
    formant_ceiling_override=None,
):
    """Extract robust calibration brightness and voice baseline from a recorded step clip."""
    signal = np.asarray(samples).reshape(-1)
    if np.issubdtype(signal.dtype, np.integer):
        y = signal.astype(np.float64) / 32768.0
    else:
        y = signal.astype(np.float64)

    sr = int(sample_rate)
    frame_ms = float(settings.get("analysis_frame_ms", 46))
    hop_ms = float(settings.get("analysis_hop_ms", 12))
    frame_len = max(512, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(128, int(round(sr * hop_ms / 1000.0)))
    fmin_hz = float(settings.get("brightness_min_hz", DEFAULT_BRIGHTNESS_MIN_HZ))
    fmax_hz = float(settings.get("brightness_max_hz", DEFAULT_BRIGHTNESS_MAX_HZ))
    noise_gate = float(settings.get("noise_gate_threshold", 0.012))
    p_min = float(settings.get("pitch_min", 65.0))
    p_max = float(settings.get("pitch_max", 450.0))
    min_pitch_quality = float(settings.get("minimum_pitch_reliability", 0.35))
    min_formant_quality = float(settings.get("minimum_formant_reliability", 0.35))
    capture_formants = step_key != "speaking"

    if sr <= 0 or y.size < frame_len:
        return {
            "valid": False,
            "quality_status": "retry_recommended",
            "warnings": ["Recording is too short for calibration analysis."],
        }

    override_val = _finite_or_none(formant_ceiling_override)
    manual_ceiling = override_val is not None and override_val > 0.0
    initial_ceiling = (
        float(override_val)
        if manual_ceiling
        else float(settings.get("formant_ceiling", 5500.0))
    )
    effective_ceiling = initial_ceiling

    def _run_analysis(ceiling_hz):
        return analyze_speech(
            y.astype(np.float32),
            sr,
            pitch_min=p_min,
            pitch_max=p_max,
            formant_ceiling=float(ceiling_hz),
            frame_length=frame_len,
            hop_length=hop_len,
            smoothing_frames=int(settings.get("formant_smoothing_frames", 3)),
            minimum_formant_reliability=min_formant_quality,
            speech_rms_threshold=noise_gate,
            formant_time_step=float(settings.get("formant_time_step_ms", 20)) / 1000.0,
            formant_window_length=float(settings.get("formant_window_ms", 25)) / 1000.0,
            formant_pre_emphasis=float(settings.get("formant_pre_emphasis_hz", 50)),
            formant_count=int(settings.get("formant_count", 5)),
        )

    track_data = _run_analysis(effective_ceiling)
    if not manual_ceiling:
        voiced_pitches_est = [
            float(p)
            for p, v in zip(track_data.get("pitch_hz", []), track_data.get("voiced", []))
            if v and p is not None and np.isfinite(p) and p > 0
        ]
        if voiced_pitches_est:
            med_pitch_est = float(np.median(voiced_pitches_est))
            pitch_aware_ceiling = recommended_formant_ceiling(
                med_pitch_est, default_ceiling=initial_ceiling
            )
            if abs(pitch_aware_ceiling - initial_ceiling) >= 1.0:
                effective_ceiling = pitch_aware_ceiling
                track_data = _run_analysis(effective_ceiling)

    times = track_data.get("times_s", [])
    n_frames = len(times)
    noise_floor_dbfs = track_data.get("noise_floor_dbfs")

    voiced_results = []
    whole_results = []
    pitches = []
    weights = []
    h1_h2_stars = []
    f1s = []
    f2s = []
    f3s = []
    delta_fs = []
    clipped_frames = 0
    active_frames = 0

    for i in range(n_frames):
        start = i * hop_len
        frame = y[start:start + frame_len]
        if frame.size < frame_len:
            break
        pitch = _finite_or_none(track_data["pitch_hz"][i])
        hnr_db = _finite_or_none(track_data["hnr_db"][i])
        voiced_flag = bool(track_data["voiced"][i])
        active_flag = bool(track_data["speech_active"][i])
        if active_flag:
            active_frames += 1

        f1 = _finite_or_none(track_data["raw"]["f1"][i])
        f2 = _finite_or_none(track_data["raw"]["f2"][i])
        f3 = _finite_or_none(track_data["raw"]["f3"][i])
        b1 = _finite_or_none(track_data["bandwidth_hz"]["f1"][i])
        b2 = _finite_or_none(track_data["bandwidth_hz"]["f2"][i])
        b3 = _finite_or_none(track_data["bandwidth_hz"]["f3"][i])
        formant_profile = (
            f1 if f1 is not None else np.nan,
            b1 if b1 is not None else np.nan,
            f2 if f2 is not None else np.nan,
            b2 if b2 is not None else np.nan,
            f3 if f3 is not None else np.nan,
            b3 if b3 is not None else np.nan,
        )

        vb = compute_frame_brightness(
            frame, sr, fmin_hz=fmin_hz, fmax_hz=fmax_hz, noise_gate_rms=noise_gate,
            pitch_hz=pitch, hnr_db=hnr_db, voiced=voiced_flag, speech_active=active_flag,
            mode=BRIGHTNESS_MODE_VOICED, noise_floor_dbfs=noise_floor_dbfs,
            formant_profile=formant_profile,
        )
        wb = compute_frame_brightness(
            frame, sr, fmin_hz=fmin_hz, fmax_hz=fmax_hz, noise_gate_rms=noise_gate,
            pitch_hz=pitch, hnr_db=hnr_db, voiced=voiced_flag, speech_active=active_flag,
            mode=BRIGHTNESS_MODE_WHOLE_SPEECH, noise_floor_dbfs=noise_floor_dbfs,
            formant_profile=formant_profile,
        )
        if vb["clipped"]:
            clipped_frames += 1
        voiced_results.append(vb)
        whole_results.append(wb)

        loudness = _finite_or_none(track_data["loudness_dbfs"][i])
        periodicity = periodicity_from_hnr(hnr_db) if hnr_db is not None else vb["periodicity"]
        p_rel = 0.0
        if pitch is not None:
            p_rel, _ = pitch_reliability(
                pitch, periodicity=periodicity, rms_dbfs=loudness, pitch_range=(p_min, p_max)
            )
        pitch_ok = pitch is not None and p_rel >= min_pitch_quality
        pitches.append(pitch if pitch_ok else np.nan)

        if pitch_ok:
            _, weight_db, _, _ = compute_voice_metrics(
                frame, pitch, sr, fmin_hz=fmin_hz, fmax_hz=fmax_hz
            )
            weights.append(weight_db if weight_db is not None else np.nan)
            frame_df = (
                compute_delta_f(f1, f2, f3)
                if track_data["valid"][i]
                else None
            )
            delta_fs.append(frame_df if frame_df is not None else np.nan)
            if capture_formants and track_data["valid"][i]:
                f1s.append(f1 if f1 is not None else np.nan)
                f2s.append(f2 if f2 is not None else np.nan)
                f3s.append(f3 if f3 is not None else np.nan)
                ch12 = compute_corrected_h1_h2(frame, pitch, sr, formant_profile)
                h1_h2_stars.append(ch12 if ch12 is not None else np.nan)
            else:
                f1s.append(np.nan)
                f2s.append(np.nan)
                f3s.append(np.nan)
                h1_h2_stars.append(np.nan)
        else:
            weights.append(np.nan)
            delta_fs.append(np.nan)
            f1s.append(np.nan)
            f2s.append(np.nan)
            f3s.append(np.nan)
            h1_h2_stars.append(np.nan)

    valid_voiced_indices = [idx for idx, res in enumerate(voiced_results) if res["valid"]]
    valid_whole_indices = [idx for idx, res in enumerate(whole_results) if res["valid"]]

    # For sustained vowels, isolate the stable middle 60% of the longest voiced region
    stable_region_s = None
    has_stable_region = True
    selected_indices = valid_voiced_indices
    if capture_formants:
        voiced_mask = np.asarray([res["valid"] for res in voiced_results], dtype=bool)
        hop_s = hop_len / float(sr)
        runs = _mask_regions(
            voiced_mask, np.asarray(times[:len(voiced_results)], dtype=np.float64),
            hop_s, min_duration_s=max(0.15, 5.0 * hop_s), merge_gap_s=0.045,
        )
        if runs:
            longest = max(runs, key=lambda r: r["end_frame"] - r["start_frame"])
            span_len = longest["end_frame"] - longest["start_frame"] + 1
            trim = int(round(span_len * 0.2))
            mid_start = longest["start_frame"] + trim
            mid_end = longest["end_frame"] - trim
            if mid_end < mid_start:
                mid_start, mid_end = longest["start_frame"], longest["end_frame"]
            mid_valid = [
                idx for idx in valid_voiced_indices if mid_start <= idx <= mid_end
            ]
            if len(mid_valid) >= 5:
                selected_indices = mid_valid
                stable_region_s = [
                    round(float(times[mid_start]), 3),
                    round(float(times[mid_end]), 3),
                ]
            else:
                has_stable_region = False
        else:
            has_stable_region = False

    voiced_vals = np.asarray(
        [voiced_results[idx]["centroid_hz"] for idx in selected_indices], dtype=np.float64
    )
    whole_vals = np.asarray(
        [whole_results[idx]["centroid_hz"] for idx in valid_whole_indices], dtype=np.float64
    )

    warnings = []
    if not has_stable_region:
        warnings.append("No sufficiently stable vowel region detected (trimmed onset/offset).")
    min_needed = 8 if capture_formants else 12
    if voiced_vals.size < min_needed:
        warnings.append(f"Too few valid voiced frames ({voiced_vals.size} detected; need >= {min_needed}).")
    valid_pct = 100.0 * len(valid_voiced_indices) / max(1, active_frames or len(voiced_results))
    if active_frames > 0 and valid_pct < 35.0:
        warnings.append(f"Low valid voiced frame rate ({valid_pct:.0f}%).")
    clipped_pct = 100.0 * clipped_frames / max(1, len(voiced_results))
    if clipped_frames >= 3 or clipped_pct >= 1.0:
        warnings.append(f"Audio clipping detected ({clipped_frames} frames).")

    snr_vals = [
        voiced_results[idx]["snr_est_db"]
        for idx in selected_indices
        if voiced_results[idx]["snr_est_db"] is not None
    ]
    median_snr = float(np.median(snr_vals)) if snr_vals else None
    if noise_floor_dbfs is not None and noise_floor_dbfs > -30.0:
        warnings.append(f"High background noise floor ({noise_floor_dbfs:.1f} dBFS).")
    elif median_snr is not None and median_snr < 10.0:
        warnings.append(f"Low signal-to-noise ratio ({median_snr:.1f} dB).")

    voiced_median = float(np.median(voiced_vals)) if voiced_vals.size else None
    voiced_mean = float(np.mean(voiced_vals)) if voiced_vals.size else None
    voiced_mad = (
        float(np.median(np.abs(voiced_vals - voiced_median)))
        if voiced_vals.size
        else None
    )
    voiced_std = float(np.std(voiced_vals)) if voiced_vals.size else None
    if voiced_median and voiced_mad is not None:
        rel_mad = voiced_mad / voiced_median
        max_rel_mad = 0.18 if capture_formants else 0.30
        if rel_mad > max_rel_mad:
            warnings.append(
                f"Brightness measurements are unstable (±{voiced_mad:.0f} Hz MAD / {rel_mad * 100:.0f}%)."
            )

    whole_median = float(np.median(whole_vals)) if whole_vals.size else None
    whole_mean = float(np.mean(whole_vals)) if whole_vals.size else None
    whole_mad = (
        float(np.median(np.abs(whole_vals - whole_median)))
        if whole_vals.size
        else None
    )

    def _median_at(arr_vals, indices):
        vals = [arr_vals[idx] for idx in indices if np.isfinite(arr_vals[idx])]
        return float(np.median(vals)) if vals else None

    pitch_med = _median_at(pitches, selected_indices)
    weight_med = _median_at(weights, selected_indices)
    h12_med = _median_at(h1_h2_stars, selected_indices)
    f1_med = _median_at(f1s, selected_indices) if capture_formants else None
    f2_med = _median_at(f2s, selected_indices) if capture_formants else None
    f3_med = _median_at(f3s, selected_indices) if capture_formants else None
    delta_f_med = _median_at(delta_fs, selected_indices)
    if delta_f_med is None and capture_formants:
        delta_f_med = compute_delta_f(f1_med, f2_med, f3_med)

    quality_scores = [voiced_results[idx]["quality"] for idx in selected_indices]
    median_quality = float(np.median(quality_scores)) if quality_scores else 0.0

    severe = (
        voiced_vals.size < 5
        or clipped_frames >= 5
        or (capture_formants and not has_stable_region)
    )
    quality_status = (
        "retry_recommended" if severe
        else "warning" if warnings
        else "good"
    )

    dev_meta = dict(device_info or {})
    dev_meta.setdefault("sample_rate", sr)
    proc_cfg = brightness_processing_config(
        sr, fmin_hz=fmin_hz, fmax_hz=fmax_hz, frame_ms=frame_ms, hop_ms=hop_ms,
        mode=BRIGHTNESS_MODE_VOICED,
    )

    return {
        "valid": voiced_vals.size >= 5,
        "pitch": round(pitch_med, 1) if pitch_med is not None else None,
        "centroid": round(voiced_median, 1) if voiced_median is not None else None,
        "weight": round(weight_med, 2) if weight_med is not None else None,
        "h1_h2_star": round(h12_med, 2) if h12_med is not None else None,
        "f1": round(f1_med, 1) if f1_med is not None else None,
        "f2": round(f2_med, 1) if f2_med is not None else None,
        "f3": round(f3_med, 1) if f3_med is not None else None,
        "delta_f": round(delta_f_med, 1) if delta_f_med is not None else None,
        "brightness_voiced_median_hz": round(voiced_median, 1) if voiced_median is not None else None,
        "brightness_voiced_mean_hz": round(voiced_mean, 1) if voiced_mean is not None else None,
        "brightness_voiced_mad_hz": round(voiced_mad, 1) if voiced_mad is not None else None,
        "brightness_voiced_std_hz": round(voiced_std, 1) if voiced_std is not None else None,
        "brightness_whole_speech_median_hz": round(whole_median, 1) if whole_median is not None else None,
        "brightness_whole_speech_mean_hz": round(whole_mean, 1) if whole_mean is not None else None,
        "brightness_whole_speech_mad_hz": round(whole_mad, 1) if whole_mad is not None else None,
        "valid_frame_count": int(voiced_vals.size),
        "whole_speech_valid_frame_count": int(whole_vals.size),
        "total_frame_count": int(len(voiced_results)),
        "valid_frame_percentage": round(float(valid_pct), 1),
        "stable_region_s": stable_region_s,
        "signal_quality": {
            "status": quality_status,
            "quality_score": round(median_quality, 3),
            "noise_floor_dbfs": round(float(noise_floor_dbfs), 1) if noise_floor_dbfs is not None else None,
            "median_snr_db": round(median_snr, 1) if median_snr is not None else None,
            "clipped_frames": int(clipped_frames),
            "warnings": warnings,
        },
        "quality_status": quality_status,
        "warnings": warnings,
        "device_metadata": dev_meta,
        "processing_config": proc_cfg,
        "formant_ceiling_hz": round(float(effective_ceiling), 1),
        "calibrated_at": datetime.now(timezone.utc).isoformat(),
    }


def compute_voice_metrics(
    window,
    pitch_hz,
    sample_rate,
    fmin_hz=DEFAULT_BRIGHTNESS_MIN_HZ,
    fmax_hz=DEFAULT_BRIGHTNESS_MAX_HZ,
):
    """Return (centroid_hz, weight_db, h1_h2_db, cpp_db) for voiced frames."""
    arr = np.asarray(window).reshape(-1)
    x = arr.astype(np.float64) / 32768.0 if np.issubdtype(arr.dtype, np.integer) else arr.astype(np.float64)
    if x.size < 64 or sample_rate <= 0 or not np.all(np.isfinite(x)):
        return None, None, None, None

    x_dc = x - float(np.mean(x))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x_dc))))) if x_dc.size > 1 else 0.0
    if zcr > 0.20:
        return None, None, None, None

    spectrum = np.abs(np.fft.rfft(x_dc * np.hanning(len(x_dc))))
    freqs = np.fft.rfftfreq(len(x_dc), d=1.0 / sample_rate)

    cpp_db = compute_cpp(spectrum, sample_rate)

    brightness = compute_frame_brightness(
        x,
        sample_rate,
        fmin_hz=fmin_hz,
        fmax_hz=fmax_hz,
        noise_gate_rms=1e-4,
        pitch_hz=pitch_hz,
        voiced=True,
        mode=BRIGHTNESS_MODE_VOICED,
    )
    centroid_hz = brightness["centroid_hz"]

    weight_db = None
    h1_h2_db = None
    pitch_val = _finite_or_none(pitch_hz)
    if pitch_val is not None and pitch_val > 0.0:
        h1_mask = (freqs >= pitch_val * 0.85) & (freqs <= pitch_val * 1.15)
        h2_mask = (freqs >= pitch_val * 1.8) & (freqs <= pitch_val * 2.2)
        upper_low = max(pitch_val * 1.8, 300.0)
        upper_mask = (freqs >= upper_low) & (freqs <= 2500.0)

        if np.any(h1_mask):
            h1_amp = float(np.max(spectrum[h1_mask]))
            if h1_amp > 1e-6:
                if np.any(upper_mask):
                    upper_amp = float(np.sqrt(np.mean(spectrum[upper_mask] ** 2)))
                    if upper_amp > 1e-6:
                        weight_db = float(20.0 * np.log10(upper_amp / h1_amp))
                if np.any(h2_mask):
                    h2_amp = float(np.max(spectrum[h2_mask]))
                    if h2_amp > 1e-6:
                        h1_h2_db = float(20.0 * np.log10(h1_amp / h2_amp))

    return centroid_hz, weight_db, h1_h2_db, cpp_db


def compute_breathiness_metrics(window, pitch_hz, sample_rate):
    """Return an autocorrelation-based HNR estimate and digital level in dBFS."""
    window = np.asarray(window, dtype=np.float64)
    rms = float(np.sqrt(np.mean(window**2))) if len(window) else 0.0
    loudness_dbfs = 20.0 * np.log10(max(rms, 1e-6))

    if (
        len(window) < 64
        or not np.isfinite(pitch_hz)
        or pitch_hz <= 0
        or sample_rate <= 0
    ):
        return None, loudness_dbfs

    lag = int(round(sample_rate / pitch_hz))
    if lag < 2 or lag >= len(window) // 2:
        return None, loudness_dbfs

    signal = window - np.mean(window)
    if float(np.sum(signal**2)) < 1e-12:
        return None, loudness_dbfs

    fft = np.fft.rfft(signal, n=2 * len(signal))
    autocorrelation = np.fft.irfft(fft * np.conjugate(fft))[: len(signal)]
    radius = max(1, int(round(lag * 0.03)))
    correlations = []
    for candidate_lag in range(max(1, lag - radius), min(len(signal) // 2, lag + radius + 1)):
        first = signal[:-candidate_lag]
        second = signal[candidate_lag:]
        denominator = float(np.sqrt(np.sum(first**2) * np.sum(second**2)))
        if denominator > 1e-12:
            correlations.append(float(autocorrelation[candidate_lag] / denominator))

    if not correlations:
        return None, loudness_dbfs

    periodicity = float(np.clip(max(correlations), 1e-4, 0.9999))
    hnr_db = 10.0 * np.log10(periodicity / (1.0 - periodicity))
    return float(hnr_db), loudness_dbfs


def _extract_formant_profile_at_time(formant, t_probe):
    """Extract bounded (f1, b1, f2, b2, f3, b3) from a Praat Formant object at t_probe."""
    limits = ((150, 1200), (500, 3200), (1500, 4000))
    profile = []
    for index, (minimum, maximum) in enumerate(limits, start=1):
        frequency = formant.get_value_at_time(index, t_probe)
        frequency = (
            float(frequency)
            if frequency is not None
            and np.isfinite(frequency)
            and minimum <= frequency <= maximum
            else np.nan
        )
        try:
            bandwidth = formant.get_bandwidth_at_time(index, t_probe)
        except Exception:
            bandwidth = None
        bandwidth = (
            float(bandwidth)
            if bandwidth is not None
            and np.isfinite(bandwidth)
            and 0 < bandwidth <= 1000
            else np.nan
        )
        profile.extend((frequency, bandwidth))
    return tuple(profile)


def compute_formant_profile(
    window, sample_rate, formant_ceiling=5500.0, time_step=0.02,
    max_number_of_formants=5, window_length=0.025, pre_emphasis_from=50.0,
):
    """Return F1-F3 and their bandwidths from Praat's Burg analysis."""
    missing = (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
    if (
        not HAS_PARSELMOUTH
        or sample_rate <= 0
        or window_length <= 0
        or len(window) < max(3, int(np.ceil(float(window_length) * sample_rate)))
    ):
        return missing

    try:
        snd = parselmouth.Sound(window.astype(np.float64), sampling_frequency=sample_rate)
        formant = snd.to_formant_burg(
            time_step=float(time_step),
            max_number_of_formants=float(max_number_of_formants),
            maximum_formant=float(formant_ceiling),
            window_length=float(window_length),
            pre_emphasis_from=float(pre_emphasis_from),
        )
        return _extract_formant_profile_at_time(formant, snd.duration / 2.0)
    except Exception:
        return missing


def _select_best_live_formant_profile(
    formant,
    duration,
    periodicity=None,
    rms_dbfs=None,
):
    """Select the highest-reliability Praat Formant frame from an existing Formant object."""
    missing = (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
    if formant is None or getattr(formant, "n_frames", 0) <= 0:
        return missing
    if formant.n_frames <= 1:
        return _extract_formant_profile_at_time(formant, float(duration) / 2.0)

    best_profile = missing
    best_score = -1.0
    for frame_idx in range(1, formant.n_frames + 1):
        t_probe = formant.get_time_from_frame_number(frame_idx)
        prof = _extract_formant_profile_at_time(formant, t_probe)
        qualities, _ = formant_reliability_by_formant(
            prof, periodicity=periodicity, rms_dbfs=rms_dbfs
        )
        score = qualities["f1"] + qualities["f2"] + 0.5 * qualities["f3"]
        if score >= best_score:
            best_score = score
            best_profile = prof
    return best_profile


def compute_live_formant_profile(
    window,
    sample_rate,
    formant_ceiling=5500.0,
    time_step=0.01,
    max_number_of_formants=5,
    window_length=0.025,
    pre_emphasis_from=50.0,
    periodicity=None,
    rms_dbfs=None,
):
    """Select the highest-reliability Praat Burg formant frame across a live window."""
    missing = (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
    if (
        not HAS_PARSELMOUTH
        or sample_rate <= 0
        or window_length <= 0
        or len(window) < max(3, int(np.ceil(float(window_length) * sample_rate)))
    ):
        return missing

    try:
        snd = parselmouth.Sound(
            np.asarray(window, dtype=np.float64), sampling_frequency=sample_rate
        )
        formant = snd.to_formant_burg(
            time_step=min(float(time_step), 0.01),
            max_number_of_formants=float(max_number_of_formants),
            maximum_formant=float(formant_ceiling),
            window_length=float(window_length),
            pre_emphasis_from=float(pre_emphasis_from),
        )
        return _select_best_live_formant_profile(
            formant, snd.duration, periodicity=periodicity, rms_dbfs=rms_dbfs
        )
    except Exception:
        return missing


def extract_live_praat_features(
    window,
    sample_rate,
    pitch_min=65.0,
    pitch_max=450.0,
    formant_ceiling=5500.0,
    time_step=0.01,
    max_number_of_formants=5,
    window_length=0.025,
    pre_emphasis_from=50.0,
    extract_pitch=True,
    extract_hnr=True,
    extract_formants=True,
    periodicity=None,
    rms_dbfs=None,
    fallback_pitch_hz=None,
):
    """Extract live pitch, HNR, and Burg formants from a single parselmouth.Sound object."""
    missing = (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
    samples = np.asarray(window, dtype=np.float64).reshape(-1)
    if samples.size and np.max(np.abs(samples)) > 1.5:
        samples = samples / 32768.0

    rms = float(np.sqrt(np.mean(samples ** 2))) if samples.size else 0.0
    eff_dbfs = (
        float(rms_dbfs)
        if rms_dbfs is not None and np.isfinite(rms_dbfs)
        else float(20.0 * np.log10(max(rms, 1e-6)))
    )
    eff_periodicity = _finite_or_none(periodicity)
    praat_pitch_hz = None
    hnr_db = None
    formant_profile = missing

    min_samples = (
        max(3, int(np.ceil(float(window_length) * sample_rate)))
        if sample_rate > 0 and window_length > 0
        else 0
    )
    if (
        HAS_PARSELMOUTH
        and sample_rate > 0
        and window_length > 0
        and samples.size >= min_samples
        and np.all(np.isfinite(samples))
    ):
        step = min(float(time_step), 0.01)
        try:
            snd = parselmouth.Sound(samples, sampling_frequency=float(sample_rate))
        except Exception:
            snd = None

        if snd is not None:
            if extract_pitch:
                try:
                    p_obj = snd.to_pitch_ac(
                        time_step=step,
                        pitch_floor=max(40.0, float(pitch_min)),
                        pitch_ceiling=max(float(pitch_min) + 10.0, float(pitch_max)),
                    )
                    freqs = p_obj.selected_array["frequency"]
                    valid_f = freqs[np.isfinite(freqs) & (freqs > 0.0)]
                    if valid_f.size > 0:
                        praat_pitch_hz = float(np.median(valid_f))
                except Exception:
                    praat_pitch_hz = None

            if extract_hnr:
                try:
                    harm = snd.to_harmonicity_cc(
                        time_step=step,
                        minimum_pitch=max(40.0, float(pitch_min)),
                    )
                    h_vals = harm.values[0]
                    valid_h = h_vals[np.isfinite(h_vals) & (h_vals > -100.0)]
                    if valid_h.size > 0:
                        hnr_db = float(np.median(valid_h))
                except Exception:
                    hnr_db = None

            if hnr_db is None:
                pitch_for_ac = praat_pitch_hz if praat_pitch_hz is not None else _finite_or_none(fallback_pitch_hz)
                if pitch_for_ac is not None and pitch_for_ac > 0.0:
                    hnr_db, _ = compute_breathiness_metrics(samples, pitch_for_ac, sample_rate)

            if eff_periodicity is None and hnr_db is not None:
                eff_periodicity = periodicity_from_hnr(hnr_db)

            if extract_formants:
                try:
                    formant = snd.to_formant_burg(
                        time_step=step,
                        max_number_of_formants=float(max_number_of_formants),
                        maximum_formant=float(formant_ceiling),
                        window_length=float(window_length),
                        pre_emphasis_from=float(pre_emphasis_from),
                    )
                    formant_profile = _select_best_live_formant_profile(
                        formant,
                        snd.duration,
                        periodicity=eff_periodicity,
                        rms_dbfs=eff_dbfs,
                    )
                except Exception:
                    formant_profile = missing

    if hnr_db is None:
        pitch_for_ac = praat_pitch_hz if praat_pitch_hz is not None else _finite_or_none(fallback_pitch_hz)
        if pitch_for_ac is not None and pitch_for_ac > 0.0:
            hnr_db, _ = compute_breathiness_metrics(samples, pitch_for_ac, sample_rate)
            if eff_periodicity is None and hnr_db is not None:
                eff_periodicity = periodicity_from_hnr(hnr_db)

    return {
        "formant_profile": formant_profile,
        "hnr_db": hnr_db,
        "periodicity": eff_periodicity,
        "pitch_hz": praat_pitch_hz,
        "loudness_dbfs": eff_dbfs,
    }


def compute_formants(window, sample_rate, formant_ceiling=5500.0):
    """Return (f1, f2, f3) in Hz using Praat's Burg algorithm, or (nan, nan, nan)."""
    profile = compute_formant_profile(window, sample_rate, formant_ceiling)
    return profile[0], profile[2], profile[4]


def _formant_transfer_db(frequency, profile, sample_rate):
    """Estimate vocal-tract gain at one frequency from measured formant poles."""
    omega = 2.0 * np.pi * frequency / sample_rate
    transfer = 1.0 + 0.0j
    for formant_frequency, bandwidth in zip(profile[::2], profile[1::2]):
        if not (np.isfinite(formant_frequency) and np.isfinite(bandwidth)):
            continue
        radius = float(np.exp(-np.pi * bandwidth / sample_rate))
        angle = 2.0 * np.pi * formant_frequency / sample_rate
        denominator = (
            1.0
            - 2.0 * radius * np.cos(angle) * np.exp(-1j * omega)
            + radius**2 * np.exp(-2j * omega)
        )
        transfer /= denominator
    return float(20.0 * np.log10(max(abs(transfer), 1e-12)))


def compute_corrected_h1_h2(window, pitch_hz, sample_rate, formant_profile):
    """Return formant-corrected H1*-H2* in dB, or None without reliable formants."""
    if (
        len(formant_profile) != 6
        or not np.isfinite(pitch_hz)
        or pitch_hz <= 0
        or sample_rate <= 0
        or any(not np.isfinite(value) for value in (formant_profile[0], formant_profile[1],
                                                     formant_profile[2], formant_profile[3]))
    ):
        return None

    spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window))))
    frequencies = np.fft.rfftfreq(len(window), d=1.0 / sample_rate)
    h1_frequency = float(pitch_hz)
    h2_frequency = 2.0 * h1_frequency
    if h2_frequency >= sample_rate / 2.0:
        return None

    h1_amplitude = float(np.interp(h1_frequency, frequencies, spectrum))
    h2_amplitude = float(np.interp(h2_frequency, frequencies, spectrum))
    if h1_amplitude <= 1e-6 or h2_amplitude <= max(1e-6, h1_amplitude * 1e-4):
        return None

    raw_h1_h2 = 20.0 * np.log10(h1_amplitude / h2_amplitude)
    formant_gain_delta = _formant_transfer_db(
        h1_frequency, formant_profile, sample_rate
    ) - _formant_transfer_db(h2_frequency, formant_profile, sample_rate)
    corrected = float(raw_h1_h2 - formant_gain_delta)
    return corrected if np.isfinite(corrected) else None


def _finite_or_none(value):
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if np.isfinite(numeric) else None


def classify_vowel_reference(f1_hz, f2_hz, baselines, max_distance=0.32,
                             ambiguity_margin=0.06):
    """Classify only near calibrated vowels; score is normalized reference proximity."""
    f1 = _finite_or_none(f1_hz)
    f2 = _finite_or_none(f2_hz)
    if f1 is None or f2 is None:
        return {"label": None, "reliability": 0.0, "distance": None,
                "reason": "Missing F1/F2"}

    candidates = []
    for key, label in (("vowel_a", "/a/"), ("vowel_i", "/i/"), ("vowel_u", "/u/")):
        entry = baselines.get(key, {}) if isinstance(baselines, dict) else {}
        if not isinstance(entry, dict):
            continue
        ref_f1 = _finite_or_none(entry.get("f1"))
        ref_f2 = _finite_or_none(entry.get("f2"))
        if ref_f1 is None or ref_f2 is None:
            continue
        distance = float(np.hypot(
            (f1 - ref_f1) / max(ref_f1, 150.0),
            (f2 - ref_f2) / max(ref_f2, 500.0),
        ) / np.sqrt(2.0))
        candidates.append((distance, label))

    if not candidates:
        return {"label": None, "reliability": 0.0, "distance": None,
                "reason": "No calibrated vowel references"}
    candidates.sort(key=lambda candidate: candidate[0])
    distance, label = candidates[0]
    score = clamp01(1.0 - distance / float(max_distance))
    if distance > max_distance:
        return {"label": None, "reliability": score, "distance": distance,
                "reason": "Outside calibrated reference range"}
    if len(candidates) > 1 and candidates[1][0] - distance < ambiguity_margin:
        return {"label": None, "reliability": score, "distance": distance,
                "reason": "Ambiguous between calibrated references"}
    if score < 0.35:
        return {"label": None, "reliability": score, "distance": distance,
                "reason": "Weak calibrated reference match"}
    return {"label": label, "reliability": score, "distance": distance,
            "reason": "Matched calibrated vowel reference"}


def smooth_formant_track(values, window_frames=3):
    """Median smooth finite values within contiguous valid runs; never fill gaps."""
    values = np.asarray(values, dtype=np.float64)
    result = np.full(values.shape, np.nan, dtype=np.float64)
    window = max(1, int(window_frames))
    if window % 2 == 0:
        window += 1
    half = window // 2
    valid_indices = np.flatnonzero(np.isfinite(values))
    if not valid_indices.size:
        return result
    groups = np.split(valid_indices, np.where(np.diff(valid_indices) > 1)[0] + 1)
    for group in groups:
        if not group.size:
            continue
        start, end = int(group[0]), int(group[-1]) + 1
        for index in group:
            left = max(start, int(index) - half)
            right = min(end, int(index) + half + 1)
            result[index] = float(np.median(values[left:right]))
    return result


def detect_tracking_discontinuities(times, tracks, thresholds=None):
    """Mark unusually large adjacent formant jumps without treating them as drift."""
    times = np.asarray(times, dtype=np.float64)
    thresholds = thresholds or {"f1": 350.0, "f2": 650.0, "f3": 900.0}
    discontinuities = []
    for name in ("f1", "f2", "f3"):
        values = np.asarray(tracks.get(name, []), dtype=np.float64)
        limit = float(thresholds.get(name, 600.0))
        for index in range(1, min(len(values), len(times))):
            if not (np.isfinite(values[index - 1]) and np.isfinite(values[index])):
                continue
            elapsed = times[index] - times[index - 1]
            if elapsed <= 0:
                continue
            delta = abs(float(values[index] - values[index - 1]))
            # Scale the per-frame threshold to the actual frame duration.
            frame_limit = limit * max(0.5, min(2.0, elapsed / 0.02))
            if delta > frame_limit:
                discontinuities.append({
                    "index": index,
                    "timestamp_s": float(times[index]),
                    "formant": name,
                    "delta_hz": delta,
                })
    return discontinuities


def _finite_list(values):
    return [
        float(numeric) if numeric is not None else None
        for numeric in (_finite_or_none(value) for value in values)
    ]


def _mask_regions(mask, times, hop_seconds, min_duration_s, merge_gap_s=0.04):
    """Convert a frame mask into timestamped regions with small gaps merged."""
    mask = np.asarray(mask, dtype=bool)
    times = np.asarray(times, dtype=np.float64)
    indices = np.flatnonzero(mask)
    if not indices.size:
        return []
    groups = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
    merged = []
    max_gap_frames = max(0, int(round(merge_gap_s / max(hop_seconds, 1e-6))))
    for group in groups:
        start, end = int(group[0]), int(group[-1])
        if merged and start - merged[-1][1] - 1 <= max_gap_frames:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    result = []
    for start, end in merged:
        duration = max(0.0, float(times[end] - times[start] + hop_seconds))
        if duration < min_duration_s:
            continue
        result.append({
            "start_s": float(times[start] - hop_seconds / 2.0),
            "end_s": float(times[end] + hop_seconds / 2.0),
            "duration_s": duration,
            "start_frame": start,
            "end_frame": end,
        })
    return result


def analyze_speech(samples, sample_rate, baselines=None, pitch_min=65.0,
                   pitch_max=450.0, formant_ceiling=5500.0,
                   frame_length=2048, hop_length=512, smoothing_frames=3,
                   minimum_formant_reliability=0.35, speech_rms_threshold=0.012,
                   formant_time_step=0.02, formant_window_length=0.025,
                   formant_pre_emphasis=50.0, formant_count=5,
                   minimum_voicing_hnr_db=-8.0):
    """Extract speech activity, voiced frames, formant tracks, and vowel candidates.

    Formants are Burg estimates, not articulatory ground truth; validity gates are
    based on bounds, voiced support, signal level, bandwidth, and track reliability.
    """
    signal = np.asarray(samples, dtype=np.float32).reshape(-1)
    if signal.size and np.max(np.abs(signal)) > 1.5:
        signal = signal / 32768.0
    frame_length = max(256, int(frame_length))
    hop_length = max(1, int(hop_length))
    if sample_rate <= 0 or signal.size < frame_length:
        duration = float(signal.size / sample_rate) if sample_rate > 0 else None
        empty_tracks = {name: [] for name in ("f1", "f2", "f3")}
        return {
            "available": bool(HAS_PARSELMOUTH),
            "duration_s": duration,
            "times_s": [], "rms": [], "zcr": [], "voiced": [], "speech_active": [],
            "pitch_hz": [], "raw": empty_tracks, "smoothed": empty_tracks.copy(),
            "bandwidth_hz": empty_tracks.copy(),
            "hnr_db": [], "loudness_dbfs": [],
            "pitch_harmonic_score_db": [], "pitch_harmonic_margin_db": [],
            "pitch_harmonic_candidate_hz": [], "pitch_rejection_reason": [],
            "formant_reliability": [], "formant_reliability_by_formant": {
                name: [] for name in ("f1", "f2", "f3")
            },
            "formant_rejection_reasons_by_formant": {
                name: [] for name in ("f1", "f2", "f3")
            },
            "valid_by_formant": {name: [] for name in ("f1", "f2", "f3")},
            "valid": [], "discontinuities": [],
            "speech_regions": [], "vowel_segments": [], "hop_seconds": hop_length / max(sample_rate, 1),
            "formant_error": "Audio is shorter than one analysis frame.",
            "noise_floor_dbfs": None,
        }

    rms = librosa.feature.rms(
        y=signal, frame_length=frame_length, hop_length=hop_length, center=False
    )[0]
    pitch_frame_len = max(
        int(frame_length),
        recommended_pitch_window_length(sample_rate, pitch_min),
    )
    if pitch_frame_len > frame_length:
        pad_left = (pitch_frame_len - frame_length) // 2
        pad_right = (pitch_frame_len - frame_length) - pad_left
        pad_mode = "reflect" if signal.size > max(pad_left, pad_right) else "edge"
        pitch_signal = np.pad(signal, (pad_left, pad_right), mode=pad_mode)
    else:
        pitch_signal = signal
    pitches = librosa.yin(
        pitch_signal, fmin=float(pitch_min), fmax=float(pitch_max), sr=sample_rate,
        frame_length=pitch_frame_len, hop_length=hop_length, center=False,
    )
    count = min(len(rms), len(pitches))
    rms = np.asarray(rms[:count], dtype=np.float64)
    pitches = np.asarray(pitches[:count], dtype=np.float64)
    pitch_harmonic_scores = [None] * count
    pitch_harmonic_margins = [None] * count
    pitch_harmonic_candidates = [None] * count
    pitch_rejection_reasons = [None] * count
    for index in range(count):
        start = index * hop_length
        pitch_frame = pitch_signal[start:start + pitch_frame_len]
        refined, diagnostics = refine_pitch_candidate(
            pitch_frame, pitches[index], sample_rate, (pitch_min, pitch_max)
        )
        pitches[index] = np.nan if refined is None else refined
        pitch_harmonic_scores[index] = diagnostics["score_db"]
        pitch_harmonic_margins[index] = diagnostics["margin_db"]
        pitch_harmonic_candidates[index] = diagnostics["candidate_hz"]
        pitch_rejection_reasons[index] = diagnostics["reason"]
    hop_seconds = hop_length / float(sample_rate)
    times = (np.arange(count, dtype=np.float64) * hop_length + frame_length / 2.0) / sample_rate
    duration = signal.size / float(sample_rate)

    frame_zcr = np.zeros(count, dtype=np.float64)
    frame_flatness = np.ones(count, dtype=np.float64)
    for index in range(count):
        start = index * hop_length
        frame = signal[start:start + frame_length]
        if frame.size > 1:
            frame_zcr[index] = float(np.mean(np.abs(np.diff(np.signbit(frame)))))
            power = np.abs(np.fft.rfft(frame * np.hanning(frame.size))) ** 2
            if power.size and float(np.mean(power)) > 1e-16:
                frame_flatness[index] = float(
                    np.exp(np.mean(np.log(np.maximum(power, 1e-16))))
                    / np.mean(power)
                )

    pitch_candidates = (
        np.isfinite(pitches) & (pitches >= pitch_min) & (pitches <= pitch_max)
        & (rms >= float(speech_rms_threshold))
    )
    hnr_values = [None] * count
    loudness_dbfs = [
        float(20.0 * np.log10(max(float(level), 1e-6))) for level in rms
    ]
    for index in range(count):
        if not pitch_candidates[index]:
            continue
        start = index * hop_length
        pitch_frame = pitch_signal[start:start + pitch_frame_len]
        hnr_values[index], _ = compute_breathiness_metrics(
            pitch_frame, float(pitches[index]), sample_rate
        )
    voiced = np.asarray([
        bool(candidate and hnr is not None and hnr >= minimum_voicing_hnr_db)
        for candidate, hnr in zip(pitch_candidates, hnr_values)
    ], dtype=bool)
    filtered_pitches = filter_pitch_outliers(np.where(voiced, pitches, np.nan))
    pitches = filtered_pitches
    voiced = voiced & np.isfinite(filtered_pitches)
    for index in range(count):
        if not voiced[index]:
            hnr_values[index] = None
    speech_active = (rms >= float(speech_rms_threshold)) & (
        voiced | ((frame_zcr < 0.70) & (frame_flatness < 0.30))
    )
    speech_regions = _mask_regions(
        speech_active, times, hop_seconds, min_duration_s=0.08, merge_gap_s=0.08
    )
    nonspeech_levels = rms[~speech_active]
    noise_floor_dbfs = (
        float(20.0 * np.log10(max(float(np.median(nonspeech_levels)), 1e-6)))
        if nonspeech_levels.size else None
    )

    raw = {name: np.full(count, np.nan, dtype=np.float64) for name in ("f1", "f2", "f3")}
    bandwidths = {name: np.full(count, np.nan, dtype=np.float64) for name in ("f1", "f2", "f3")}
    reliability = np.zeros(count, dtype=np.float64)
    reliability_by_formant = {
        name: np.zeros(count, dtype=np.float64) for name in ("f1", "f2", "f3")
    }
    formant_reasons = {
        name: [None] * count for name in ("f1", "f2", "f3")
    }

    if HAS_PARSELMOUTH:
        formant_error = None
        try:
            sound = parselmouth.Sound(signal.astype(np.float64), sampling_frequency=sample_rate)
            formant = sound.to_formant_burg(
                time_step=float(formant_time_step),
                max_number_of_formants=float(formant_count),
                maximum_formant=float(formant_ceiling),
                window_length=float(formant_window_length),
                pre_emphasis_from=float(formant_pre_emphasis),
            )
            bounds = ((150, 1200), (500, 3200), (1500, 4000))
            for index, timestamp in enumerate(times):
                if not voiced[index]:
                    continue
                profile = []
                for formant_index, (low, high) in enumerate(bounds, start=1):
                    frequency = formant.get_value_at_time(formant_index, float(timestamp))
                    bandwidth = None
                    try:
                        bandwidth = formant.get_bandwidth_at_time(formant_index, float(timestamp))
                    except Exception:
                        pass
                    frequency = _finite_or_none(frequency)
                    bandwidth = _finite_or_none(bandwidth)
                    if frequency is None or not low <= frequency <= high:
                        frequency = np.nan
                    if bandwidth is None or not 0 < bandwidth <= 1000:
                        bandwidth = np.nan
                    raw[f"f{formant_index}"][index] = frequency
                    bandwidths[f"f{formant_index}"][index] = bandwidth
                    profile.extend((frequency, bandwidth))

                rms_dbfs = loudness_dbfs[index]
                periodicity = periodicity_from_hnr(hnr_values[index])
                per_formant, per_formant_reasons = formant_reliability_by_formant(
                    profile, periodicity=periodicity, rms_dbfs=rms_dbfs
                )
                for name in reliability_by_formant:
                    reliability_by_formant[name][index] = per_formant[name]
                    formant_reasons[name][index] = "; ".join(
                        per_formant_reasons[name]
                    )
                reliability[index] = min(per_formant["f1"], per_formant["f2"])
        except Exception as exc:
            formant_error = str(exc)
            raw = {name: np.full(count, np.nan, dtype=np.float64) for name in ("f1", "f2", "f3")}
            bandwidths = {name: np.full(count, np.nan, dtype=np.float64) for name in ("f1", "f2", "f3")}
            reliability = np.zeros(count, dtype=np.float64)
            reliability_by_formant = {
                name: np.zeros(count, dtype=np.float64) for name in ("f1", "f2", "f3")
            }
            formant_reasons = {
                name: [formant_error] * count for name in ("f1", "f2", "f3")
            }
    else:
        formant_error = "praat-parselmouth is not installed."

    valid_by_formant = {
        name: voiced & (values >= float(minimum_formant_reliability))
        for name, values in reliability_by_formant.items()
    }
    valid = valid_by_formant["f1"] & valid_by_formant["f2"]
    smooth = {
        name: smooth_formant_track(
            np.where(valid_by_formant[name], raw[name], np.nan), smoothing_frames
        )
        for name in raw
    }
    discontinuities = detect_tracking_discontinuities(times, raw)
    vowel_candidate_mask = (
        voiced & np.isfinite(raw["f1"]) & np.isfinite(raw["f2"]) & (frame_zcr < 0.20)
    )
    candidates = _mask_regions(
        vowel_candidate_mask, times, hop_seconds,
        min_duration_s=0.06, merge_gap_s=0.045,
    )
    frame_vowels = [None] * count
    for index in np.flatnonzero(valid & np.isfinite(smooth["f1"]) & np.isfinite(smooth["f2"])):
        classification = classify_vowel_reference(
            smooth["f1"][index], smooth["f2"][index], baselines or {}
        )
        if classification["reliability"] >= 0.35:
            frame_vowels[index] = classification["label"]

    vowel_segments = []

    def append_vowel_segment(candidate, frame_indices, expected_vowel=None, force_unknown=False):
        span = np.asarray(frame_indices, dtype=int)
        start, end = int(span[0]), int(span[-1])
        mid_start = start + int(round(span.size * 0.3))
        mid_end = end - int(round(span.size * 0.3))
        center = np.arange(mid_start, max(mid_start + 1, mid_end + 1))
        center = center[(center >= start) & (center <= end)]
        if not center.size:
            center = span
        usable = span[
            valid[span] & np.isfinite(raw["f1"][span]) & np.isfinite(raw["f2"][span])
        ]
        if not usable.size:
            vowel_segments.append({
                **{key: candidate[key] for key in ("start_s", "end_s", "duration_s")},
                "onset_s": None,
                "center_s": None,
                "offset_s": None,
                "vowel": None,
                "classification_reliability": 0.0,
                "classification_distance": None,
                "classification_reason": "No reliable formant frames",
                "measurement_reliability": float(np.median(reliability[span])),
                "accepted": False,
                "rejection_reason": "Insufficient formant reliability",
                "f1_onset_hz": None,
                "f2_onset_hz": None,
                "f1_center_hz": None,
                "f2_center_hz": None,
                "f1_offset_hz": None,
                "f2_offset_hz": None,
                "f1_movement_hz": None,
                "f2_movement_hz": None,
                "frames": span.tolist(),
            })
            return
        onset, offset = int(usable[0]), int(usable[-1])
        center_usable = center[
            np.isfinite(raw["f1"][center]) & np.isfinite(raw["f2"][center])
        ]
        if not center_usable.size:
            center_usable = usable
        f1_center = float(np.median(raw["f1"][center_usable]))
        f2_center = float(np.median(raw["f2"][center_usable]))
        classification = classify_vowel_reference(f1_center, f2_center, baselines or {})
        reliability_center = float(np.median(reliability[usable]))
        label_matches = (
            not force_unknown
            and classification["label"] is not None
            and (expected_vowel is None or classification["label"] == expected_vowel)
        )
        accepted = (
            label_matches
            and classification["reliability"] >= 0.35
            and reliability_center >= float(minimum_formant_reliability)
        )
        label = classification["label"] if accepted else None
        if force_unknown:
            rejection_reason = "Unclassified formant interval"
        elif not label_matches:
            rejection_reason = (
                "Formant classification changed within candidate"
                if expected_vowel is not None else classification["reason"]
            )
        elif not accepted:
            rejection_reason = "Insufficient formant reliability"
        else:
            rejection_reason = None
        vowel_segments.append({
            **{key: candidate[key] for key in ("start_s", "end_s", "duration_s")},
            "onset_s": float(times[onset]),
            "center_s": float(np.median(times[center_usable])),
            "offset_s": float(times[offset]),
            "vowel": label,
            "classification_reliability": classification["reliability"],
            "classification_distance": classification["distance"],
            "classification_reason": classification["reason"],
            "measurement_reliability": reliability_center,
            "accepted": bool(accepted),
            "rejection_reason": rejection_reason,
            "f1_onset_hz": float(raw["f1"][onset]),
            "f2_onset_hz": float(raw["f2"][onset]),
            "f1_center_hz": f1_center,
            "f2_center_hz": f2_center,
            "f1_offset_hz": float(raw["f1"][offset]),
            "f2_offset_hz": float(raw["f2"][offset]),
            "f1_movement_hz": float(raw["f1"][offset] - raw["f1"][onset]),
            "f2_movement_hz": float(raw["f2"][offset] - raw["f2"][onset]),
            "frames": span.tolist(),
        })

    for candidate in candidates:
        start, end = candidate["start_frame"], candidate["end_frame"]
        span = np.arange(start, end + 1)
        labels = frame_vowels[start:end + 1]
        if not any(label is not None for label in labels):
            append_vowel_segment(candidate, span)
            continue

        # Bridge brief label glitches only when the surrounding vowel agrees.
        labels = list(labels)
        gap_limit = max(1, int(round(0.04 / hop_seconds)))
        run_start = 0
        while run_start < len(labels):
            run_end = run_start
            while run_end + 1 < len(labels) and labels[run_end + 1] == labels[run_start]:
                run_end += 1
            if (
                run_end - run_start + 1 <= gap_limit
                and run_start > 0 and run_end + 1 < len(labels)
                and labels[run_start - 1] == labels[run_end + 1]
                and labels[run_start - 1] is not None
            ):
                labels[run_start:run_end + 1] = [labels[run_start - 1]] * (
                    run_end - run_start + 1
                )
            run_start = run_end + 1

        run_start = 0
        while run_start < len(labels):
            run_end = run_start
            while run_end + 1 < len(labels) and labels[run_end + 1] == labels[run_start]:
                run_end += 1
            run_label = labels[run_start]
            run_frames = span[run_start:run_end + 1]
            duration_s = run_frames.size * hop_seconds
            if duration_s >= 0.06:
                run_candidate = {
                    "start_s": float(times[run_frames[0]]),
                    "end_s": float(times[run_frames[-1]]),
                    "duration_s": float(duration_s),
                }
                append_vowel_segment(
                    run_candidate, run_frames, expected_vowel=run_label,
                    force_unknown=run_label is None,
                )
            run_start = run_end + 1

    def safe_series(series):
        return {name: _finite_list(values) for name, values in series.items()}

    return {
        "available": bool(HAS_PARSELMOUTH),
        "formant_error": formant_error,
        "duration_s": float(duration),
        "times_s": _finite_list(times),
        "rms": _finite_list(rms),
        "zcr": _finite_list(frame_zcr),
        "voiced": voiced.tolist(),
        "speech_active": speech_active.tolist(),
        "pitch_hz": _finite_list(pitches),
        "pitch_harmonic_score_db": _finite_list(pitch_harmonic_scores),
        "pitch_harmonic_margin_db": _finite_list(pitch_harmonic_margins),
        "pitch_rejection_reason": pitch_rejection_reasons,
        "pitch_harmonic_candidate_hz": _finite_list(pitch_harmonic_candidates),
        "hnr_db": hnr_values,
        "loudness_dbfs": _finite_list(loudness_dbfs),
        "noise_floor_dbfs": noise_floor_dbfs,
        "raw": safe_series(raw),
        "smoothed": safe_series(smooth),
        "bandwidth_hz": safe_series(bandwidths),
        "formant_reliability": _finite_list(reliability),
        "formant_reliability_by_formant": {
            name: _finite_list(values)
            for name, values in reliability_by_formant.items()
        },
        "formant_rejection_reasons_by_formant": formant_reasons,
        "valid_by_formant": {
            name: values.tolist() for name, values in valid_by_formant.items()
        },
        "valid": valid.tolist(),
        "discontinuities": discontinuities,
        "speech_regions": speech_regions,
        "vowel_segments": vowel_segments,
        "hop_seconds": float(hop_seconds),
    }


def manual_alignment_map(times_a, anchors):
    """Map A timeline to B using monotonic manual (A-time, B-time) anchors."""
    anchors = [(float(a), float(b)) for a, b in anchors]
    if any(not np.isfinite(a) or not np.isfinite(b) for a, b in anchors):
        raise ValueError("Alignment anchors must contain finite times.")
    anchors.sort()
    if len(anchors) < 2:
        raise ValueError("At least two alignment anchors are required.")
    if any(anchors[i][0] >= anchors[i + 1][0] or anchors[i][1] >= anchors[i + 1][1]
           for i in range(len(anchors) - 1)):
        raise ValueError("Alignment anchors must increase on both timelines.")
    x = np.asarray([pair[0] for pair in anchors], dtype=np.float64)
    y = np.asarray([pair[1] for pair in anchors], dtype=np.float64)
    times = np.asarray(times_a, dtype=np.float64)
    return np.interp(times, x, y, left=np.nan, right=np.nan)


def automatic_feature_alignment(features_a, features_b, max_cells=2_000_000):
    """DTW-align two frame-feature sequences and report transparent cost-based status."""
    a = np.asarray(features_a, dtype=np.float64)
    b = np.asarray(features_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or not a.size or not b.size or a.shape[1] != b.shape[1]:
        raise ValueError("Alignment features must be non-empty 2-D arrays with matching columns.")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Alignment features must contain only finite values.")
    if len(a) * len(b) > int(max_cells):
        raise ValueError("Feature sequences are too long for safe in-memory alignment.")
    combined = np.vstack((a, b))
    features_informative = bool(
        np.any(np.std(a, axis=0) > 1e-8)
        and np.any(np.std(b, axis=0) > 1e-8)
    )
    mean = np.mean(combined, axis=0)
    std = np.std(combined, axis=0)
    std[std < 1e-8] = 1.0
    a = (a - mean) / std
    b = (b - mean) / std
    n, m = len(a), len(b)
    squared_distances = (
        np.sum(a * a, axis=1)[:, None]
        + np.sum(b * b, axis=1)[None, :]
        - 2.0 * np.matmul(a, b.T)
    )
    local_distances = np.sqrt(np.maximum(squared_distances, 0.0)) / np.sqrt(a.shape[1])
    cumulative_cost, path = librosa.sequence.dtw(
        C=local_distances, backtrack=True
    )
    path = path[::-1]
    mean_cost = float(cumulative_cost[-1, -1] / max(1, len(path)))
    path_array = np.asarray(path, dtype=np.int64)
    steps = np.diff(path_array, axis=0)
    non_diagonal_steps = np.any(steps != 1, axis=1) if len(steps) else np.asarray([])
    non_diagonal_fraction = float(np.mean(non_diagonal_steps)) if len(steps) else 0.0
    max_consecutive_warp_steps = 0
    current_warp_steps = 0
    for is_warp_step in non_diagonal_steps:
        current_warp_steps = current_warp_steps + 1 if is_warp_step else 0
        max_consecutive_warp_steps = max(
            max_consecutive_warp_steps, current_warp_steps
        )
    path_length_ratio = len(path) / float(max(n, m))
    recording_length_ratio = max(n, m) / float(min(n, m))
    # Cost is a normalized MFCC distance, not a probability.
    local_warp_acceptable = max_consecutive_warp_steps <= 30
    reliable = bool(
        features_informative
        and
        mean_cost <= 0.8
        and path_length_ratio <= 2.0
        and recording_length_ratio <= 2.0
        and local_warp_acceptable
    )
    return {
        "path": [[int(x), int(y)] for x, y in path],
        "normalized_mean_cost": mean_cost,
        "path_length_ratio": float(path_length_ratio),
        "recording_length_ratio": float(recording_length_ratio),
        "non_diagonal_fraction": non_diagonal_fraction,
        "max_consecutive_warp_steps": int(max_consecutive_warp_steps),
        "features_informative": features_informative,
        "reliable": reliable,
        "status": (
            "usable; inspect warping diagnostics"
            if reliable else (
                "insufficient feature variation; alignment is not reliable"
                if not features_informative
                else "excessive local warping; alignment is not reliable"
                if not local_warp_acceptable
                else "low similarity or excessive time warp; inspect alignment"
            )
        ),
    }


def automatic_audio_alignment(samples_a, sample_rate_a, samples_b, sample_rate_b,
                              target_sample_rate=16000, hop_length=160):
    """MFCC-DTW alignment for speech audio; reliability is a normalized cost gate."""
    if (
        int(sample_rate_a) <= 0 or int(sample_rate_b) <= 0
        or int(target_sample_rate) <= 0 or int(hop_length) <= 0
    ):
        raise ValueError("Sample rates and hop length must be positive.")
    signals = []
    for samples, source_rate in ((samples_a, sample_rate_a), (samples_b, sample_rate_b)):
        signal = np.asarray(samples, dtype=np.float32)
        if signal.ndim > 1:
            signal = np.mean(signal, axis=1)
        if signal.size and np.max(np.abs(signal)) > 1.5:
            signal = signal / 32768.0
        if int(source_rate) != int(target_sample_rate):
            signal = librosa.resample(
                signal, orig_sr=int(source_rate), target_sr=int(target_sample_rate)
            )
        signals.append(signal)
    if any(signal.size < 1024 for signal in signals):
        raise ValueError("Both recordings need at least 64 ms of audio for alignment.")

    features = []
    for signal in signals:
        mfcc = librosa.feature.mfcc(
            y=signal,
            sr=int(target_sample_rate),
            n_mfcc=13,
            n_fft=1024,
            hop_length=int(hop_length),
        )
        features.append(mfcc.T)
    result = automatic_feature_alignment(features[0], features[1])
    result["anchors"] = [
        [float(pair[0] * hop_length / target_sample_rate),
         float(pair[1] * hop_length / target_sample_rate)]
        for pair in result["path"]
    ]
    result["feature"] = "13-coefficient MFCC"
    result["hop_seconds"] = float(hop_length / target_sample_rate)
    return result


def build_aligned_alternating_audio(samples_a, sample_rate_a, samples_b, sample_rate_b,
                                    anchors, separator_seconds=0.15):
    """Create alternating A/B segments with B time-stretched to anchor intervals."""
    if int(sample_rate_a) <= 0 or int(sample_rate_b) <= 0:
        raise ValueError("Both sample rates must be positive.")
    a = np.asarray(samples_a, dtype=np.float32)
    b = np.asarray(samples_b, dtype=np.float32)
    if a.ndim > 1:
        a = np.mean(a, axis=1)
    if b.ndim > 1:
        b = np.mean(b, axis=1)
    if a.size and np.max(np.abs(a)) > 1.5:
        a = a / 32768.0
    if b.size and np.max(np.abs(b)) > 1.5:
        b = b / 32768.0
    if int(sample_rate_a) != int(sample_rate_b):
        b = librosa.resample(b, orig_sr=int(sample_rate_b), target_sr=int(sample_rate_a))
    sr = int(sample_rate_a)
    duration_a, duration_b = len(a) / sr, len(b) / sr
    pairs = sorted((float(x), float(y)) for x, y in anchors)
    if len(pairs) < 2:
        raise ValueError("At least two alignment anchors are required for aligned playback.")
    if pairs[0][0] > 0 and pairs[0][1] > 0:
        pairs.insert(0, (0.0, 0.0))
    if pairs[-1][0] < duration_a and pairs[-1][1] < duration_b:
        pairs.append((duration_a, duration_b))
    manual_alignment_map([pair[0] for pair in pairs], pairs)

    silence = np.zeros(max(0, int(round(separator_seconds * sr))), dtype=np.float32)
    output = []
    for (a_start, b_start), (a_end, b_end) in zip(pairs, pairs[1:]):
        if a_end <= a_start or b_end <= b_start:
            continue
        start_a = max(0, int(round(a_start * sr)))
        end_a = min(len(a), int(round(a_end * sr)))
        start_b = max(0, int(round(b_start * sr)))
        end_b = min(len(b), int(round(b_end * sr)))
        a_segment = a[start_a:end_a]
        b_segment = b[start_b:end_b]
        if not len(a_segment) or not len(b_segment):
            continue
        rate = len(b_segment) / len(a_segment)
        if rate < 0.5 or rate > 2.0:
            raise ValueError(
                "An alignment interval needs more than 2x time stretching; adjust anchors."
            )
        aligned_b = librosa.effects.time_stretch(b_segment, rate=rate)
        if len(aligned_b) > len(a_segment):
            aligned_b = aligned_b[:len(a_segment)]
        elif len(aligned_b) < len(a_segment):
            aligned_b = np.pad(aligned_b, (0, len(a_segment) - len(aligned_b)))
        output.extend((a_segment, silence, aligned_b, silence))
    if not output:
        raise ValueError("Alignment anchors do not overlap usable audio.")
    return np.concatenate(output).astype(np.float32), sr


def group_recordings_by_session(recordings):
    """Group metadata rows by explicit practice session; legacy rows stay isolated."""
    groups = {}
    for index, recording in enumerate(recordings):
        session_id = recording.get("session_id")
        if not session_id:
            session_id = f"legacy:{recording.get('recording_id', index)}"
        groups.setdefault(str(session_id), []).append(recording)
    return groups


def summarize_repeatability(recordings, metric_keys=None):
    """Summarize within-session medians and between-session variability separately."""
    metric_keys = metric_keys or (
        "avg_pitch", "avg_res_pct",
        "brightness_voiced_median_hz", "brightness_whole_speech_median_hz",
        "brightness_relative_median_pct",
        "avg_f1", "avg_f2",
        "avg_hnr_db", "avg_cpp_db", "target_pct",
        "valid_frame_percentage", "resonance_consistency_pct",
    )
    groups = group_recordings_by_session(recordings)
    session_rows = []
    for session_id, entries in groups.items():
        metrics = {}
        for key in metric_keys:
            values = [
                float(item[key]) for item in entries
                if isinstance(item.get(key), (int, float)) and np.isfinite(item[key])
            ]
            if values:
                metrics[key] = float(np.median(values))
        condition_rows = [{
                "device": item.get("input_device_name", item.get("input_device_index")),
                "sample_rate": item.get("sample_rate"),
                "settings": item.get("processing_signature"),
                "calibration": item.get("calibration_version"),
                "brightness_mode": item.get("brightness_mode"),
            }
            for item in entries
        ]
        has_complete_conditions = all(
            condition.get("device") is not None
            and condition.get("sample_rate") is not None
            and condition.get("settings") is not None
            and condition.get("calibration") is not None
            for condition in condition_rows
        )
        signatures = {
            json.dumps(condition, sort_keys=True, default=str)
            for condition in condition_rows
        }
        valid_percentages = [
            float(item["valid_frame_percentage"]) for item in entries
            if isinstance(item.get("valid_frame_percentage"), (int, float))
        ]
        noise_floors = [
            float(item["noise_floor_dbfs"]) for item in entries
            if isinstance(item.get("noise_floor_dbfs"), (int, float))
        ]
        noise_stable = not noise_floors or max(noise_floors) - min(noise_floors) <= 6.0
        conditions_match = (
            len(signatures) == 1 and has_complete_conditions and noise_stable
        )
        session_rows.append({
            "session_id": session_id,
            "recording_count": len(entries),
            "metrics": metrics,
            "condition_signature": (
                next(iter(signatures))
                if conditions_match else None
            ),
            "conditions_consistent_within_session": conditions_match,
            "median_valid_frame_percentage": (
                float(np.median(valid_percentages)) if valid_percentages else None
            ),
            "median_noise_floor_dbfs": (
                float(np.median(noise_floors)) if noise_floors else None
            ),
        })

    condition_groups = {}
    for row in session_rows:
        if row["condition_signature"] is not None:
            condition_groups.setdefault(row["condition_signature"], []).append(row)
    between = {}
    for key in metric_keys:
        group_summaries = []
        for signature, rows in condition_groups.items():
            available_rows = [row for row in rows if key in row["metrics"]]
            known_noise = [
                row["median_noise_floor_dbfs"] for row in available_rows
                if row["median_noise_floor_dbfs"] is not None
            ]
            if known_noise:
                noise_center = float(np.median(known_noise))
                available_rows = [
                    row for row in available_rows
                    if row["median_noise_floor_dbfs"] is None
                    or abs(row["median_noise_floor_dbfs"] - noise_center) <= 6.0
                ]
            values = [row["metrics"][key] for row in available_rows]
            if len(values) < 2:
                continue
            median = float(np.median(values))
            group_summaries.append({
                "condition_signature": signature,
                "session_median": median,
                "between_session_mad": float(np.median(np.abs(np.asarray(values) - median))),
                "comparable_session_count": len(values),
                "noise_floor_filter_db": 6.0 if known_noise else None,
            })
        if group_summaries:
            group_medians = [summary["session_median"] for summary in group_summaries]
            median = float(np.median(group_medians))
            mad = float(np.median([
                summary["between_session_mad"] for summary in group_summaries
            ]))
            comparable_count = sum(
                summary["comparable_session_count"] for summary in group_summaries
            )
            between[key] = {
                "session_median": median,
                "between_session_mad": mad,
                "comparable_session_count": comparable_count,
                "condition_group_count": len(group_summaries),
                "condition_groups": group_summaries,
            }
    return {
        "sessions": session_rows,
        "between_session": between,
        "excluded_condition_mismatch_count": sum(
            1 for row in session_rows if row["condition_signature"] is None
        ),
    }


def validate_target_profile(profile):
    """Validate a named target profile without coupling it to calibration data."""
    if not isinstance(profile, dict) or not str(profile.get("name", "")).strip():
        raise ValueError("Target profile must have a non-empty name.")
    numeric_ranges = (
        "pitch", "resonance", "weight", "hnr", "cpp", "consistency", "target_percentage",
    )
    normalized = {"name": str(profile["name"]).strip()}
    for metric in numeric_ranges:
        bounds = profile.get(metric)
        if bounds is None:
            normalized[metric] = None
            continue
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or not all(_finite_or_none(value) is not None for value in bounds)):
            raise ValueError(f"{metric} target must be a pair of finite numbers or null.")
        lower, upper = map(float, bounds)
        if lower >= upper:
            raise ValueError(f"{metric} target minimum must be below its maximum.")
        normalized[metric] = [lower, upper]
    return normalized


def default_target_profile(settings):
    return validate_target_profile({
        "name": "Default",
        "pitch": [settings.get("target_pitch_min", 165), settings.get("target_pitch_max", 255)],
        "resonance": [settings.get("target_res_min", 5), settings.get("target_res_max", 20)],
        "weight": [settings.get("target_weight_min", -8), settings.get("target_weight_max", -1)],
        "hnr": None, "cpp": None, "consistency": None,
        "target_percentage": [0, 100],
    })


def load_target_profiles(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    profiles = data.get("profiles") if isinstance(data, dict) else None
    if not isinstance(profiles, list):
        raise ValueError("Target profile file must contain a 'profiles' array.")
    return [validate_target_profile(profile) for profile in profiles]


def save_target_profiles(path, profiles):
    normalized = [validate_target_profile(profile) for profile in profiles]
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"version": 1, "profiles": normalized}, handle, indent=2)


# ================= Pitch Pipe Synthesis =================

PITCH_PIPE_MODES = ("pulse", "hold", "drone")
PITCH_PIPE_TIMBRES = ("sine", "soft_harmonic")
PITCH_PIPE_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
SOFT_HARMONIC_WEIGHTS = ((1, 1.0), (2, 0.32), (3, 0.14), (4, 0.06), (5, 0.025))
PITCH_PIPE_MAX_PEAK = 0.95

_NOTE_OFFSETS = {
    "C": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
}


def midi_to_hz(midi_note):
    """Convert a MIDI note number (69 = A4 = 440 Hz) to frequency in Hz."""
    return float(440.0 * (2.0 ** ((float(midi_note) - 69.0) / 12.0)))


def hz_to_midi(freq_hz):
    """Convert frequency in Hz to fractional MIDI note number."""
    freq = float(freq_hz)
    if not np.isfinite(freq) or freq <= 0.0:
        raise ValueError("Frequency must be positive and finite.")
    return float(69.0 + 12.0 * np.log2(freq / 440.0))


def hz_to_note_name(freq_hz):
    """Return the nearest equal-temperament note name (e.g. 'A3') for freq_hz."""
    midi = int(round(hz_to_midi(freq_hz)))
    name = PITCH_PIPE_NOTE_NAMES[midi % 12]
    octave = (midi // 12) - 1
    return f"{name}{octave}"


def note_name_to_hz(note_name):
    """Parse a note string such as 'C4', 'F#3', or 'Bb3' into Hz."""
    text = str(note_name or "").strip()
    if len(text) < 2:
        raise ValueError(f"Invalid note name: {note_name!r}")
    idx = len(text) - 1
    while idx > 0 and (text[idx].isdigit() or text[idx] == "-"):
        idx -= 1
    if idx < 0 or idx >= len(text) - 1:
        raise ValueError(f"Invalid note name: {note_name!r}")
    # Handle negative octave like C-1 where '-' is part of octave
    if idx > 0 and text[idx] == "-":
        pitch_part = text[:idx]
        oct_part = text[idx:]
    else:
        pitch_part = text[: idx + 1]
        oct_part = text[idx + 1 :]
    offset = _NOTE_OFFSETS.get(pitch_part.upper())
    if offset is None:
        raise ValueError(f"Invalid pitch class in note name: {note_name!r}")
    try:
        octave = int(oct_part)
    except ValueError as exc:
        raise ValueError(f"Invalid octave in note name: {note_name!r}") from exc
    midi = (octave + 1) * 12 + offset
    return midi_to_hz(midi)


def apply_fade_envelope(samples, sample_rate, fade_in_ms=12.0, fade_out_ms=12.0):
    """Apply smooth raised-cosine fade-in and fade-out ramps to avoid clicks."""
    arr = np.asarray(samples, dtype=np.float64).copy()
    if arr.size == 0 or float(sample_rate) <= 0:
        return arr.astype(np.float32)

    sr = float(sample_rate)
    n_in = int(round(max(0.0, float(fade_in_ms)) * sr / 1000.0))
    n_out = int(round(max(0.0, float(fade_out_ms)) * sr / 1000.0))
    if float(fade_in_ms) > 0.0 and arr.size >= 4:
        n_in = max(2, n_in)
    if float(fade_out_ms) > 0.0 and arr.size >= 4:
        n_out = max(2, n_out)

    total_fade = n_in + n_out
    if total_fade > arr.size and total_fade > 0:
        scale = arr.size / float(total_fade)
        n_in = int(np.floor(n_in * scale))
        n_out = int(np.floor(n_out * scale))

    if n_in >= 2:
        ramp_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n_in, endpoint=True)))
        arr[:n_in] *= ramp_in
    elif n_in == 1:
        arr[0] = 0.0

    if n_out >= 2:
        ramp_out = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, n_out, endpoint=True)))
        arr[-n_out:] *= ramp_out
    elif n_out == 1:
        arr[-1] = 0.0

    return arr.astype(np.float32)


def _synthesize_waveform_from_phase(
    phases,
    timbre="sine",
    amplitude=0.35,
    sample_rate=44100,
    max_fundamental_hz=None,
):
    """Synthesize normalized pure-sine or soft-harmonic waveform from phase array."""
    if timbre not in PITCH_PIPE_TIMBRES:
        raise ValueError(f"Unsupported pitch pipe timbre: {timbre!r}")
    phase_arr = np.asarray(phases, dtype=np.float64)
    if phase_arr.size == 0:
        return np.zeros(0, dtype=np.float32)

    if timbre == "sine":
        wave = np.sin(phase_arr)
    else:
        wave = np.zeros_like(phase_arr, dtype=np.float64)
        nyquist_guard = 0.45 * float(sample_rate)
        weight_sum = 0.0
        for harmonic, weight in SOFT_HARMONIC_WEIGHTS:
            if max_fundamental_hz is not None and harmonic * float(max_fundamental_hz) >= nyquist_guard:
                continue
            wave += float(weight) * np.sin(float(harmonic) * phase_arr)
            weight_sum += float(weight)
        if weight_sum > 0.0:
            wave /= weight_sum

    amp = float(np.clip(float(amplitude), 0.0, PITCH_PIPE_MAX_PEAK))
    wave *= amp
    peak = float(np.max(np.abs(wave))) if wave.size else 0.0
    if peak > PITCH_PIPE_MAX_PEAK:
        wave *= PITCH_PIPE_MAX_PEAK / peak
    return wave.astype(np.float32)


def synthesize_pitch_pipe_tone(
    freq_hz,
    duration_s=1.0,
    sample_rate=44100,
    timbre="sine",
    amplitude=0.35,
    fade_ms=12.0,
):
    """Synthesize a click-free reference tone at freq_hz."""
    freq = float(freq_hz)
    dur = float(duration_s)
    sr = int(sample_rate)
    if not np.isfinite(freq) or freq <= 0.0:
        raise ValueError("Frequency must be positive and finite.")
    if not np.isfinite(dur) or dur <= 0.0:
        raise ValueError("Duration must be positive and finite.")
    if sr <= 0:
        raise ValueError("Sample rate must be positive.")

    n_samples = max(1, int(round(dur * sr)))
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    phases = 2.0 * np.pi * freq * t
    wave = _synthesize_waveform_from_phase(
        phases,
        timbre=timbre,
        amplitude=amplitude,
        sample_rate=sr,
        max_fundamental_hz=freq,
    )
    return apply_fade_envelope(wave, sr, fade_in_ms=fade_ms, fade_out_ms=fade_ms)


def synthesize_pitch_pipe_glide(
    target_freq_hz,
    start_freq_hz=None,
    glide_s=0.5,
    hold_s=0.8,
    sample_rate=44100,
    timbre="sine",
    amplitude=0.35,
    fade_ms=12.0,
):
    """Synthesize a smooth log-frequency pitch glide into target_freq_hz followed by hold."""
    target_f = float(target_freq_hz)
    sr = int(sample_rate)
    if not np.isfinite(target_f) or target_f <= 0.0:
        raise ValueError("Target frequency must be positive and finite.")
    if sr <= 0:
        raise ValueError("Sample rate must be positive.")

    if start_freq_hz is None:
        start_f = max(50.0, target_f * (2.0 ** (-4.5 / 12.0)))
    else:
        start_f = float(start_freq_hz)
        if not np.isfinite(start_f) or start_f <= 0.0:
            raise ValueError("Start frequency must be positive and finite.")

    n_glide = max(1, int(round(max(0.05, float(glide_s)) * sr)))
    n_hold = max(1, int(round(max(0.05, float(hold_s)) * sr)))
    s = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, n_glide, endpoint=False))
    glide_freqs = np.exp(np.log(start_f) + s * (np.log(target_f) - np.log(start_f)))
    hold_freqs = np.full(n_hold, target_f, dtype=np.float64)
    inst_freqs = np.concatenate((glide_freqs, hold_freqs))

    dphase = 2.0 * np.pi * inst_freqs / float(sr)
    phases = np.cumsum(dphase) - dphase[0]
    wave = _synthesize_waveform_from_phase(
        phases,
        timbre=timbre,
        amplitude=amplitude,
        sample_rate=sr,
        max_fundamental_hz=max(start_f, target_f),
    )
    return apply_fade_envelope(wave, sr, fade_in_ms=fade_ms, fade_out_ms=fade_ms)


def synthesize_pitch_pipe_chunk(
    freq_hz,
    num_frames,
    sample_rate=44100,
    phase=0.0,
    timbre="sine",
    amplitude=0.35,
    prev_freq_hz=None,
):
    """Generate a phase-continuous pitch-pipe audio chunk and return (samples, next_phase)."""
    freq = float(freq_hz)
    n_frames = int(num_frames)
    sr = int(sample_rate)
    if not np.isfinite(freq) or freq <= 0.0:
        raise ValueError("Frequency must be positive and finite.")
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32), float(phase)
    if sr <= 0:
        raise ValueError("Sample rate must be positive.")

    if (
        prev_freq_hz is not None
        and np.isfinite(prev_freq_hz)
        and float(prev_freq_hz) > 0.0
        and abs(float(prev_freq_hz) - freq) > 1e-3
    ):
        inst_freqs = np.geomspace(float(prev_freq_hz), freq, n_frames)
        max_f = max(float(prev_freq_hz), freq)
    else:
        inst_freqs = np.full(n_frames, freq, dtype=np.float64)
        max_f = freq

    dphase = 2.0 * np.pi * inst_freqs / float(sr)
    phases = float(phase) + np.cumsum(dphase) - dphase[0]
    next_phase = float((phases[-1] + dphase[-1]) % (2.0 * np.pi))
    wave = _synthesize_waveform_from_phase(
        phases,
        timbre=timbre,
        amplitude=amplitude,
        sample_rate=sr,
        max_fundamental_hz=max_f,
    )
    return wave, next_phase


# ================= Incremental Live Spectrogram & Live DSP =================


class IncrementalSpectrogramBuffer:
    """Pre-allocated float32 STFT spectrogram ring buffer updated incrementally per chunk."""

    def __init__(
        self,
        sample_rate,
        display_seconds,
        n_fft=2048,
        hop_length=512,
        max_freq=4000.0,
        floor_db=-80.0,
    ):
        self.sample_rate = max(1, int(round(float(sample_rate))))
        self.display_seconds = max(0.5, float(display_seconds))
        self.n_fft = max(64, int(n_fft))
        self.hop_length = max(1, min(self.n_fft - 1, int(hop_length)))
        self.max_freq = max(100.0, float(max_freq))
        self.floor_db = float(floor_db)

        self.n_freq_bins = min(
            self.n_fft // 2 + 1,
            max(2, int(self.max_freq / (self.sample_rate / float(self.n_fft))) + 1),
        )
        self.n_time_cols = max(
            1,
            int(round(self.display_seconds * self.sample_rate / float(self.hop_length))),
        )
        self.buffer = np.full(
            (self.n_freq_bins, self.n_time_cols), self.floor_db, dtype=np.float32
        )
        self._window = np.hanning(self.n_fft).astype(np.float32)
        self._inv_scale = np.float32(1.0 / (self.n_fft * 0.5))
        self._tail = np.zeros(0, dtype=np.float32)

    def reset(self):
        self.buffer.fill(self.floor_db)
        self._tail = np.zeros(0, dtype=np.float32)

    def reconfigure(
        self,
        sample_rate=None,
        display_seconds=None,
        n_fft=None,
        hop_length=None,
        max_freq=None,
    ):
        sr = self.sample_rate if sample_rate is None else max(1, int(round(float(sample_rate))))
        disp = self.display_seconds if display_seconds is None else max(0.5, float(display_seconds))
        nfft = self.n_fft if n_fft is None else max(64, int(n_fft))
        hop = self.hop_length if hop_length is None else max(1, min(nfft - 1, int(hop_length)))
        mfreq = self.max_freq if max_freq is None else max(100.0, float(max_freq))

        if (
            sr == self.sample_rate
            and disp == self.display_seconds
            and nfft == self.n_fft
            and hop == self.hop_length
            and mfreq == self.max_freq
        ):
            return False

        only_disp_changed = (
            sr == self.sample_rate
            and nfft == self.n_fft
            and hop == self.hop_length
            and mfreq == self.max_freq
        )
        old_buf = self.buffer
        old_tail = self._tail
        self.__init__(
            sr,
            disp,
            n_fft=nfft,
            hop_length=hop,
            max_freq=mfreq,
            floor_db=self.floor_db,
        )
        if only_disp_changed and old_buf.shape[0] == self.n_freq_bins:
            copy_cols = min(old_buf.shape[1], self.n_time_cols)
            if copy_cols > 0:
                self.buffer[:, -copy_cols:] = old_buf[:, -copy_cols:]
            self._tail = old_tail
        return True

    def append_audio(self, samples):
        """Compute FFT only for newly arrived audio and shift ring buffer in-place."""
        if samples is None:
            return 0
        arr = np.asarray(samples).reshape(-1)
        if arr.size == 0:
            return 0
        if np.issubdtype(arr.dtype, np.integer):
            chunk = arr.astype(np.float32) * np.float32(1.0 / 32768.0)
        else:
            chunk = np.asarray(arr, dtype=np.float32)

        if self._tail.size > 0:
            combined = np.concatenate((self._tail, chunk))
        else:
            combined = chunk

        if combined.size < self.n_fft:
            self._tail = combined.copy()
            return 0

        k = 1 + (combined.size - self.n_fft) // self.hop_length
        frames = np.lib.stride_tricks.sliding_window_view(combined, self.n_fft)[
            :: self.hop_length
        ][:k]
        windowed = frames * self._window
        spec = np.fft.rfft(windowed, axis=1)[:, : self.n_freq_bins]
        mag = np.abs(spec) * self._inv_scale
        cols_db = (20.0 * np.log10(np.maximum(mag, 1e-6))).astype(np.float32).T

        if k >= self.n_time_cols:
            self.buffer[:, :] = cols_db[:, -self.n_time_cols :]
        else:
            self.buffer[:, :-k] = self.buffer[:, k:]
            self.buffer[:, -k:] = cols_db

        consumed = k * self.hop_length
        self._tail = combined[consumed:].copy()
        return int(k)


def _compute_live_voice_spectrum_metrics(window, pitch_hz, sample_rate):
    """Compute (weight_db, h1_h2_db, cpp_db) for a voiced frame without recomputing brightness."""
    arr = np.asarray(window, dtype=np.float64).reshape(-1)
    if arr.size < 64 or sample_rate <= 0 or not np.all(np.isfinite(arr)):
        return None, None, None

    x_dc = arr - float(np.mean(arr))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x_dc))))) if x_dc.size > 1 else 0.0
    if zcr > 0.20:
        return None, None, None

    spectrum = np.abs(np.fft.rfft(x_dc * np.hanning(len(x_dc))))
    freqs = np.fft.rfftfreq(len(x_dc), d=1.0 / sample_rate)
    cpp_db = compute_cpp(spectrum, sample_rate)

    weight_db = None
    h1_h2_db = None
    pitch_val = _finite_or_none(pitch_hz)
    if pitch_val is not None and pitch_val > 0.0:
        h1_mask = (freqs >= pitch_val * 0.85) & (freqs <= pitch_val * 1.15)
        h2_mask = (freqs >= pitch_val * 1.8) & (freqs <= pitch_val * 2.2)
        upper_low = max(pitch_val * 1.8, 300.0)
        upper_mask = (freqs >= upper_low) & (freqs <= 2500.0)

        if np.any(h1_mask):
            h1_amp = float(np.max(spectrum[h1_mask]))
            if h1_amp > 1e-6:
                if np.any(upper_mask):
                    upper_amp = float(np.sqrt(np.mean(spectrum[upper_mask] ** 2)))
                    if upper_amp > 1e-6:
                        weight_db = float(20.0 * np.log10(upper_amp / h1_amp))
                if np.any(h2_mask):
                    h2_amp = float(np.max(spectrum[h2_mask]))
                    if h2_amp > 1e-6:
                        h1_h2_db = float(20.0 * np.log10(h1_amp / h2_amp))
    return weight_db, h1_h2_db, cpp_db


def analyze_live_frame(audio_window, config):
    """Run stateless single-frame live DSP (pitch, HNR, brightness, formants) off the UI thread."""
    sr = int(config.get("sample_rate", 44100))
    frame_len = max(
        512,
        int(round(sr * float(config.get("analysis_frame_ms", 46)) / 1000.0)),
    )
    arr = np.asarray(audio_window).reshape(-1)
    if arr.size < frame_len:
        return {"status": "short"}

    p_min = float(config.get("pitch_min", 65.0))
    p_max = float(config.get("pitch_max", 450.0))
    noise_gate = max(float(config.get("noise_gate_rms", 0.012)), 1e-4)

    if np.issubdtype(arr.dtype, np.integer):
        scale = np.float32(1.0 / 32768.0)
        b_window = arr[-frame_len:].astype(np.float32) * scale
        pitch_win_len = recommended_pitch_window_length(sr, p_min)
        yin_len = min(arr.size, max(frame_len, pitch_win_len))
        window = arr[-yin_len:].astype(np.float32) * scale
    else:
        b_window = np.asarray(arr[-frame_len:], dtype=np.float32)
        pitch_win_len = recommended_pitch_window_length(sr, p_min)
        yin_len = min(arr.size, max(frame_len, pitch_win_len))
        window = np.asarray(arr[-yin_len:], dtype=np.float32)

    rms = float(np.sqrt(np.mean(b_window ** 2)))
    loudness_dbfs = float(20.0 * np.log10(max(rms, 1e-6)))
    if rms < noise_gate:
        return {
            "status": "silence",
            "rms": rms,
            "loudness_dbfs": loudness_dbfs,
        }

    fmin_hz = float(config.get("brightness_min_hz", DEFAULT_BRIGHTNESS_MIN_HZ))
    fmax_hz = float(config.get("brightness_max_hz", DEFAULT_BRIGHTNESS_MAX_HZ))
    b_mode = str(config.get("brightness_mode", BRIGHTNESS_MODE_VOICED))
    min_pq = float(config.get("minimum_pitch_reliability", 0.35))
    min_fq = float(config.get("minimum_formant_reliability", 0.35))

    praat_res = None
    if window.size >= 2048 and HAS_PARSELMOUTH:
        praat_res = extract_live_praat_features(
            window,
            sr,
            pitch_min=p_min,
            pitch_max=p_max,
            formant_ceiling=float(config.get("formant_ceiling", 5500.0)),
            time_step=float(config.get("formant_time_step_ms", 20)) / 1000.0,
            max_number_of_formants=float(config.get("formant_count", 5)),
            window_length=float(config.get("formant_window_ms", 25)) / 1000.0,
            pre_emphasis_from=float(config.get("formant_pre_emphasis_hz", 50)),
            extract_pitch=True,
            extract_hnr=True,
            extract_formants=True,
            rms_dbfs=loudness_dbfs,
        )

    cand_pitch = None
    hnr_db = praat_res["hnr_db"] if praat_res is not None else None
    periodicity = praat_res["periodicity"] if praat_res is not None else None
    pitch_quality = None
    weight_db = None
    h1_h2_db = None
    cpp_db = None

    if window.size >= 2048:
        raw_pitch = praat_res["pitch_hz"] if praat_res is not None else None
        if raw_pitch is None:
            raw_pitch = estimate_pitch_yin(window, sr, p_min, p_max)
        cand_pitch, _ = refine_pitch_candidate(window, raw_pitch, sr, (p_min, p_max))
        if cand_pitch is not None:
            if hnr_db is None:
                hnr_db, loudness_dbfs = compute_breathiness_metrics(window, cand_pitch, sr)
            else:
                win_rms = float(np.sqrt(np.mean(window ** 2)))
                loudness_dbfs = float(20.0 * np.log10(max(win_rms, 1e-6)))
            periodicity = periodicity_from_hnr(hnr_db)
            pitch_quality, _ = pitch_reliability(
                cand_pitch,
                periodicity=periodicity,
                rms_dbfs=loudness_dbfs,
                pitch_range=(p_min, p_max),
            )
            weight_db, h1_h2_db, cpp_db = _compute_live_voice_spectrum_metrics(
                b_window, cand_pitch, sr
            )

    plausible_voiced = bool(
        cand_pitch is not None
        and (pitch_quality is None or pitch_quality >= min_pq)
        and (cpp_db is None or cpp_db >= 0.40)
    )
    b_res = compute_frame_brightness(
        b_window,
        sr,
        fmin_hz=fmin_hz,
        fmax_hz=fmax_hz,
        noise_gate_rms=noise_gate,
        pitch_hz=cand_pitch if plausible_voiced else None,
        hnr_db=hnr_db,
        voiced=plausible_voiced,
        speech_active=True,
        mode=b_mode,
        formant_profile=None,
    )

    eff_periodicity = periodicity if periodicity is not None else b_res.get("periodicity")
    voiced_for_formants = bool(
        plausible_voiced
        or (b_res["valid"] and eff_periodicity is not None and eff_periodicity >= 0.45)
    )
    missing_formants = (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
    formant_profile = missing_formants
    f1 = f2 = f3 = np.nan
    per_formant_quality = {"f1": 0.0, "f2": 0.0, "f3": 0.0}
    corrected_h1_h2_db = None

    if voiced_for_formants and praat_res is not None:
        formant_profile = praat_res["formant_profile"]
        f1, f2, f3 = formant_profile[0], formant_profile[2], formant_profile[4]
        per_formant_quality, _ = formant_reliability_by_formant(
            formant_profile,
            periodicity=eff_periodicity,
            rms_dbfs=loudness_dbfs,
        )
        if per_formant_quality["f1"] < min_fq:
            f1 = np.nan
        if per_formant_quality["f2"] < min_fq:
            f2 = np.nan
        if per_formant_quality["f3"] < min_fq:
            f3 = np.nan
        if (
            cand_pitch is not None
            and per_formant_quality["f1"] >= min_fq
            and per_formant_quality["f2"] >= min_fq
        ):
            corrected_h1_h2_db = compute_corrected_h1_h2(
                b_window, cand_pitch, sr, formant_profile
            )

    return {
        "status": "ok",
        "rms": rms,
        "loudness_dbfs": loudness_dbfs,
        "cand_pitch": cand_pitch,
        "pitch_quality": pitch_quality,
        "hnr_db": hnr_db,
        "periodicity": periodicity,
        "weight_db": weight_db,
        "h1_h2_db": h1_h2_db,
        "cpp_db": cpp_db,
        "corrected_h1_h2_db": corrected_h1_h2_db,
        "b_res": b_res,
        "formant_profile": formant_profile,
        "f1": f1,
        "f2": f2,
        "f3": f3,
        "per_formant_quality": per_formant_quality,
        "voiced_for_formants": voiced_for_formants,
    }


