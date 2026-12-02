"""Descriptive coupling analysis over already-analyzed clip measurements."""

import math

import numpy as np


MIN_COUPLING_FRAMES = 20


def _finite(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _average_ranks(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end
    return ranks


def coupling_statistics(x_values, y_values, minimum_frames=MIN_COUPLING_FRAMES):
    """Return descriptive Spearman/linear summaries only with enough valid frames."""
    pairs = [
        (_finite(x), _finite(y))
        for x, y in zip(x_values, y_values)
    ]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    x = np.asarray([pair[0] for pair in pairs], dtype=np.float64)
    y = np.asarray([pair[1] for pair in pairs], dtype=np.float64)
    result = {
        "n": int(x.size),
        "spearman_rho": None,
        "linear_slope": None,
        "linear_intercept": None,
        "status": "insufficient valid frames",
    }
    if x.size < int(minimum_frames):
        return result
    xr, yr = _average_ranks(x), _average_ranks(y)
    if np.std(xr) > 0 and np.std(yr) > 0:
        result["spearman_rho"] = float(np.corrcoef(xr, yr)[0, 1])
    if np.ptp(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        result["linear_slope"] = float(slope)
        result["linear_intercept"] = float(intercept)
    result["status"] = "descriptive association; not a clinical or causal measure"
    return result


def coupling_frames(frames):
    """Apply independent quality gates for corrected weight and voiced loudness."""
    weight_x, weight_y = [], []
    loudness_x, loudness_y = [], []
    counts = {
        "input_frames": 0,
        "weight_valid_frames": 0,
        "loudness_valid_frames": 0,
        "missing_corrected_weight": 0,
        "missing_pitch_or_loudness": 0,
    }
    for frame in frames if isinstance(frames, (list, tuple)) else ():
        if not isinstance(frame, dict):
            continue
        counts["input_frames"] += 1
        pitch = _finite(frame.get("f0_hz"))
        voiced = bool(frame.get("voiced"))
        pitch_valid = (
            voiced and pitch is not None and pitch > 0
            and bool(frame.get("validity"))
        )
        corrected_weight = _finite(frame.get("h1_h2_star_db"))
        weight_valid = (
            pitch_valid
            and bool(frame.get("h1_h2_star_valid"))
            and bool(frame.get("formant_valid"))
            and corrected_weight is not None
        )
        if weight_valid:
            weight_x.append(pitch)
            weight_y.append(corrected_weight)
            counts["weight_valid_frames"] += 1
        else:
            counts["missing_corrected_weight"] += 1

        loudness = _finite(frame.get("loudness_dbfs"))
        if pitch_valid and loudness is not None:
            loudness_x.append(pitch)
            loudness_y.append(loudness)
            counts["loudness_valid_frames"] += 1
        else:
            counts["missing_pitch_or_loudness"] += 1

    return {
        "weight": {
            "pitch_hz": weight_x,
            "h1_h2_star_db": weight_y,
            **coupling_statistics(weight_x, weight_y),
        },
        "loudness": {
            "pitch_hz": loudness_x,
            "loudness_dbfs": loudness_y,
            **coupling_statistics(loudness_x, loudness_y),
        },
        "counts": counts,
    }


def frames_from_clip_entries(entries, include_excluded=False):
    frames = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        metadata = entry.get("stats") or {}
        if not include_excluded and metadata.get("exclude_from_trends", False):
            continue
        clip_frames = metadata.get("measurement_frames")
        if isinstance(clip_frames, list):
            frames.extend(frame for frame in clip_frames if isinstance(frame, dict))
    return frames
