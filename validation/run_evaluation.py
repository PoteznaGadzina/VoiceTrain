"""Reproducible synthetic validation plus explicitly supplied external references."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, lfilter, sosfilt
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import dsp  # noqa: E402


MANIFEST_PATH = Path(__file__).with_name("dataset_manifest.json")
SAMPLE_RATE = 16000
FRAME_LENGTH = 2048
HOP_LENGTH = 256
PITCH_TOLERANCE_HZ = 5.0
FORMANT_TOLERANCES_HZ = {"f1": 150.0, "f2": 400.0, "f3": 400.0}
FORMANT_ANALYSIS_CEILING_HZ = 5500.0
DEFAULT_RELIABILITY_THRESHOLD = 0.35


def summarize_errors(errors):
    finite = np.asarray(errors, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return {
            "count": 0,
            "median_absolute_error": None,
            "mean_absolute_error": None,
            "rmse": None,
            "p90_absolute_error": None,
            "p95_absolute_error": None,
        }
    return {
        "count": int(finite.size),
        "median_absolute_error": float(np.median(finite)),
        "mean_absolute_error": float(np.mean(finite)),
        "rmse": float(np.sqrt(np.mean(np.square(finite)))),
        "p90_absolute_error": float(np.percentile(finite, 90)),
        "p95_absolute_error": float(np.percentile(finite, 95)),
    }


def acceptance_metrics(scores, errors, tolerance, threshold):
    scores = np.asarray(scores, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    valid = np.isfinite(scores) & np.isfinite(errors)
    accepted = scores[valid] >= threshold
    accurate = np.abs(errors[valid]) <= tolerance
    true_accept = int(np.sum(accepted & accurate))
    false_accept = int(np.sum(accepted & ~accurate))
    false_reject = int(np.sum(~accepted & accurate))
    precision = true_accept / (true_accept + false_accept) if true_accept + false_accept else None
    recall = true_accept / (true_accept + false_reject) if true_accept + false_reject else None
    return {
        "threshold": float(threshold),
        "tolerance_hz": float(tolerance),
        "accepted_count": int(np.sum(accepted)),
        "false_accept_count": false_accept,
        "unnecessary_rejection_count": false_reject,
        "precision": precision,
        "recall": recall,
    }


def score_distribution_by_accuracy(observations, tolerance):
    result = {}
    for label, predicate in (
        ("within_tolerance", lambda error: error <= tolerance),
        ("outside_tolerance", lambda error: error > tolerance),
    ):
        scores = [
            item["heuristic_score"] for item in observations
            if item["absolute_error_hz"] is not None
            and predicate(item["absolute_error_hz"])
        ]
        result[label] = {
            "count": len(scores),
            "median_score": float(np.median(scores)) if scores else None,
            "p10_score": float(np.percentile(scores, 10)) if scores else None,
            "p90_score": float(np.percentile(scores, 90)) if scores else None,
        }
    return result


def score_error_bins(observations, tolerance):
    bins = []
    for lower in np.arange(0.0, 1.0, 0.2):
        group = [
            item for item in observations
            if item["absolute_error_hz"] is not None
            and lower <= item["heuristic_score"] < lower + 0.2
        ]
        if group:
            bins.append({
                "score_midpoint": float(lower + 0.1),
                "count": len(group),
                "within_tolerance_fraction": float(np.mean([
                    item["absolute_error_hz"] <= tolerance for item in group
                ])),
            })
    return bins


def select_development_threshold(observations, tolerance, default_threshold):
    if not observations:
        return default_threshold
    best_threshold = default_threshold
    best_f1 = -1.0
    for threshold in np.linspace(0.0, 1.0, 101):
        candidate = acceptance_metrics(
            [item["heuristic_score"] for item in observations],
            [item["absolute_error_hz"] for item in observations],
            tolerance,
            threshold,
        )
        precision, recall = candidate["precision"], candidate["recall"]
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall else 0.0
        )
        if f1 > best_f1:
            best_f1, best_threshold = f1, float(threshold)
    return best_threshold


def _record(record_id, kind, split, conditions, reference):
    return {
        "recording_id": record_id,
        "data_origin": "synthetic",
        "source": "VoiceTrain procedural signal generator",
        "license": "Original procedurally generated signal; no third-party content.",
        "recording_conditions": conditions,
        "reference_annotations": reference,
        "available_ground_truth_measurements": list(reference),
        "evaluation_split": split,
        "kind": kind,
    }


def _harmonic_signal(f0, rng, snr_db=None, noise_only_dbfs=None):
    time = np.arange(int(SAMPLE_RATE * 0.8), dtype=np.float64) / SAMPLE_RATE
    if noise_only_dbfs is not None:
        noise_rms = 10.0 ** (noise_only_dbfs / 20.0)
        return rng.normal(scale=noise_rms, size=time.size)
    signal = sum(
        (1.0 / harmonic) * np.sin(2.0 * np.pi * f0 * harmonic * time)
        for harmonic in range(1, min(int((SAMPLE_RATE / 2) // f0), 18) + 1)
    )
    signal *= 0.1 / max(float(np.max(np.abs(signal))), 1e-12)
    if snr_db is not None:
        rms = float(np.sqrt(np.mean(signal**2)))
        signal += rng.normal(scale=rms / (10.0 ** (snr_db / 20.0)), size=time.size)
    return signal


def _source_filter_signal(formants, f0, snr_db, device_response, rng):
    count = int(SAMPLE_RATE * 0.8)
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
    signal *= 0.1 / max(peak, 1e-12)
    if device_response == "lowpass_4khz":
        signal = sosfilt(butter(3, 4000, fs=SAMPLE_RATE, output="sos"), signal)
    rms = float(np.sqrt(np.mean(signal**2)))
    signal += rng.normal(
        scale=rms / (10.0 ** (snr_db / 20.0)), size=count
    )
    return signal


def _stage41_pitch_signal(case, rng):
    duration = float(case["duration_s"])
    sample_count = int(round(SAMPLE_RATE * duration))
    time = np.arange(sample_count, dtype=np.float64) / SAMPLE_RATE
    trajectory = np.full(sample_count, float(case.get("f0_hz", 0.0)))
    transition_segments = case.get("transition_segments")
    if transition_segments:
        for segment in transition_segments:
            start = float(segment["start_s"])
            end = float(segment["end_s"])
            left = max(0, int(round(start * SAMPLE_RATE)))
            right = min(sample_count, int(round(end * SAMPLE_RATE)))
            if right <= left:
                continue
            start_f0 = float(segment.get("f0_start_hz", segment.get("f0_hz")))
            end_f0 = float(segment.get("f0_end_hz", start_f0))
            trajectory[left:right] = np.linspace(
                start_f0, end_f0, right - left, endpoint=False
            )
    phase = 2.0 * np.pi * np.cumsum(trajectory) / SAMPLE_RATE
    tilt = float(case["spectral_tilt"])
    harmonic_count = min(
        24, int((SAMPLE_RATE / 2.0) // float(np.max(trajectory)))
    )
    signal = np.zeros(sample_count, dtype=np.float64)
    for harmonic in range(1, harmonic_count + 1):
        amplitude = harmonic ** -tilt
        if case.get("harmonic_profile") == "weak_fundamental" and harmonic == 1:
            amplitude *= 0.1
        signal += amplitude * np.sin(
            harmonic * phase + rng.uniform(-np.pi, np.pi)
        )
    signal *= 0.1 / max(float(np.max(np.abs(signal))), 1e-12)
    leading_silence = float(case.get("leading_silence_s", 0.0))
    prefix = np.zeros(int(round(leading_silence * SAMPLE_RATE)))
    output = np.concatenate((prefix, signal))
    rms = float(np.sqrt(np.mean(signal**2)))
    snr_db = float(case["snr_db"])
    output += rng.normal(
        scale=rms / (10.0 ** (snr_db / 20.0)), size=output.size
    )
    return output


def generate_dataset(manifest):
    rng = np.random.default_rng(manifest["generation"]["random_seed"])
    records = []
    pitch_design = manifest["generation"]["pitch"]
    for f0 in pitch_design["fundamentals_hz"]:
        split = "development" if f0 <= 125 else "evaluation"
        pitch_range = (
            "low" if f0 < 100 else "typical" if f0 < 200
            else "high" if f0 < 350 else "very_high"
        )
        for snr in pitch_design["snr_db"]:
            record_id = f"pitch-{f0}hz-{snr}db"
            records.append((
                _record(
                    record_id, "pitch", split,
                    {
                        "f0_range": pitch_range,
                        "reference_f0_hz": float(f0),
                        "snr_db": snr,
                        "device": "synthetic_flat",
                    },
                    {"f0_hz": float(f0), "voiced": True},
                ),
                _harmonic_signal(float(f0), rng, snr_db=float(snr)),
            ))
    stage41_pitch = manifest["generation"].get("stage41_pitch", {})
    profile_items = list(stage41_pitch.get("spectral_tilts", {}).items())
    durations = stage41_pitch.get("durations_s", [0.8])
    leading_silences = stage41_pitch.get("leading_silence_s", [0.0])
    for split, f0_values in (
        ("development", stage41_pitch.get("development_fundamentals_hz", [])),
        ("evaluation", stage41_pitch.get("evaluation_fundamentals_hz", [])),
    ):
        for f0_index, f0 in enumerate(f0_values):
            for profile_index, (profile_name, tilt) in enumerate(profile_items):
                for snr_index, snr in enumerate(stage41_pitch.get("snr_db", [])):
                    case = {
                        "f0_hz": float(f0),
                        "duration_s": float(
                            durations[(f0_index + profile_index + snr_index) % len(durations)]
                        ),
                        "leading_silence_s": float(
                            leading_silences[(f0_index + profile_index) % len(leading_silences)]
                        ),
                        "spectral_tilt": float(tilt),
                        "harmonic_profile": profile_name,
                        "snr_db": float(snr),
                    }
                    pitch_range = (
                        "low" if f0 < 100 else "typical" if f0 < 200
                        else "high" if f0 < 350 else "very_high"
                    )
                    record_id = (
                        f"stage41-pitch-{split}-{f0}hz-{profile_name}-{snr}db"
                    )
                    start = case["leading_silence_s"]
                    records.append((
                        _record(
                            record_id, "pitch", split,
                            {
                                "f0_range": pitch_range,
                                "reference_f0_hz": float(f0),
                                "snr_db": float(snr),
                                "device": "synthetic_flat",
                                "spectral_tilt": float(tilt),
                                "harmonic_profile": profile_name,
                                "duration_s": case["duration_s"],
                                "leading_silence_s": start,
                            },
                            {
                                "segments": [{
                                    "start_s": start,
                                    "end_s": start + case["duration_s"],
                                    "f0_hz": float(f0),
                                    "voiced": True,
                                }],
                                "annotation_method": "Exact synthetic oscillator fundamental.",
                            },
                        ),
                        _stage41_pitch_signal(case, rng),
                    ))

    for transition_index, transition in enumerate(
        stage41_pitch.get("transition_cases", [])
    ):
        duration = float(transition["duration_s"])
        start_f0 = float(transition["start_f0_hz"])
        end_f0 = float(transition["end_f0_hz"])
        transition_type = transition["transition"]
        if transition_type == "gradual":
            trajectory_segments = [{
                "start_s": 0.0,
                "end_s": duration,
                "f0_start_hz": start_f0,
                "f0_end_hz": end_f0,
            }]
            reference_segments = [{
                "start_s": 0.0,
                "end_s": duration,
                "f0_start_hz": start_f0,
                "f0_end_hz": end_f0,
                "voiced": True,
            }]
        else:
            midpoint = duration / 2.0
            trajectory_segments = [
                {"start_s": 0.0, "end_s": midpoint, "f0_hz": start_f0},
                {"start_s": midpoint, "end_s": duration, "f0_hz": end_f0},
            ]
            reference_segments = [
                {"start_s": 0.0, "end_s": midpoint, "f0_hz": start_f0, "voiced": True},
                {"start_s": midpoint, "end_s": duration, "f0_hz": end_f0, "voiced": True},
            ]
        case = {
            "duration_s": duration,
            "transition_segments": trajectory_segments,
            "spectral_tilt": 1.0,
            "snr_db": 10.0,
        }
        split = transition["split"]
        records.append((
            _record(
                f"stage41-pitch-transition-{transition_index}-{transition_type}",
                "pitch", split,
                {
                    "f0_range": "transition",
                    "snr_db": case["snr_db"],
                    "device": "synthetic_flat",
                    "transition": transition_type,
                    "duration_s": duration,
                },
                {
                    "segments": reference_segments,
                    "annotation_method": "Exact synthetic oscillator trajectory.",
                },
            ),
            _stage41_pitch_signal(case, rng),
        ))

    for noise_dbfs in pitch_design["unvoiced_noise_snr_dbfs"]:
        record_id = f"unvoiced-noise-{noise_dbfs}dbfs"
        records.append((
            _record(
                record_id, "pitch", "evaluation",
                {"f0_range": "unvoiced", "noise_dbfs": noise_dbfs, "device": "synthetic_flat"},
                {"f0_hz": None, "voiced": False},
            ),
            _harmonic_signal(None, rng, noise_only_dbfs=float(noise_dbfs)),
        ))

    formant_design = manifest["generation"]["formants"]
    for vowel, reference in formant_design["vowels"].items():
        for f0 in formant_design["fundamentals_hz"]:
            split = "development" if f0 == 100 else "evaluation"
            for snr in formant_design["snr_db"]:
                for device in formant_design["device_responses"]:
                    record_id = f"formant-{vowel.strip('/')}-{f0}hz-{snr}db-{device}"
                    records.append((
                        _record(
                            record_id, "formant", split,
                            {
                                "vowel": vowel,
                                "f0_hz": f0,
                                "f0_range": "low" if f0 < 150 else "typical" if f0 < 300 else "high",
                                "snr_db": snr,
                                "device": f"simulated_{device}",
                            },
                            {
                                "vowel": vowel,
                                "formants_hz": [float(item[0]) for item in reference],
                                "bandwidths_hz": [float(item[1]) for item in reference],
                            },
                        ),
                        _source_filter_signal(
                            reference, float(f0), float(snr), device, rng
                        ),
                    ))
    for f0 in formant_design.get("stage41_fundamentals_hz", []):
        split = "development" if f0 < 200 else "evaluation"
        for vowel, reference in formant_design["vowels"].items():
            for bandwidth_scale in formant_design.get("stage41_bandwidth_scales", [1.0]):
                varied_reference = [
                    (float(frequency), float(bandwidth) * float(bandwidth_scale))
                    for frequency, bandwidth in reference
                ]
                for snr in formant_design.get("stage41_snr_db", []):
                    record_id = (
                        f"stage41-formant-{vowel.strip('/')}-{f0}hz-"
                        f"bw{bandwidth_scale:g}-{snr}db"
                    )
                    records.append((
                        _record(
                            record_id, "formant", split,
                            {
                                "vowel": vowel,
                                "f0_hz": float(f0),
                                "f0_range": "low" if f0 < 150 else "typical" if f0 < 300 else "high",
                                "snr_db": float(snr),
                                "device": "simulated_flat",
                                "bandwidth_scale": float(bandwidth_scale),
                            },
                            {
                                "vowel": vowel,
                                "formants_hz": [item[0] for item in varied_reference],
                                "bandwidths_hz": [item[1] for item in varied_reference],
                            },
                        ),
                        _source_filter_signal(
                            varied_reference, float(f0), float(snr), "flat", rng
                        ),
                    ))
    return records


def load_external_recordings(manifest, manifest_directory=None):
    """Load explicitly annotated audio rows; missing external data is not fabricated."""
    manifest_directory = Path(manifest_directory or MANIFEST_PATH.parent)
    entries = manifest.get("external_recordings", [])
    if not isinstance(entries, list):
        raise ValueError("external_recordings must be a list.")
    records = []
    seen_ids = set()
    seen_audio_paths = {}
    speaker_splits = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each external recording entry must be an object.")
        required = (
            "recording_id", "audio_path", "source", "license",
            "recording_conditions", "evaluation_split", "kind",
        )
        missing = [key for key in required if not entry.get(key)]
        if missing:
            raise ValueError(
                f"External recording is missing required fields: {', '.join(missing)}."
            )
        record_id = str(entry["recording_id"])
        if record_id in seen_ids:
            raise ValueError(f"Duplicate external recording identifier: {record_id}.")
        seen_ids.add(record_id)
        if entry["evaluation_split"] not in ("development", "evaluation"):
            raise ValueError(f"Unsupported split for external recording {record_id}.")
        if entry["kind"] not in ("pitch", "formant", "pitch_formant", "segmentation"):
            raise ValueError(f"Unsupported annotation kind for external recording {record_id}.")
        if not isinstance(entry["recording_conditions"], dict) or not entry["recording_conditions"]:
            raise ValueError(f"Recording conditions for {record_id} must be an object.")
        speaker_id = entry.get("speaker_id")
        if speaker_id is not None:
            if not isinstance(speaker_id, str) or not speaker_id.strip():
                raise ValueError(f"Speaker identifier for {record_id} must be a non-empty pseudonym.")
            previous_split = speaker_splits.setdefault(speaker_id, entry["evaluation_split"])
            if previous_split != entry["evaluation_split"]:
                raise ValueError(
                    f"Speaker {speaker_id} appears in both development and evaluation splits."
                )
        annotations = entry.get("reference_annotations")
        if not isinstance(annotations, dict):
            raise ValueError(f"External recording {record_id} needs reference_annotations.")
        if (
            not isinstance(annotations.get("annotation_method"), str)
            or not annotations["annotation_method"].strip()
        ):
            raise ValueError(
                f"External recording {record_id} needs a documented annotation method."
            )
        reviewers = annotations.get("reviewers", [])
        if not isinstance(reviewers, list) or any(
            not isinstance(reviewer, str) or not reviewer.strip()
            for reviewer in reviewers
        ):
            raise ValueError(f"Reviewer identifiers for {record_id} must be pseudonymous text values.")

        audio_path = Path(entry["audio_path"])
        if not audio_path.is_absolute():
            audio_path = manifest_directory / audio_path
        audio_path = audio_path.resolve()
        if audio_path in seen_audio_paths:
            raise ValueError(
                f"Audio file is reused by {seen_audio_paths[audio_path]} and {record_id}; "
                "development and evaluation must use separate recordings."
            )
        seen_audio_paths[audio_path] = record_id
        samples, original_rate = sf.read(
            str(audio_path), dtype="float32", always_2d=True
        )
        if original_rate <= 0 or not samples.size:
            raise ValueError(f"External recording {record_id} contains no usable audio.")
        mono = np.mean(samples, axis=1)
        duration = len(mono) / float(original_rate)
        if annotations.get("annotation_sources"):
            if annotations.get("segments"):
                raise ValueError(
                    f"External recording {record_id} cannot mix inline segments with annotation_sources."
                )
            segments, segmentations, original_sources = _load_annotation_sources(
                annotations["annotation_sources"], manifest_directory, duration,
                entry["kind"], record_id,
            )
        else:
            segments = annotations.get("segments")
            segmentations = annotations.get("segmentations", {})
            original_sources = []
        if not isinstance(segments, list) or (
            not segments
            and not (entry["kind"] == "segmentation" and segmentations)
        ):
            raise ValueError(f"External recording {record_id} needs reference segments.")
        if any(not isinstance(segment, dict) for segment in segments):
            raise ValueError(f"Invalid annotation segment in {record_id}.")
        if not isinstance(segmentations, dict):
            raise ValueError(f"Segmentations for {record_id} must be an object.")

        try:
            segments = sorted(
                segments,
                key=lambda item: float(item.get("timestamp_s", item.get("start_s", -1))),
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid annotation time in {record_id}.") from exc
        previous_end = 0.0
        previous_timestamp = -1.0
        normalized_segments = []
        for segment in segments:
            normalized = dict(segment)
            if "timestamp_s" in segment:
                try:
                    timestamp = float(segment["timestamp_s"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid annotation timestamp in {record_id}.") from exc
                if (
                    not np.isfinite(timestamp) or timestamp < previous_timestamp
                    or timestamp < 0 or timestamp > duration
                ):
                    raise ValueError(f"Out-of-order or out-of-range annotation in {record_id}.")
                normalized["timestamp_s"] = timestamp
                previous_timestamp = timestamp
                if "start_s" in segment or "end_s" in segment:
                    try:
                        window_start = float(segment["start_s"])
                        window_end = float(segment["end_s"])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError(f"Incomplete frame window in {record_id}.") from exc
                    if (
                        not np.isfinite(window_start) or not np.isfinite(window_end)
                        or window_start < 0 or window_end <= window_start
                        or window_end > duration
                        or not window_start <= timestamp <= window_end
                    ):
                        raise ValueError(f"Invalid frame window in {record_id}.")
                    normalized.update({
                        "start_s": window_start,
                        "end_s": window_end,
                    })
            else:
                try:
                    start = float(segment["start_s"])
                    end = float(segment["end_s"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid segment times in {record_id}.") from exc
                if (
                    not np.isfinite(start) or not np.isfinite(end)
                    or start < previous_end or end <= start or end > duration
                ):
                    raise ValueError(f"Overlapping or out-of-range annotation in {record_id}.")
                normalized.update({"start_s": start, "end_s": end})
                previous_end = end
            _validate_annotation_quality(normalized, record_id)
            if "match_tolerance_s" in normalized:
                try:
                    tolerance = float(normalized["match_tolerance_s"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid point match tolerance in {record_id}.") from exc
                if not np.isfinite(tolerance) or tolerance <= 0:
                    raise ValueError(f"Point match tolerance in {record_id} must be positive.")
                normalized["match_tolerance_s"] = tolerance
            if entry["kind"] in ("pitch", "pitch_formant"):
                if not isinstance(segment.get("voiced"), bool):
                    raise ValueError(f"Pitch annotation in {record_id} needs a voiced label.")
                f0 = segment.get("f0_hz")
                if segment["voiced"]:
                    if not _is_finite_number(f0) or float(f0) <= 0:
                        raise ValueError(f"Voiced annotation in {record_id} needs positive F0.")
                    normalized["f0_hz"] = float(f0)
                elif f0 is not None:
                    raise ValueError(f"Unvoiced annotation in {record_id} must have null F0.")
                if segment.get("f0_start_hz") is not None or segment.get("f0_end_hz") is not None:
                    try:
                        f0_start = float(segment["f0_start_hz"])
                        f0_end = float(segment["f0_end_hz"])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError(f"Incomplete F0 trajectory in {record_id}.") from exc
                    if not all(np.isfinite(value) and value > 0 for value in (f0_start, f0_end)):
                        raise ValueError(f"F0 trajectory in {record_id} must be positive and finite.")
                    normalized.update({"f0_start_hz": f0_start, "f0_end_hz": f0_end})
            if entry["kind"] in ("formant", "pitch_formant"):
                frequencies = segment.get("formants_hz")
                if (
                    segment.get("vowel") is not None
                    and not isinstance(segment.get("vowel"), str)
                ) or (
                    not isinstance(frequencies, list)
                    or len(frequencies) != 3
                    or any(
                        value is not None
                        and (
                            not _is_finite_number(value)
                            or float(value) <= 0
                        )
                        for value in frequencies
                    )
                ):
                    raise ValueError(
                        f"Formant annotation in {record_id} needs three positive frequencies or explicit nulls."
                    )
                normalized["formants_hz"] = [
                    float(value) if value is not None else None
                    for value in frequencies
                ]
                if normalized.get("vowel") is not None and not normalized["vowel"].strip():
                    normalized["vowel"] = None
            normalized_segments.append(normalized)

        normalized_segmentations = {}
        for role, intervals in segmentations.items():
            if not isinstance(role, str) or not role.strip() or not isinstance(intervals, list):
                raise ValueError(f"Invalid segmentation tier in {record_id}.")
            normalized_segmentations[role] = []
            last_end = 0.0
            for interval in intervals:
                if not isinstance(interval, dict):
                    raise ValueError(f"Invalid segmentation interval in {record_id}.")
                try:
                    start = float(interval["start_s"])
                    end = float(interval["end_s"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid segmentation interval in {record_id}.") from exc
                if (
                    not np.isfinite(start) or not np.isfinite(end)
                    or start < last_end or end <= start or end > duration
                ):
                    raise ValueError(f"Overlapping or out-of-range segmentation in {record_id}.")
                normalized_segmentations[role].append({
                    **interval, "start_s": start, "end_s": end,
                })
                if not isinstance(interval.get("label", ""), str):
                    raise ValueError(f"Segmentation label in {record_id} must be text.")
                last_end = end

        if original_rate != SAMPLE_RATE:
            mono = librosa.resample(
                mono, orig_sr=int(original_rate), target_sr=SAMPLE_RATE
            )
        record = {
            "recording_id": record_id,
            "data_origin": "external",
            "source": str(entry["source"]),
            "license": str(entry["license"]),
            "audio_path": str(entry["audio_path"]),
            "speaker_id": speaker_id,
            "recording_conditions": dict(entry["recording_conditions"]),
            "reference_annotations": {
                "annotation_method": str(annotations["annotation_method"]),
                "segments": normalized_segments,
                "segmentations": normalized_segmentations,
                "reviewers": reviewers,
                "original_sources": original_sources,
            },
            "available_ground_truth_measurements": {
                "pitch": ["f0_hz", "voiced"],
                "formant": ["vowel", "formants_hz"],
                "pitch_formant": ["f0_hz", "voiced", "vowel", "formants_hz"],
                "segmentation": ["speech_boundaries", "voiced_regions", "vowel_boundaries"],
            }[entry["kind"]],
            "evaluation_split": entry["evaluation_split"],
            "kind": entry["kind"],
            "original_sample_rate_hz": int(original_rate),
        }
        records.append((record, mono))
    identified_speakers = {record["speaker_id"] for record, _ in records if record["speaker_id"]}
    if len(identified_speakers) > 1 and any(
        record["speaker_id"] is None for record, _ in records
    ):
        raise ValueError(
            "Every recording must have a pseudonymous speaker_id when a multi-speaker "
            "external dataset is declared."
        )
    return records


def _is_finite_number(value):
    if isinstance(value, bool):
        return False
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _validate_annotation_quality(annotation, record_id):
    confidence = annotation.get("annotation_confidence")
    if confidence is not None:
        if not _is_finite_number(confidence) or not 0 <= float(confidence) <= 1:
            raise ValueError(
                f"Annotation confidence in {record_id} must be between 0 and 1."
            )
        annotation["annotation_confidence"] = float(confidence)
    quality = annotation.get("annotation_quality")
    if quality is not None and (
        not isinstance(quality, str) or not quality.strip()
    ):
        raise ValueError(f"Annotation quality in {record_id} must be a non-empty label.")
    for key in ("reviewer_id", "reference_method", "reviewer_notes"):
        value = annotation.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{key} in {record_id} must be text.")


def _textgrid_field(block, field, quoted=False):
    pattern = (
        r'^\s*' + re.escape(field) + r'\s*=\s*"(.*)"\s*$'
        if quoted else
        r'^\s*' + re.escape(field) + r'\s*=\s*(.*?)\s*$'
    )
    match = re.search(pattern, block, flags=re.MULTILINE)
    if not match:
        raise ValueError(f"Praat TextGrid is missing field {field}.")
    value = match.group(1)
    return value.replace('""', '"') if quoted else value


def parse_praat_textgrid(path):
    """Parse Praat long TextGrid tiers without changing their original times or labels."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if "ooTextFile" not in text[:256] or "TextGrid" not in text[:256]:
        raise ValueError(f"{path.name} is not a Praat long-format TextGrid.")
    blocks = re.split(r"(?m)^\s*item\s*\[\d+\]\s*:\s*$", text)[1:]
    if not blocks:
        raise ValueError(f"{path.name} contains no Praat tiers.")
    tiers = []
    seen_names = set()
    for block in blocks:
        tier_class = _textgrid_field(block, "class", quoted=True)
        name = _textgrid_field(block, "name", quoted=True)
        if name in seen_names:
            raise ValueError(f"Praat TextGrid has duplicate tier name {name!r}.")
        seen_names.add(name)
        if tier_class == "IntervalTier":
            rows = []
            for item in re.split(r"(?m)^\s*intervals\s*\[\d+\]\s*:\s*$", block)[1:]:
                rows.append({
                    "start_s": float(_textgrid_field(item, "xmin")),
                    "end_s": float(_textgrid_field(item, "xmax")),
                    "label": _textgrid_field(item, "text", quoted=True),
                })
            tiers.append({"name": name, "class": tier_class, "intervals": rows})
        elif tier_class == "TextTier":
            rows = []
            for item in re.split(r"(?m)^\s*points\s*\[\d+\]\s*:\s*$", block)[1:]:
                rows.append({
                    "timestamp_s": float(_textgrid_field(item, "number")),
                    "label": _textgrid_field(item, "mark", quoted=True),
                })
            tiers.append({"name": name, "class": tier_class, "points": rows})
        else:
            raise ValueError(f"Unsupported Praat TextGrid tier class {tier_class!r}.")
    return {"path": str(path), "tiers": tiers}


def _load_annotation_sources(sources, manifest_directory, duration, kind, record_id):
    if not isinstance(sources, list) or not sources:
        raise ValueError(f"annotation_sources for {record_id} must be a non-empty list.")
    segments = []
    segmentations = {}
    originals = []
    for source in sources:
        if not isinstance(source, dict) or not source.get("path"):
            raise ValueError(f"Invalid annotation source in {record_id}.")
        path = Path(source["path"])
        if not path.is_absolute():
            path = manifest_directory / path
        if not path.is_file():
            raise ValueError(f"Annotation source does not exist for {record_id}: {path}.")
        annotation_format = source.get("format")
        if annotation_format == "praat_textgrid":
            original = parse_praat_textgrid(path)
            tier_names = source.get("tier_roles", {})
            if not isinstance(tier_names, dict):
                raise ValueError(f"TextGrid tier_roles for {record_id} must be an object.")
            tier_map = {tier["name"]: tier for tier in original["tiers"]}
            for role, tier_name in tier_names.items():
                tier = tier_map.get(tier_name)
                if tier is None or tier.get("class") != "IntervalTier":
                    raise ValueError(
                        f"TextGrid tier {tier_name!r} mapped to {role!r} is missing "
                        f"or is not an interval tier in {record_id}."
                    )
                segmentations[role] = [
                    {**interval, "tier_name": tier_name}
                    for interval in tier["intervals"]
                ]
            originals.append(original)
        elif annotation_format == "csv":
            if kind == "segmentation":
                raise ValueError(
                    f"Segmentation-only recording {record_id} must use a TextGrid source."
                )
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if not reader.fieldnames:
                    raise ValueError(f"Annotation CSV for {record_id} has no header.")
                raw_rows = list(reader)
            if not raw_rows:
                raise ValueError(f"Annotation CSV for {record_id} has no rows.")
            for row_number, row in enumerate(raw_rows, start=2):
                try:
                    if _csv_text(row, "timestamp_s"):
                        timestamp = float(_csv_text(row, "timestamp_s"))
                        segment = {"timestamp_s": timestamp}
                        if kind in ("formant", "pitch_formant"):
                            window = float(
                                _csv_text(row, "window_duration_s")
                                or source.get("default_window_duration_s", 0.025)
                            )
                            if not np.isfinite(window) or window <= 0:
                                raise ValueError("window_duration_s must be positive.")
                            segment.update({
                                "start_s": max(0.0, timestamp - window / 2),
                                "end_s": min(duration, timestamp + window / 2),
                            })
                        if kind in ("pitch", "pitch_formant"):
                            tolerance_raw = _csv_text(row, "match_tolerance_s")
                            if not tolerance_raw:
                                tolerance_raw = source.get("match_tolerance_s")
                            if tolerance_raw is None or not str(tolerance_raw).strip():
                                raise ValueError(
                                    "point pitch annotations require match_tolerance_s "
                                    "in the CSV or source configuration."
                                )
                            segment["match_tolerance_s"] = float(tolerance_raw)
                    else:
                        segment = {
                            "start_s": float(row["start_s"]),
                            "end_s": float(row["end_s"]),
                        }
                    if kind in ("pitch", "pitch_formant"):
                        voiced = _parse_csv_bool(row.get("voiced"), record_id, row_number)
                        f0_raw = _csv_text(row, "f0_hz")
                        segment.update({
                            "voiced": voiced,
                            "f0_hz": float(f0_raw) if f0_raw else None,
                        })
                    if kind in ("formant", "pitch_formant"):
                        segment["vowel"] = _csv_text(row, "vowel") or None
                        segment["formants_hz"] = [
                            _parse_optional_csv_number(row.get(key), record_id, row_number, key)
                            for key in ("f1_hz", "f2_hz", "f3_hz")
                        ]
                    for key in (
                        "annotation_quality", "reviewer_id", "reference_method",
                        "reviewer_notes", "review_disagreement",
                    ):
                        if _csv_text(row, key):
                            segment[key] = _csv_text(row, key)
                    confidence = _csv_text(row, "annotation_confidence")
                    if confidence:
                        segment["annotation_confidence"] = float(confidence)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid annotation CSV row {row_number} for {record_id}: {exc}"
                    ) from exc
                segments.append(segment)
            originals.append({
                "path": str(path),
                "format": "csv",
                "rows": raw_rows,
            })
        else:
            raise ValueError(
                f"Unsupported annotation format {annotation_format!r} for {record_id}; "
                "use praat_textgrid or csv."
            )
    segments = _merge_reviewer_segments(segments, kind, record_id)
    return segments, segmentations, originals


def _merge_reviewer_segments(segments, kind, record_id):
    grouped = {}
    for segment in segments:
        identity = (
            ("timestamp_s", segment["timestamp_s"])
            if "timestamp_s" in segment else
            ("interval", segment.get("start_s"), segment.get("end_s"))
        )
        grouped.setdefault(identity, []).append(segment)
    merged = []
    for identity, rows in grouped.items():
        if len(rows) == 1:
            merged.append(rows[0])
            continue
        reviewer_ids = [row.get("reviewer_id") for row in rows]
        if any(not reviewer_id for reviewer_id in reviewer_ids) or len(set(reviewer_ids)) != len(rows):
            raise ValueError(
                f"Duplicate annotation times in {record_id} require distinct reviewer_id values."
            )
        consensus = dict(rows[0])
        consensus["reviewer_annotations"] = [
            {
                "reviewer_id": row["reviewer_id"],
                "voiced": row.get("voiced"),
                "f0_hz": row.get("f0_hz"),
                "vowel": row.get("vowel"),
                "formants_hz": row.get("formants_hz"),
                "annotation_quality": row.get("annotation_quality"),
                "reviewer_notes": row.get("reviewer_notes"),
            }
            for row in rows
        ]
        if kind in ("pitch", "pitch_formant"):
            values = {(row.get("voiced"), row.get("f0_hz")) for row in rows}
            if len(values) > 1:
                consensus["reference_available"] = False
                consensus["review_disagreement"] = "unresolved pitch/voicing disagreement"
        if kind in ("formant", "pitch_formant"):
            vowels = {row.get("vowel") for row in rows}
            if len(vowels) > 1:
                consensus["vowel"] = None
                consensus["vowel_disagreement"] = [row.get("vowel") for row in rows]
            merged_formants = []
            disagreements = {}
            for index, name in enumerate(("f1", "f2", "f3")):
                values = [row["formants_hz"][index] for row in rows]
                nonmissing = {value for value in values if value is not None}
                if len(nonmissing) > 1:
                    merged_formants.append(None)
                    disagreements[name] = values
                else:
                    merged_formants.append(next(iter(nonmissing), None))
            consensus["formants_hz"] = merged_formants
            if disagreements:
                consensus["review_disagreement"] = disagreements
        merged.append(consensus)
    return sorted(
        merged,
        key=lambda item: item.get("timestamp_s", item.get("start_s", -1)),
    )


def _parse_csv_bool(value, record_id, row_number):
    normalized = str(value or "").strip().lower()
    if normalized in ("true", "1", "voiced"):
        return True
    if normalized in ("false", "0", "unvoiced"):
        return False
    raise ValueError(
        f"Invalid voiced value in annotation CSV row {row_number} for {record_id}."
    )


def _csv_text(row, field):
    value = row.get(field)
    return str(value).strip() if value is not None else ""


def _parse_optional_csv_number(value, record_id, row_number, field):
    if value is None or not str(value).strip():
        return None
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {field} in annotation CSV row {row_number} for {record_id}."
        ) from exc
    if not np.isfinite(number) or number <= 0:
        raise ValueError(
            f"{field} in annotation CSV row {row_number} for {record_id} must be positive or blank."
        )
    return number


def _pitch_score(frame, estimate):
    if estimate is None:
        return 0.0
    hnr, rms_dbfs = dsp.compute_breathiness_metrics(
        frame, float(estimate), SAMPLE_RATE
    )
    score, _ = dsp.pitch_reliability(
        estimate,
        periodicity=dsp.periodicity_from_hnr(hnr),
        rms_dbfs=rms_dbfs,
        pitch_range=(65.0, 800.0),
    )
    return score


def evaluate_pitch(records):
    observations = []
    for record, signal in records:
        if record["kind"] not in ("pitch", "pitch_formant"):
            continue
        estimates = librosa.yin(
            signal, fmin=65, fmax=800, sr=SAMPLE_RATE,
            frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH,
            center=False,
        )
        for index, estimate in enumerate(estimates):
            start = index * HOP_LENGTH
            frame = signal[start:start + FRAME_LENGTH]
            center_time = (start + FRAME_LENGTH / 2.0) / SAMPLE_RATE
            refined, pitch_diagnostics = dsp.refine_pitch_candidate(
                frame, float(estimate), SAMPLE_RATE, (65.0, 800.0)
            )
            if "segments" in record["reference_annotations"]:
                references = record["reference_annotations"]["segments"]
                point_references = [
                    item for item in references if "timestamp_s" in item
                ]
                if point_references:
                    reference = min(
                        point_references,
                        key=lambda item: abs(item["timestamp_s"] - center_time),
                    )
                    if abs(reference["timestamp_s"] - center_time) > reference.get(
                        "match_tolerance_s", 0
                    ):
                        reference = None
                else:
                    reference = next((
                        segment for segment in references
                        if segment["start_s"] <= center_time < segment["end_s"]
                    ), None)
                if reference is None or not reference.get("reference_available", True):
                    continue
                if "f0_start_hz" in reference and "timestamp_s" not in reference:
                    fraction = (center_time - reference["start_s"]) / (
                        reference["end_s"] - reference["start_s"]
                    )
                    expected = float(reference["f0_start_hz"]) + fraction * (
                        float(reference["f0_end_hz"])
                        - float(reference["f0_start_hz"])
                    )
                else:
                    expected = reference["f0_hz"]
                reference_voiced = reference["voiced"]
            else:
                expected = record["reference_annotations"]["f0_hz"]
                reference_voiced = record["reference_annotations"]["voiced"]
            score = _pitch_score(frame, refined)
            error = (
                abs(float(refined) - expected)
                if refined is not None and expected is not None else None
            )
            conditions = record["recording_conditions"]
            observations.append({
                "recording_id": record["recording_id"],
                "speaker_id": record.get("speaker_id"),
                "split": record["evaluation_split"],
                "data_origin": record["data_origin"],
                "source": record["source"],
                "f0_range": conditions.get(
                    "f0_range",
                    "unvoiced" if not reference_voiced else (
                        "low" if expected < 100 else "typical" if expected < 200
                        else "high" if expected < 350 else "very_high"
                    ),
                ),
                "noise_condition": conditions.get(
                    "snr_db", conditions.get("noise_dbfs")
                ),
                "device": conditions.get("device", "unspecified"),
                "reference_voiced": bool(reference_voiced),
                "reference_f0_hz": expected,
                "reference_f0_group_hz": conditions.get("reference_f0_hz"),
                "yin_f0_hz": float(estimate),
                "estimated_f0_hz": refined,
                "harmonic_candidate_f0_hz": pitch_diagnostics["candidate_hz"],
                "absolute_error_hz": error,
                "heuristic_score": score,
                "harmonic_score_db": pitch_diagnostics["score_db"],
                "harmonic_margin_db": pitch_diagnostics["margin_db"],
                "rejection_reason": pitch_diagnostics["reason"],
                "accepted": (
                    refined is not None and score >= DEFAULT_RELIABILITY_THRESHOLD
                ),
            })

    voiced = [item for item in observations if item["reference_voiced"]]
    measured_voiced = [
        item for item in voiced if item["absolute_error_hz"] is not None
    ]
    metrics = summarize_errors([item["absolute_error_hz"] for item in measured_voiced])
    raw_yin_voiced = [
        item for item in voiced if item["yin_f0_hz"] is not None
    ]
    raw_yin_errors = [
        abs(item["yin_f0_hz"] - item["reference_f0_hz"])
        for item in raw_yin_voiced
        if item["reference_f0_hz"] is not None
    ]
    metrics["raw_yin_before_harmonic_check"] = summarize_errors(raw_yin_errors)
    raw_octave_errors = 0
    for item in raw_yin_voiced:
        expected = item["reference_f0_hz"]
        if expected is not None and expected > 0:
            ratio = math.log2(item["yin_f0_hz"] / expected)
            raw_octave_errors += abs(abs(ratio) - 1.0) <= 0.05
    metrics["raw_yin_octave_error_frequency"] = (
        raw_octave_errors / len(raw_yin_voiced) if raw_yin_voiced else None
    )
    metrics["reference_voiced_frame_count"] = len(voiced)
    metrics["detection_failure_rate"] = (
        1.0 - len(measured_voiced) / len(voiced) if voiced else None
    )
    octave_errors = 0
    for item in measured_voiced:
        expected = item["reference_f0_hz"]
        ratio = math.log2(item["estimated_f0_hz"] / expected)
        octave_errors += abs(abs(ratio) - 1.0) <= 0.05
    metrics["octave_error_frequency"] = (
        octave_errors / len(measured_voiced) if measured_voiced else None
    )
    accepted_voiced = [item for item in voiced if item["accepted"]]
    metrics["accepted_frame_error"] = summarize_errors(
        [item["absolute_error_hz"] for item in accepted_voiced]
    )
    reference = np.asarray([item["reference_voiced"] for item in observations], dtype=bool)
    predicted = np.asarray([item["accepted"] for item in observations], dtype=bool)
    true_positive = int(np.sum(reference & predicted))
    false_positive = int(np.sum(~reference & predicted))
    false_negative = int(np.sum(reference & ~predicted))
    metrics["voicing_precision"] = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else None
    )
    metrics["voicing_recall"] = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else None
    )
    metrics["unvoiced_false_positive_rate"] = (
        false_positive / int(np.sum(~reference)) if np.any(~reference) else None
    )
    metrics["failure_rate_by_f0_range"] = {}
    for range_name in sorted({item["f0_range"] for item in voiced}):
        subset = [
            item for item in voiced if item["f0_range"] == range_name
        ]
        metrics["failure_rate_by_f0_range"][range_name] = (
            sum(not item["accepted"] for item in subset) / len(subset)
        )
    metrics["error_by_f0_range"] = {
        range_name: summarize_errors([
            item["absolute_error_hz"] for item in voiced
            if item["f0_range"] == range_name
        ])
        for range_name in sorted({item["f0_range"] for item in voiced})
    }
    reference_f0s = sorted({
        item["reference_f0_group_hz"] for item in voiced
        if item["reference_f0_group_hz"] is not None
    })
    metrics["error_by_reference_f0_hz"] = {
        str(reference_f0): summarize_errors([
            item["absolute_error_hz"] for item in voiced
            if item["reference_f0_group_hz"] == reference_f0
            and item["absolute_error_hz"] is not None
        ])
        for reference_f0 in reference_f0s
    }
    metrics["measurement_coverage_by_reference_f0_hz"] = {
        str(reference_f0): (
            sum(
                item["estimated_f0_hz"] is not None
                for item in voiced
                if item["reference_f0_group_hz"] == reference_f0
            )
            / sum(
                item["reference_f0_group_hz"] == reference_f0
                for item in voiced
            )
        )
        for reference_f0 in reference_f0s
    }
    metrics["error_by_data_origin"] = {
        origin: summarize_errors([
            item["absolute_error_hz"] for item in voiced
            if item["data_origin"] == origin
        ])
        for origin in sorted({item["data_origin"] for item in voiced})
    }
    metrics["error_by_recording_condition"] = {
        device: summarize_errors([
            item["absolute_error_hz"] for item in voiced
            if item["device"] == device
        ])
        for device in sorted({item["device"] for item in voiced})
    }
    metrics["failure_rate_by_noise_condition"] = {
        str(noise): sum(
            not item["accepted"] for item in voiced
            if item["noise_condition"] == noise
        ) / sum(
            item["noise_condition"] == noise for item in voiced
        )
        for noise in sorted({
            item["noise_condition"] for item in voiced
            if item["noise_condition"] is not None
        })
    }
    metrics["failure_rate_by_snr_db"] = {
        str(snr): sum(
            not item["accepted"] for item in voiced
            if item["noise_condition"] == snr
        ) / sum(
            item["noise_condition"] == snr for item in voiced
        )
        for snr in sorted({
            item["noise_condition"] for item in voiced
            if item["noise_condition"] is not None
        })
    }
    metrics["detection_failure_rate_by_snr_db"] = {
        str(snr): sum(
            item["estimated_f0_hz"] is None for item in voiced
            if item["noise_condition"] == snr
        ) / sum(
            item["noise_condition"] == snr for item in voiced
        )
        for snr in sorted({
            item["noise_condition"] for item in voiced
            if item["noise_condition"] is not None
        })
    }
    metrics["error_by_noise_condition"] = {
        str(noise): summarize_errors([
            item["absolute_error_hz"] for item in voiced
            if item["noise_condition"] == noise
        ])
        for noise in sorted({
            item["noise_condition"] for item in voiced
            if item["noise_condition"] is not None
        })
    }
    calibration = _calibration_report(
        [
            item for item in observations
            if item["reference_voiced"] and item["absolute_error_hz"] is not None
        ],
        PITCH_TOLERANCE_HZ,
        DEFAULT_RELIABILITY_THRESHOLD,
    )
    return {"metrics": metrics, "calibration": calibration, "observations": observations}


def _calibration_report(observations, tolerance, default_threshold):
    development = [item for item in observations if item["split"] == "development"]
    evaluation = [item for item in observations if item["split"] == "evaluation"]

    best_threshold = select_development_threshold(
        development, tolerance, default_threshold
    )
    heldout = acceptance_metrics(
        [item["heuristic_score"] for item in evaluation],
        [item["absolute_error_hz"] for item in evaluation],
        tolerance,
        best_threshold,
    )
    heldout_default = acceptance_metrics(
        [item["heuristic_score"] for item in evaluation],
        [item["absolute_error_hz"] for item in evaluation],
        tolerance,
        default_threshold,
    )
    origins = sorted({item["data_origin"] for item in observations})
    score_bins_by_origin = {
        origin: score_error_bins(
            [item for item in observations if item["data_origin"] == origin],
            tolerance,
        )
        for origin in origins
    }
    evaluation_by_origin = {}
    for origin in origins:
        group = [item for item in observations if item["data_origin"] == origin]
        origin_development = [item for item in group if item["split"] == "development"]
        origin_evaluation = [item for item in group if item["split"] == "evaluation"]
        origin_threshold = select_development_threshold(
            origin_development, tolerance, default_threshold
        )
        evaluation_by_origin[origin] = {
            "development_recording_count": len({
                item["recording_id"] for item in origin_development
            }),
            "evaluation_recording_count": len({
                item["recording_id"] for item in origin_evaluation
            }),
            "exploratory_development_threshold": origin_threshold,
            "heldout_evaluation_at_exploratory_threshold": acceptance_metrics(
                [item["heuristic_score"] for item in origin_evaluation],
                [item["absolute_error_hz"] for item in origin_evaluation],
                tolerance,
                origin_threshold,
            ),
        }
    return {
        "tolerance_hz": tolerance,
        "score_semantics": "Uncalibrated heuristic quality score; not a probability.",
        "default_threshold": default_threshold,
        "development_recording_count": len({item["recording_id"] for item in development}),
        "evaluation_recording_count": len({item["recording_id"] for item in evaluation}),
        "exploratory_development_threshold": best_threshold,
        "heldout_evaluation_at_exploratory_threshold": heldout,
        "heldout_evaluation_at_default_threshold": heldout_default,
        "score_distribution_by_error": score_distribution_by_accuracy(
            observations, tolerance
        ),
        "score_bins": score_error_bins(observations, tolerance),
        "score_bins_by_data_origin": score_bins_by_origin,
        "heldout_evaluation_by_data_origin": evaluation_by_origin,
        "calibration_status": (
            "insufficient: synthetic-only, no speaker or physical-device references"
            if not any(item["data_origin"] == "external" for item in observations)
            else "external references present; confidence claims still require adequate speaker/device coverage"
        ),
    }


def evaluate_formants(records):
    observations = []
    for record, signal in records:
        if record["kind"] not in ("formant", "pitch_formant"):
            continue
        if "segments" in record["reference_annotations"]:
            segments = record["reference_annotations"]["segments"]
        else:
            segments = [{
                "start_s": 0.0,
                "end_s": len(signal) / SAMPLE_RATE,
                "vowel": record["reference_annotations"]["vowel"],
                "formants_hz": record["reference_annotations"]["formants_hz"],
            }]
        for segment_index, segment in enumerate(segments):
            if "timestamp_s" in segment:
                center = int(segment["timestamp_s"] * SAMPLE_RATE)
                segment_samples = signal[
                    max(0, center - FRAME_LENGTH // 2):
                    min(len(signal), center + FRAME_LENGTH // 2)
                ]
            else:
                segment_samples = signal[
                    int(segment["start_s"] * SAMPLE_RATE):
                    int(segment["end_s"] * SAMPLE_RATE)
                ]
            profile = dsp.compute_formant_profile(
                segment_samples, SAMPLE_RATE,
                formant_ceiling=FORMANT_ANALYSIS_CEILING_HZ,
            )
            estimates = [profile[0], profile[2], profile[4]]
            pitch_candidates = librosa.yin(
                segment_samples, fmin=65, fmax=800, sr=SAMPLE_RATE,
                frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH,
                center=False,
            ) if len(segment_samples) >= FRAME_LENGTH else np.asarray([])
            estimated_f0 = float(np.median(pitch_candidates)) if pitch_candidates.size else 125.0
            central_frame = segment_samples[
                max(0, len(segment_samples) // 2 - FRAME_LENGTH // 2):
                min(len(segment_samples), len(segment_samples) // 2 + FRAME_LENGTH // 2)
            ]
            hnr, rms_dbfs = dsp.compute_breathiness_metrics(
                central_frame, estimated_f0, SAMPLE_RATE
            )
            periodicity = dsp.periodicity_from_hnr(hnr)
            per_formant_scores, _ = dsp.formant_reliability_by_formant(
                profile, periodicity=periodicity, rms_dbfs=rms_dbfs
            )
            reference = segment["formants_hz"]
            for index, formant in enumerate(("f1", "f2", "f3")):
                estimate = float(estimates[index])
                reference_hz = reference[index]
                error = (
                    abs(estimate - reference_hz)
                    if np.isfinite(estimate) and reference_hz is not None else None
                )
                observations.append({
                    "recording_id": record["recording_id"],
                    "speaker_id": record.get("speaker_id"),
                    "annotation_index": segment_index,
                    "vowel": segment["vowel"],
                    "f0_range": record["recording_conditions"].get("f0_range", "unlabeled"),
                    "snr_db": record["recording_conditions"].get("snr_db"),
                    "device": record["recording_conditions"].get("device", "unspecified"),
                    "split": record["evaluation_split"],
                    "data_origin": record["data_origin"],
                    "source": record["source"],
                    "formant": formant,
                    "reference_hz": reference_hz,
                    "estimated_hz": estimate if np.isfinite(estimate) else None,
                    "absolute_error_hz": error,
                    "heuristic_score": per_formant_scores[formant],
                    "rejected_by_default_threshold": (
                        per_formant_scores[formant] < DEFAULT_RELIABILITY_THRESHOLD
                        or error is None
                    ),
                    "accepted_by_default_threshold": (
                        per_formant_scores[formant] >= DEFAULT_RELIABILITY_THRESHOLD
                        and error is not None
                    ),
                })

    result = {}
    vowel_confusion = {}
    classification_results = []
    baselines_by_origin = {
        origin: formant_design_baselines(records, data_origin=origin)
        for origin in {record["data_origin"] for record, _ in records}
    }
    for item in observations:
        if item["formant"] != "f1" or item["vowel"] is None:
            continue
        f2 = next(
            candidate["estimated_hz"] for candidate in observations
            if candidate["recording_id"] == item["recording_id"]
            and candidate["annotation_index"] == item["annotation_index"]
            and candidate["formant"] == "f2"
        )
        f2_item = next(
            candidate for candidate in observations
            if candidate["recording_id"] == item["recording_id"]
            and candidate["annotation_index"] == item["annotation_index"]
            and candidate["formant"] == "f2"
        )
        classification = dsp.classify_vowel_reference(
            item["estimated_hz"] if item["accepted_by_default_threshold"] else None,
            f2 if f2_item["accepted_by_default_threshold"] else None,
            baselines_by_origin[item["data_origin"]],
        )
        expected = item["vowel"]
        predicted = classification["label"] or "unknown"
        vowel_confusion.setdefault(expected, {})
        vowel_confusion[expected][predicted] = vowel_confusion[expected].get(predicted, 0) + 1
        classification_results.append({
            "expected": expected,
            "predicted": predicted,
            "recording_id": item["recording_id"],
            "speaker_id": item["speaker_id"],
            "f0_range": item["f0_range"],
            "data_origin": item["data_origin"],
        })
    for formant, tolerance in FORMANT_TOLERANCES_HZ.items():
        all_series = [item for item in observations if item["formant"] == formant]
        series = [item for item in all_series if item["reference_hz"] is not None]
        development = [item for item in series if item["split"] == "development"]
        evaluation = [item for item in series if item["split"] == "evaluation"]
        errors = [item["absolute_error_hz"] for item in series if item["absolute_error_hz"] is not None]
        valid = [item for item in series if item["absolute_error_hz"] is not None]
        score_bins_by_origin = {
            origin: score_error_bins(
                [item for item in series if item["data_origin"] == origin],
                tolerance,
            )
            for origin in sorted({item["data_origin"] for item in series})
        }
        score_bins = score_error_bins(series, tolerance)
        development_with_errors = [
            item for item in development if item["absolute_error_hz"] is not None
        ]
        best_threshold = select_development_threshold(
            development_with_errors, tolerance, DEFAULT_RELIABILITY_THRESHOLD
        )
        heldout_threshold_metrics = acceptance_metrics(
            [item["heuristic_score"] for item in evaluation
             if item["absolute_error_hz"] is not None],
            [item["absolute_error_hz"] for item in evaluation
             if item["absolute_error_hz"] is not None],
            tolerance,
            best_threshold,
        )
        heldout_default_metrics = acceptance_metrics(
            [item["heuristic_score"] for item in evaluation
             if item["absolute_error_hz"] is not None],
            [item["absolute_error_hz"] for item in evaluation
             if item["absolute_error_hz"] is not None],
            tolerance,
            DEFAULT_RELIABILITY_THRESHOLD,
        )
        evaluation_by_origin = {}
        for origin in sorted({item["data_origin"] for item in series}):
            origin_development = [
                item for item in development_with_errors
                if item["data_origin"] == origin
            ]
            origin_evaluation = [
                item for item in evaluation
                if item["data_origin"] == origin
                and item["absolute_error_hz"] is not None
            ]
            origin_threshold = select_development_threshold(
                origin_development, tolerance, DEFAULT_RELIABILITY_THRESHOLD
            )
            evaluation_by_origin[origin] = {
                "development_recording_count": len({
                    item["recording_id"] for item in origin_development
                }),
                "evaluation_recording_count": len({
                    item["recording_id"] for item in origin_evaluation
                }),
                "exploratory_development_threshold": origin_threshold,
                "heldout_evaluation_at_exploratory_threshold": acceptance_metrics(
                    [item["heuristic_score"] for item in origin_evaluation],
                    [item["absolute_error_hz"] for item in origin_evaluation],
                    tolerance,
                    origin_threshold,
                ),
            }
        result[formant] = {
            **summarize_errors(errors),
            "error_by_split": {
                split: summarize_errors([
                    item["absolute_error_hz"] for item in series
                    if item["split"] == split
                    and item["absolute_error_hz"] is not None
                ])
                for split in ("development", "evaluation")
            },
            "reference_count": len(series),
            "measurement_count": len(all_series),
            "reference_unavailable_count": len(all_series) - len(series),
            "detection_failure_rate": 1.0 - len(valid) / len(series) if series else None,
            "invalid_frame_rejection_rate": (
                sum(item["estimated_hz"] is None for item in series) / len(series)
                if series else None
            ),
            "heuristic_rejection_rate": (
                sum(item["rejected_by_default_threshold"] for item in series) / len(series)
                if series else None
            ),
            "accepted_measurement_count": sum(
                item["accepted_by_default_threshold"] for item in series
            ),
            "error_by_vowel": {
                vowel: summarize_errors([
                    item["absolute_error_hz"] for item in series
                    if item["vowel"] == vowel and item["absolute_error_hz"] is not None
                ])
                for vowel in sorted({item["vowel"] for item in series})
            },
            "error_by_f0_range": {
                pitch_range: summarize_errors([
                    item["absolute_error_hz"] for item in series
                    if item["f0_range"] == pitch_range and item["absolute_error_hz"] is not None
                ])
                for pitch_range in sorted({item["f0_range"] for item in series})
            },
            "error_by_data_origin": {
                origin: summarize_errors([
                    item["absolute_error_hz"] for item in series
                    if item["data_origin"] == origin
                    and item["absolute_error_hz"] is not None
                ])
                for origin in sorted({item["data_origin"] for item in series})
            },
            "error_by_signal_quality": {
                str(snr): summarize_errors([
                    item["absolute_error_hz"] for item in series
                    if item["snr_db"] == snr and item["absolute_error_hz"] is not None
                ])
                for snr in sorted({
                    item["snr_db"] for item in series
                    if item["snr_db"] is not None
                })
            },
            "error_by_recording_condition": {
                device: summarize_errors([
                    item["absolute_error_hz"] for item in series
                    if item["device"] == device and item["absolute_error_hz"] is not None
                ])
                for device in sorted({item["device"] for item in series})
            },
            "accuracy_tolerance_hz": tolerance,
            "analysis_ceiling_hz": FORMANT_ANALYSIS_CEILING_HZ,
            "default_threshold_false_accept_count": sum(
                item["heuristic_score"] >= DEFAULT_RELIABILITY_THRESHOLD
                and item["absolute_error_hz"] is not None
                and item["absolute_error_hz"] > tolerance
                for item in series
            ),
            "default_threshold_unnecessary_rejection_count": sum(
                item["heuristic_score"] < DEFAULT_RELIABILITY_THRESHOLD
                and item["absolute_error_hz"] is not None
                and item["absolute_error_hz"] <= tolerance
                for item in series
            ),
            "score_vs_error_bins": score_bins,
            "score_vs_error_bins_by_data_origin": score_bins_by_origin,
            "score_distribution_by_error": score_distribution_by_accuracy(
                series, tolerance
            ),
            "exploratory_development_threshold": best_threshold,
            "heldout_evaluation_at_exploratory_threshold": heldout_threshold_metrics,
            "heldout_evaluation_at_default_threshold": heldout_default_metrics,
            "heldout_evaluation_by_data_origin": evaluation_by_origin,
            "calibration_status": (
                "insufficient: synthetic-only; threshold is not recommended for natural speech"
                if not any(item["data_origin"] == "external" for item in series)
                else "external references present; confidence claims still require adequate speaker/device coverage"
            ),
        }
    classified = [item for item in classification_results if item["predicted"] != "unknown"]
    classification_correct = [
        item for item in classified if item["expected"] == item["predicted"]
    ]
    result["vowel_classification"] = {
        "known_reference_vowels": len(classification_results),
        "accepted_classification_count": len(classified),
        "classification_coverage": (
            len(classified) / len(classification_results)
            if classification_results else None
        ),
        "accuracy_among_accepted": (
            len(classification_correct) / len(classified) if classified else None
        ),
        "accuracy_including_unknown_as_incorrect": (
            sum(item["expected"] == item["predicted"] for item in classification_results)
            / len(classification_results) if classification_results else None
        ),
        "unknown_rejection_rate": (
            1.0 - len(classified) / len(classification_results)
            if classification_results else None
        ),
        "confusion_counts": vowel_confusion,
        "precision_and_recall_by_vowel": {
            vowel: {
                "precision": (
                    sum(item["expected"] == vowel and item["predicted"] == vowel
                        for item in classification_results)
                    / sum(item["predicted"] == vowel for item in classification_results)
                    if any(item["predicted"] == vowel for item in classification_results)
                    else None
                ),
                "recall": (
                    sum(item["expected"] == vowel and item["predicted"] == vowel
                        for item in classification_results)
                    / sum(item["expected"] == vowel for item in classification_results)
                    if any(item["expected"] == vowel for item in classification_results)
                    else None
                ),
                "reference_count": sum(
                    item["expected"] == vowel for item in classification_results
                ),
                "accepted_count": sum(
                    item["predicted"] == vowel for item in classification_results
                ),
            }
            for vowel in sorted({item["expected"] for item in classification_results})
        },
        "accuracy_by_data_origin": {
            origin: (
                sum(item["expected"] == item["predicted"] for item in classification_results
                    if item["data_origin"] == origin)
                / sum(item["data_origin"] == origin for item in classification_results)
            )
            for origin in sorted({item["data_origin"] for item in classification_results})
        },
        "interpretation": "Performance is limited to the reference labels and recording conditions listed in the manifest.",
    }
    return {
        "metrics": result,
        "observations": observations,
        "classification_observations": classification_results,
    }


def _errors_by(observations, key):
    groups = {}
    for item in observations:
        value = item.get(key)
        if value is None:
           continue
        groups.setdefault(str(value), []).append(item.get("absolute_error_hz"))
    return {name: summarize_errors(values) for name, values in sorted(groups.items())}


def _recording_level_bootstrap(observations, iterations=1000):
    errors_by_recording = {}
    for item in observations:
        error = item.get("absolute_error_hz")
        if error is not None and np.isfinite(error):
            errors_by_recording.setdefault(item["recording_id"], []).append(float(error))
    recording_medians = np.asarray(
        [np.median(errors) for errors in errors_by_recording.values()],
        dtype=np.float64,
    )
    if recording_medians.size < 2:
        return {
            "status": "insufficient_independent_recordings",
            "recording_count": int(recording_medians.size),
            "confidence_interval_95": None,
        }
    rng = np.random.default_rng(94517)
    samples = rng.choice(
        recording_medians,
        size=(iterations, recording_medians.size),
        replace=True,
    )
    bootstrap_medians = np.median(samples, axis=1)
    return {
        "status": "estimated_recording_level_interval",
        "estimand": "median of per-recording median absolute errors",
        "recording_count": int(recording_medians.size),
        "confidence_interval_95": [
            float(np.percentile(bootstrap_medians, 2.5)),
            float(np.percentile(bootstrap_medians, 97.5)),
        ],
        "bootstrap_resamples": iterations,
    }


def _natural_pitch_report(observations, include_speaker_breakdown=True):
    voiced = [item for item in observations if item["reference_voiced"]]
    measured = [item for item in voiced if item["absolute_error_hz"] is not None]
    accepted = [item for item in voiced if item["accepted"]]
    unvoiced = [item for item in observations if not item["reference_voiced"]]
    false_positives = sum(item["accepted"] for item in unvoiced)
    true_positives = len(accepted)
    false_negatives = len(voiced) - true_positives
    raw_errors = [
        abs(item["yin_f0_hz"] - item["reference_f0_hz"])
        for item in voiced
        if item["yin_f0_hz"] is not None and item["reference_f0_hz"] is not None
    ]
    raw_octave_errors = sum(
        abs(abs(math.log2(item["yin_f0_hz"] / item["reference_f0_hz"])) - 1) <= 0.05
        for item in voiced
        if item["yin_f0_hz"] is not None
        and item["reference_f0_hz"] is not None
        and item["reference_f0_hz"] > 0
    )
    def raw_errors_by(key):
        groups = {}
        for item in voiced:
            if item["yin_f0_hz"] is None or item["reference_f0_hz"] is None:
                continue
            value = item.get(key)
            if value is not None:
                groups.setdefault(str(value), []).append(
                    abs(item["yin_f0_hz"] - item["reference_f0_hz"])
                )
        return {name: summarize_errors(values) for name, values in sorted(groups.items())}

    octave_errors = sum(
        abs(abs(math.log2(item["estimated_f0_hz"] / item["reference_f0_hz"])) - 1) <= 0.05
        for item in accepted
    )
    return {
        "reference_voiced_frame_count": len(voiced),
        "reference_unvoiced_frame_count": len(unvoiced),
        "accepted_measurement_count": len(accepted),
        "coverage": len(accepted) / len(voiced) if voiced else None,
        "rejection_rate": 1 - len(accepted) / len(voiced) if voiced else None,
        "candidate_detection_coverage": len(measured) / len(voiced) if voiced else None,
        "accuracy_among_accepted": summarize_errors(
           [item["absolute_error_hz"] for item in accepted]
        ),
        "recording_level_uncertainty": _recording_level_bootstrap(accepted),
        "accuracy_before_harmonic_candidate_selection": summarize_errors(raw_errors),
        "raw_yin_coverage": (
           len([item for item in voiced if item["yin_f0_hz"] is not None]) / len(voiced)
           if voiced else None
        ),
        "raw_yin_octave_error_frequency": (
           raw_octave_errors
           / sum(item["yin_f0_hz"] is not None for item in voiced)
           if any(item["yin_f0_hz"] is not None for item in voiced) else None
        ),
        "raw_yin_error_by_f0_range": raw_errors_by("f0_range"),
        "raw_yin_error_by_recording_condition": raw_errors_by("device"),
        "raw_yin_error_by_snr_db": raw_errors_by("noise_condition"),
        "octave_error_frequency_among_accepted": (
           octave_errors / len(accepted) if accepted else None
        ),
        "voicing_precision": (
           true_positives / (true_positives + false_positives)
           if true_positives + false_positives else None
        ),
        "voicing_recall": true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives else None,
        "unvoiced_false_positive_rate": (
           false_positives / len(unvoiced) if unvoiced else None
        ),
        "absolute_error_by_f0_range_hz": _errors_by(voiced, "f0_range"),
        "absolute_error_by_recording_condition": _errors_by(voiced, "device"),
        "absolute_error_by_snr_db": _errors_by(voiced, "noise_condition"),
        "by_speaker": {
           speaker: _natural_pitch_report([
               item for item in observations if item.get("speaker_id") == speaker
           ], include_speaker_breakdown=False)
           for speaker in sorted({
               item["speaker_id"] for item in observations
               if item.get("speaker_id") is not None
           })
        } if include_speaker_breakdown else {},
    }


def _natural_formant_report(observations):
    by_formant = {}
    for formant, tolerance in FORMANT_TOLERANCES_HZ.items():
        series = [
           item for item in observations
           if item["formant"] == formant and item["reference_hz"] is not None
        ]
        accepted = [item for item in series if item["accepted_by_default_threshold"]]
        accurate = [
           item for item in series
           if item["absolute_error_hz"] is not None
           and item["absolute_error_hz"] <= tolerance
        ]
        false_accepts = [
           item for item in accepted
           if item["absolute_error_hz"] is not None
           and item["absolute_error_hz"] > tolerance
        ]
        unnecessary_rejections = [
           item for item in accurate
           if not item["accepted_by_default_threshold"]
        ]
        by_formant[formant] = {
           **summarize_errors([item["absolute_error_hz"] for item in series]),
           "recording_level_uncertainty": _recording_level_bootstrap(series),
           "reference_count": len(series),
           "accepted_measurement_count": len(accepted),
           "coverage": len(accepted) / len(series) if series else None,
           "detection_failure_rate": (
               sum(item["estimated_hz"] is None for item in series) / len(series)
               if series else None
           ),
           "false_accept_rate_among_accepted": (
               len(false_accepts) / len(accepted) if accepted else None
           ),
           "unnecessary_rejection_rate_among_accurate": (
               len(unnecessary_rejections) / len(accurate) if accurate else None
           ),
           "error_by_vowel": _errors_by(series, "vowel"),
           "error_by_speaker": _errors_by(series, "speaker_id"),
           "error_by_f0_range": _errors_by(series, "f0_range"),
           "error_by_recording_condition": _errors_by(series, "device"),
           "error_by_snr_db": _errors_by(series, "snr_db"),
        }
    return by_formant


def _natural_vowel_report(classifications, include_strata=True):
    references = [item for item in classifications if item.get("expected") is not None]
    accepted = [item for item in references if item["predicted"] != "unknown"]
    correct = [item for item in accepted if item["predicted"] == item["expected"]]
    out_of_inventory = [
        item for item in references
        if item["expected"] not in ("/a/", "/i/", "/u/")
    ]
    confusion = {}
    for item in references:
        row = confusion.setdefault(item["expected"], {})
        row[item["predicted"]] = row.get(item["predicted"], 0) + 1
    labels = sorted({item["expected"] for item in references})
    return {
        "reference_count": len(references),
        "classification_coverage": len(accepted) / len(references) if references else None,
        "accuracy_among_accepted": len(correct) / len(accepted) if accepted else None,
        "unknown_rejection_rate": (
           1 - len(accepted) / len(references) if references else None
        ),
        "out_of_inventory_reference_count": len(out_of_inventory),
        "unknown_false_acceptance_count": sum(
           item["predicted"] != "unknown" for item in out_of_inventory
        ),
        "unknown_false_acceptance_rate": (
           sum(item["predicted"] != "unknown" for item in out_of_inventory)
           / len(out_of_inventory) if out_of_inventory else None
        ),
        "confusion_counts": confusion,
        "precision_and_recall_by_vowel": {
           vowel: {
               "precision": (
                   sum(item["expected"] == vowel and item["predicted"] == vowel
                       for item in references)
                   / sum(item["predicted"] == vowel for item in references)
                   if any(item["predicted"] == vowel for item in references) else None
               ),
               "recall": (
                   sum(item["expected"] == vowel and item["predicted"] == vowel
                       for item in references)
                   / sum(item["expected"] == vowel for item in references)
               ),
               "reference_count": sum(
                   item["expected"] == vowel for item in references
               ),
           }
           for vowel in labels
        },
        "by_f0_range": {
           pitch_range: _natural_vowel_report([
               item for item in references if item.get("f0_range") == pitch_range
           ], include_strata=False)
           for pitch_range in sorted({
               item.get("f0_range") for item in references
               if item.get("f0_range") is not None
           })
        } if include_strata else {},
        "by_speaker": {
           speaker: _natural_vowel_report([
               item for item in references if item.get("speaker_id") == speaker
           ], include_strata=False)
           for speaker in sorted({
               item["speaker_id"] for item in references
               if item.get("speaker_id") is not None
           })
        } if include_strata else {},
    }


def _reviewer_disagreement_report(records):
    pitch_differences = []
    formant_differences = {"f1": [], "f2": [], "f3": []}
    pitch_voicing_disagreements = 0
    unresolved_pitch_references = 0
    for record, _ in records:
        for segment in record["reference_annotations"].get("segments", []):
            reviewers = segment.get("reviewer_annotations", [])
            if len(reviewers) < 2:
                continue
            if record["kind"] in ("pitch", "pitch_formant"):
                voiced = {reviewer.get("voiced") for reviewer in reviewers}
                if len(voiced) > 1:
                    pitch_voicing_disagreements += 1
                values = [
                    reviewer.get("f0_hz") for reviewer in reviewers
                    if reviewer.get("voiced") and reviewer.get("f0_hz") is not None
                ]
                if len(values) >= 2:
                    pitch_differences.extend(
                        abs(left - right)
                        for index, left in enumerate(values)
                        for right in values[index + 1:]
                    )
                if not segment.get("reference_available", True):
                    unresolved_pitch_references += 1
            if record["kind"] in ("formant", "pitch_formant"):
                for index, formant in enumerate(("f1", "f2", "f3")):
                    values = [
                        reviewer["formants_hz"][index]
                        for reviewer in reviewers
                        if reviewer.get("formants_hz")
                        and reviewer["formants_hz"][index] is not None
                    ]
                    if len(values) >= 2:
                        formant_differences[formant].extend(
                            abs(left - right)
                            for offset, left in enumerate(values)
                            for right in values[offset + 1:]
                        )
    return {
        "status": "not_available" if not any(
            pitch_differences
            or values
            or pitch_voicing_disagreements
            or unresolved_pitch_references
            for values in formant_differences.values()
        ) else "reviewer_comparisons_present",
        "pitch_f0_pairwise_absolute_difference_hz": summarize_errors(pitch_differences),
        "pitch_voicing_disagreement_count": pitch_voicing_disagreements,
        "unresolved_pitch_reference_count": unresolved_pitch_references,
        "formant_pairwise_absolute_difference_hz": {
            formant: summarize_errors(values)
            for formant, values in formant_differences.items()
        },
        "interpretation": (
            "Reviewer disagreement is reported separately from estimator error; "
            "unresolved pitch references are excluded from pitch accuracy."
        ),
    }


def _boundary_error_report(references, predictions):
    remaining = set(range(len(predictions)))
    start_errors = []
    end_errors = []
    for reference in references:
        candidates = []
        for index in remaining:
            prediction = predictions[index]
            overlap = max(
                0.0,
                min(reference["end_s"], prediction["end_s"])
                - max(reference["start_s"], prediction["start_s"]),
            )
            if overlap:
                union = max(reference["end_s"], prediction["end_s"]) - min(
                    reference["start_s"], prediction["start_s"]
                )
                candidates.append((overlap / union, index))
        if not candidates:
            continue
        _, selected = max(candidates)
        remaining.remove(selected)
        prediction = predictions[selected]
        start_errors.append(abs(reference["start_s"] - prediction["start_s"]))
        end_errors.append(abs(reference["end_s"] - prediction["end_s"]))
    matched = len(start_errors)
    return {
        "reference_segment_count": len(references),
        "predicted_segment_count": len(predictions),
        "matched_segment_count": matched,
        "missed_reference_count": len(references) - matched,
        "unmatched_prediction_count": len(remaining),
        "reference_coverage": matched / len(references) if references else None,
        "prediction_precision": matched / len(predictions) if predictions else None,
        "start_boundary_absolute_error_s": summarize_errors(start_errors),
        "end_boundary_absolute_error_s": summarize_errors(end_errors),
        "matching_rule": "Greedy maximum-overlap one-to-one matching; positive overlap required.",
        "_start_errors_s": start_errors,
        "_end_errors_s": end_errors,
    }


def _natural_segmentation_report(external_records):
    by_role = {}
    recordings = {}
    for record, signal in external_records:
        references_by_role = record["reference_annotations"].get("segmentations", {})
        if not references_by_role:
            continue
        analysis = dsp.analyze_speech(signal, SAMPLE_RATE)
        times = np.asarray(analysis["times_s"], dtype=np.float64)
        hop_seconds = float(analysis.get("hop_seconds", HOP_LENGTH / SAMPLE_RATE))
        voiced_regions = dsp._mask_regions(
            analysis["voiced"], times, hop_seconds, min_duration_s=0.0, merge_gap_s=0.0
        ) if times.size else []
        predictions_by_role = {
            "speech": analysis["speech_regions"],
            "voicing": voiced_regions,
            "vowel": analysis["vowel_segments"],
        }
        recording_result = {}
        for role, intervals in references_by_role.items():
            active_references = [
                {"start_s": item["start_s"], "end_s": item["end_s"]}
                for item in intervals
                if (
                    role != "speech"
                    or item.get("label", "").strip().lower()
                    not in ("", "silence", "noise", "non-speech", "nonspeech")
                )
                and (
                    role != "voicing"
                    or item.get("label", "").strip().lower()
                    not in ("", "unvoiced", "false", "0", "no")
                )
                and (
                    role != "vowel"
                    or bool(item.get("label", "").strip())
                )
            ]
            predictions = predictions_by_role.get(role)
            if predictions is None:
                continue
            result = _boundary_error_report(active_references, predictions)
            recording_result[role] = {
                key: value for key, value in result.items()
                if not key.startswith("_")
            }
            by_role.setdefault(role, []).append(result)
        recordings[record["recording_id"]] = recording_result

    aggregate = {}
    for role, grouped in by_role.items():
        reference_count = sum(item["reference_segment_count"] for item in grouped)
        prediction_count = sum(item["predicted_segment_count"] for item in grouped)
        matched_count = sum(item["matched_segment_count"] for item in grouped)
        start_errors = [
            error for item in grouped for error in item["_start_errors_s"]
        ]
        end_errors = [
            error for item in grouped for error in item["_end_errors_s"]
        ]
        aggregate[role] = {
            "reference_segment_count": reference_count,
            "predicted_segment_count": prediction_count,
            "matched_segment_count": matched_count,
            "missed_reference_count": reference_count - matched_count,
            "unmatched_prediction_count": prediction_count - matched_count,
            "reference_coverage": (
                matched_count / reference_count if reference_count else None
            ),
            "prediction_precision": (
                matched_count / prediction_count if prediction_count else None
            ),
            "start_boundary_absolute_error_s": summarize_errors(start_errors),
            "end_boundary_absolute_error_s": summarize_errors(end_errors),
            "matching_rule": (
                "Per-recording greedy maximum-overlap one-to-one matching; "
                "positive overlap required."
            ),
        }
    return {
        "status": "evaluated" if aggregate else "not_evaluated_no_reference_boundaries",
        "matching_rule": (
            "Intervals are matched one-to-one by maximum positive temporal overlap; "
            "boundary errors are conditional on a match."
        ),
        "by_role": aggregate,
        "by_recording": recordings,
    }


def evaluate_natural_speech(records, pitch, formants):
    external = [record for record, _ in records if record["data_origin"] == "external"]
    external_records = [
        (record, signal) for record, signal in records
        if record["data_origin"] == "external"
    ]
    speakers = sorted({
        record["speaker_id"] for record in external
        if record.get("speaker_id") is not None
    })
    pitch_observations = [
        item for item in pitch["observations"] if item["data_origin"] == "external"
    ]
    formant_observations = [
        item for item in formants["observations"] if item["data_origin"] == "external"
    ]
    classifications = [
        item for item in formants["classification_observations"]
        if item["data_origin"] == "external"
    ]
    split_by_speaker = {}
    for record in external:
        speaker_id = record.get("speaker_id")
        if speaker_id is not None:
           split_by_speaker.setdefault(speaker_id, set()).add(record["evaluation_split"])
    return {
        "status": (
           "not_evaluated_no_external_references"
           if not external else
           "external_references_present"
        ),
        "dataset": {
           "recording_count": len(external),
           "recording_count_by_split": {
               split: sum(record["evaluation_split"] == split for record in external)
               for split in ("development", "evaluation")
           },
           "speaker_count": len(speakers),
           "speaker_ids": speakers,
           "recording_count_by_speaker": {
               speaker: sum(record.get("speaker_id") == speaker for record in external)
               for speaker in speakers
           },
           "speaker_disjoint_splits": all(len(splits) <= 1 for splits in split_by_speaker.values()),
           "recording_count_by_kind": {
               kind: sum(record["kind"] == kind for record in external)
               for kind in ("pitch", "formant", "pitch_formant", "segmentation")
           },
           "recording_conditions": {
               record["recording_id"]: record["recording_conditions"]
               for record in external
           },
        },
        "pitch": (
           _natural_pitch_report(pitch_observations)
           if pitch_observations else {
               "status": "not_evaluated_no_pitch_reference_recordings",
               "reference_voiced_frame_count": 0,
               "coverage": None,
           }
        ),
        "pitch_reliability_calibration": (
           _calibration_report(
               [
                   item for item in pitch["observations"]
                   if item["data_origin"] == "external"
                   and item["reference_voiced"]
                   and item["absolute_error_hz"] is not None
               ],
               PITCH_TOLERANCE_HZ,
               DEFAULT_RELIABILITY_THRESHOLD,
           )
           if pitch_observations else {
               "status": "not_evaluated_no_pitch_reference_recordings"
           }
        ),
        "formants": (
           _natural_formant_report(formant_observations)
           if formant_observations else {
               "status": "not_evaluated_no_formant_reference_recordings",
               "f1": {"reference_count": 0, "coverage": None},
               "f2": {"reference_count": 0, "coverage": None},
               "f3": {"reference_count": 0, "coverage": None},
           }
        ),
        "formant_reliability_calibration": {
           formant: (
               {
                   "status": "evaluated_on_external_reference_splits",
                   "tolerance_hz": FORMANT_TOLERANCES_HZ[formant],
                   "score_bins": formants["metrics"][formant][
                       "score_bins_by_data_origin"
                   ].get("external", []),
                   "heldout_evaluation": formants["metrics"][formant][
                       "heldout_evaluation_by_data_origin"
                   ].get("external"),
                   "score_semantics": "Uncalibrated heuristic quality score; not a probability.",
               }
               if formant_observations else {
                   "status": "not_evaluated_no_formant_reference_recordings"
               }
           )
           for formant in FORMANT_TOLERANCES_HZ
        },
        "vowel_classification": (
           _natural_vowel_report(classifications)
           if classifications else {
               "status": "not_evaluated_no_reviewed_vowel_references",
               "reference_count": 0,
               "classification_coverage": None,
           }
        ),
        "reviewer_disagreement": _reviewer_disagreement_report(
           external_records
        ),
        "speech_boundary_evaluation": _natural_segmentation_report(external_records),
        "resonance_consistency": {
           "status": "not_evaluated_without_reviewed_natural_vowel_boundaries",
           "usable_frame_coverage": None,
           "limitations": (
               "Synthetic or isolated-vowel results do not establish consistency "
               "during natural connected speech."
           ),
        },
        "alignment": {
           "status": "not_evaluated_without_reviewed_alignment_pairs",
           "speech_and_vowel_segmentation_annotations_imported": sum(
               bool(record["reference_annotations"].get("segmentations"))
               for record in external
           ),
           "manual_boundary_error": None,
           "automatic_dtw_boundary_error": None,
           "normalized_dtw_cost_is_probability": False,
        },
        "calibration_status": (
           "insufficient: no external reference recordings"
           if not external else
           "external data present; no natural-speech probability calibration is claimed"
        ),
    }


def formant_design_baselines(records, data_origin=None):
    values_by_origin = {"external": {}, "synthetic": {}}
    for record, _ in records:
        if record["kind"] != "formant" or record["evaluation_split"] != "development":
            continue
        if data_origin is not None and record["data_origin"] != data_origin:
            continue
        references = record["reference_annotations"].get("segments")
        if references is None:
            references = [record["reference_annotations"]]
        for reference in references:
            vowel = reference.get("vowel")
            frequencies = reference.get("formants_hz")
            if (
                not vowel or not isinstance(frequencies, list)
                or len(frequencies) < 2
                or frequencies[0] is None or frequencies[1] is None
            ):
                continue
            values = values_by_origin[record["data_origin"]].setdefault(vowel, [])
            values.append((float(frequencies[0]), float(frequencies[1])))
    preferred = (
        values_by_origin[data_origin]
        if data_origin is not None
        else values_by_origin["external"]
        if values_by_origin["external"]
        else values_by_origin["synthetic"]
    )
    return {
        {"/a/": "vowel_a", "/i/": "vowel_i", "/u/": "vowel_u"}[vowel]: {
            "f1": float(np.median([value[0] for value in values])),
            "f2": float(np.median([value[1] for value in values])),
        }
        for vowel, values in preferred.items()
        if vowel in ("/a/", "/i/", "/u/")
    }


def evaluate_resonance(records, formants):
    baselines_by_origin = {
        origin: formant_design_baselines(records, data_origin=origin)
        for origin in {record["data_origin"] for record, _ in records}
    }
    classification_by_range = {}
    formant_groups = {}
    centroids = {}
    rng = np.random.default_rng(591)
    for item in formants["observations"]:
        if item["formant"] == "f1":
            f2 = next(
                candidate["estimated_hz"] for candidate in formants["observations"]
                if candidate["recording_id"] == item["recording_id"]
                and candidate["annotation_index"] == item["annotation_index"]
                and candidate["formant"] == "f2"
            )
            classified = dsp.classify_vowel_reference(
                item["estimated_hz"], f2, baselines_by_origin[item["data_origin"]]
            )
            group = classification_by_range.setdefault(
                (item["data_origin"], item["f0_range"]), []
            )
            group.append(classified["label"] == item["vowel"])
        if item["estimated_hz"] is not None:
            formant_groups.setdefault(
                (item["vowel"], item["f0_range"], item["formant"]), []
            ).append(item["estimated_hz"])
    for record, signal in records:
        if (
            record["data_origin"] != "synthetic"
            or record["kind"] != "formant"
            or record["recording_conditions"]["snr_db"] != 20
        ):
            continue
        if record["recording_conditions"]["device"] != "simulated_flat":
            continue
        f0 = record["recording_conditions"]["f0_hz"]
        centroid = dsp.compute_voice_metrics(signal, f0, SAMPLE_RATE)[0]
        if centroid is not None and np.isfinite(centroid):
            centroids.setdefault(record["recording_conditions"]["vowel"], []).append(
                {"f0_hz": f0, "centroid_hz": float(centroid)}
            )

    consistency = {}
    for (vowel, pitch_range, formant), values in sorted(formant_groups.items()):
        median = float(np.median(values))
        consistency.setdefault(vowel, {}).setdefault(pitch_range, {})[formant] = {
            "median_hz": median,
            "median_absolute_deviation_hz": float(
                np.median(np.abs(np.asarray(values) - median))
            ),
            "recording_count": len(values),
        }

    ordered_vowels = sorted({
        reference["vowel"]
        for record, _ in records
        if record["data_origin"] == "synthetic" and record["kind"] == "formant"
        for reference in (
            record["reference_annotations"].get("segments")
            or [record["reference_annotations"]]
        )
    })
    if len(ordered_vowels) >= 2:
        first_vowel, second_vowel = ordered_vowels[:2]
        first_reference = records_for_vowel(records, first_vowel)
        second_reference = records_for_vowel(records, second_vowel)
        first_signal = _source_filter_signal(
            first_reference, 125.0, 40.0, "flat", rng
        )
        second_signal = _source_filter_signal(
            second_reference, 125.0, 40.0, "flat", rng
        )
        transition = dsp.analyze_speech(
            np.concatenate((first_signal[:SAMPLE_RATE // 2], second_signal[:SAMPLE_RATE // 2])),
            SAMPLE_RATE,
            baselines=baselines_by_origin.get("synthetic", {}),
            pitch_min=65,
            pitch_max=800,
            frame_length=1024,
            hop_length=160,
            speech_rms_threshold=0.005,
        )
        accepted = [
            item["vowel"] for item in transition["vowel_segments"]
            if item.get("accepted")
        ]
    else:
        accepted = []

    return {
        "classification_accuracy_by_f0_range": {
            f"{origin}:{pitch_range}": float(np.mean(values))
            for (origin, pitch_range), values in classification_by_range.items()
        },
        "unknown_out_of_scope_reference_rejected": (
            {
                origin: dsp.classify_vowel_reference(
                    950, 3200, baselines
                )["label"] is None
                for origin, baselines in baselines_by_origin.items()
            }
        ),
        "formant_consistency_by_vowel_pitch_and_formant": consistency,
        "simulated_vowel_transition": {
            "expected_sequence": ordered_vowels[:2],
            "detected_accepted_sequence": accepted,
            "boundary_count_correct": len(accepted) == 2,
            "status": "synthetic-only; not natural connected-speech validation",
        },
        "centroid_variation_for_fixed_synthetic_vowel_across_f0": {
            vowel: {
                "by_f0": values,
                "spread_hz": float(
                    max(value["centroid_hz"] for value in values)
                    - min(value["centroid_hz"] for value in values)
                ),
                "interpretation": "Observed spectral-centroid change, not measured articulatory or perceptual drift.",
            }
            for vowel, values in centroids.items()
        },
        "normal_articulation_instability": "not measurable from isolated synthetic vowels; requires reviewed natural speech.",
        "calibration_reference_robustness": "Only tested over the synthetic pitch/noise/device-response grid; not established for speakers or physical devices.",
    }


def records_for_vowel(records, vowel):
    for record, _ in records:
        if record["data_origin"] != "synthetic" or record["kind"] != "formant":
            continue
        if record["reference_annotations"]["vowel"] == vowel:
            return [
                [frequency, bandwidth]
                for frequency, bandwidth in zip(
                    record["reference_annotations"]["formants_hz"],
                    record["reference_annotations"]["bandwidths_hz"],
                )
            ]
    raise ValueError(f"No synthetic formant reference exists for {vowel}.")


def evaluate_dtw():
    rng = np.random.default_rng(814)
    reference = rng.normal(size=(80, 4))
    repeated = np.repeat(reference, 2, axis=0)
    unrelated = np.random.default_rng(815).normal(size=(80, 4))
    pathological = np.vstack((
        reference[:30], np.repeat(reference[30:31], 40, axis=0), reference[30:]
    ))
    cases = (
        ("identical", reference, reference.copy(), 1.0),
        ("two-times-duration", reference, repeated, 2.0),
        ("unrelated", reference, unrelated, None),
        ("pathological-hold", reference, pathological, None),
    )
    results = []
    for name, first, second, _ in cases:
        aligned = dsp.automatic_feature_alignment(first, second)
        path = np.asarray(aligned["path"], dtype=np.int64)
        boundary_errors = []
        if name in ("identical", "two-times-duration"):
            # Ground-truth corresponding interval [15, 65] maps by known time scale.
            mapped = []
            for index in (15, 65):
                matched = path[path[:, 0] == index, 1]
                mapped.append(float(np.median(matched)) if matched.size else np.nan)
            expected = [15.0, 65.0] if name == "identical" else [30.0, 130.0]
            boundary_errors = [
                abs(actual - truth) for actual, truth in zip(mapped, expected)
                if np.isfinite(actual)
            ]
            per_frame_errors = []
            for index in range(len(first)):
                matched = path[path[:, 0] == index, 1]
                if matched.size:
                    truth = float(index if name == "identical" else index * 2)
                    per_frame_errors.append(abs(float(np.median(matched)) - truth))
        else:
            per_frame_errors = []
        results.append({
            "case": name,
            "normalized_mean_cost": aligned["normalized_mean_cost"],
            "reliable": aligned["reliable"],
            "alignment_error_frames": summarize_errors(per_frame_errors),
            "segment_boundary_error_frames": summarize_errors(boundary_errors),
            "max_consecutive_warp_steps": aligned["max_consecutive_warp_steps"],
            "recording_length_ratio": aligned["recording_length_ratio"],
        })
    unrelated = next(item for item in results if item["case"] == "unrelated")
    pathological = next(item for item in results if item["case"] == "pathological-hold")
    return {
        "cases": results,
        "false_alignment_of_unrelated_segments": int(unrelated["reliable"]),
        "pathological_alignment_rejected": not pathological["reliable"],
        "excessive_warp_rejection": pathological["max_consecutive_warp_steps"] > 30
        and not pathological["reliable"],
        "interpretation": "Small synthetic feature benchmark only; DTW cost is not a probability.",
    }


def _write_plots(pitch, formants, reports_dir):
    figure, axis = plt.subplots(figsize=(6, 4))
    pitch_bins_by_origin = pitch["calibration"].get("score_bins_by_data_origin") or {
        "all": pitch["calibration"]["score_bins"]
    }
    for origin, pitch_bins in pitch_bins_by_origin.items():
        axis.plot(
            [item["score_midpoint"] for item in pitch_bins],
            [item["within_tolerance_fraction"] for item in pitch_bins],
            marker="o",
            label=origin,
        )
    axis.set(xlabel="Mean heuristic score bin", ylabel="Fraction within 5 Hz",
             title="Pitch score vs. error (not probability)")
    axis.set_ylim(0, 1.05)
    axis.grid(True, alpha=0.3)
    if len(pitch_bins_by_origin) > 1:
        axis.legend()
    figure.tight_layout()
    figure.savefig(reports_dir / "pitch-score-error.svg")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 4))
    for formant in FORMANT_TOLERANCES_HZ:
        metrics = formants["metrics"][formant]
        bins_by_origin = metrics.get("score_vs_error_bins_by_data_origin") or {
            "all": metrics["score_vs_error_bins"]
        }
        for origin, bins in bins_by_origin.items():
            axis.plot(
                [item["score_midpoint"] for item in bins],
                [item["within_tolerance_fraction"] for item in bins],
                marker="o",
                label=f"{formant.upper()} / {origin}",
            )
    axis.set(xlabel="Mean heuristic score bin",
             ylabel="Fraction within formant tolerance",
             title="Formant score vs. error (not probability)")
    axis.set_ylim(0, 1.05)
    axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(reports_dir / "formant-score-error.svg")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 4))
    names = list(FORMANT_TOLERANCES_HZ)
    medians = [
        formants["metrics"][name]["median_absolute_error"]
        for name in names
    ]
    axis.bar(names, [value if value is not None else 0 for value in medians])
    axis.set(xlabel="Formant", ylabel="Median absolute error (Hz)",
             title="Median formant estimation error")
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(reports_dir / "formant-errors.svg")
    plt.close(figure)


def run(output_dir, manifest_path=MANIFEST_PATH):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = generate_dataset(manifest)
    external_records = load_external_recordings(
        manifest, manifest_directory=manifest_path.parent
    )
    existing_ids = {record["recording_id"] for record, _ in records}
    external_ids = {record["recording_id"] for record, _ in external_records}
    duplicates = sorted(existing_ids & external_ids)
    if duplicates:
        raise ValueError(f"External IDs collide with generated records: {duplicates}.")
    records.extend(external_records)
    output_dir.mkdir(parents=True, exist_ok=True)
    expanded_manifest = {
        **manifest,
        "recordings": [record for record, _ in records],
    }
    pitch = evaluate_pitch(records)
    formants = evaluate_formants(records)
    natural_speech = evaluate_natural_speech(records, pitch, formants)
    report = {
        "dataset": {
            "recording_count_by_origin_and_split": {
                origin: {
                    split: sum(
                        record["data_origin"] == origin
                        and record["evaluation_split"] == split
                        for record, _ in records
                    )
                    for split in ("development", "evaluation")
                }
                for origin in sorted({record["data_origin"] for record, _ in records})
            },
            "external_reference_recording_count": len(external_records),
        },
        "methodology": {
            "reference_source": (
                "Known synthetic generator parameters"
                + (" and explicitly documented external annotations." if external_records else " only.")
            ),
            "pitch_tolerance_hz": PITCH_TOLERANCE_HZ,
            "formant_tolerances_hz": FORMANT_TOLERANCES_HZ,
            "formant_analysis_ceiling_hz": FORMANT_ANALYSIS_CEILING_HZ,
            "formant_analysis_parameters": {
                "estimator": "Praat Burg",
                "maximum_formants": 5,
                "window_length_ms": 25,
                "time_step_ms": 20,
                "pre_emphasis_hz": 50,
                "ceiling_selection": (
                    "5500 Hz application default; the 5000 Hz development candidate "
                    "was not adopted because it regressed the independent /i/ unit fixture."
                ),
            },
            "pitch_harmonic_check": {
                "harmonic_score_min_db": dsp.PITCH_HARMONIC_SCORE_MIN_DB,
                "candidate_margin_min_db": dsp.PITCH_HARMONIC_MARGIN_MIN_DB,
                "minimum_harmonics": 4,
                "interpretation": (
                    "Conservative uncalibrated candidate-support heuristic. Ambiguous "
                    "frames remain missing; neither score nor margin is a probability."
                ),
            },
            "default_heuristic_threshold": DEFAULT_RELIABILITY_THRESHOLD,
            "real_speech_reference_evaluation": (
                "performed on manifest entries with external annotations"
                if external_records else
                "not performed; no independently annotated reference corpus is included"
            ),
            "calibration_interpretation": "Exploratory score thresholds are not probabilities; evaluate by data source and never mix development/evaluation recording IDs.",
        },
        "pitch": {key: value for key, value in pitch.items() if key != "observations"},
        "formants": {key: value for key, value in formants.items() if key != "observations"},
        "resonance_and_vowel": evaluate_resonance(records, formants),
        "dtw": evaluate_dtw(),
        "dtw_limitations": {
            "status": "Existing unit tests cover identical, slowed, noisy, unrelated, and pathological synthetic feature sequences. No ground-truth speech segment alignment corpus is available.",
            "cost_interpretation": "Normalized DTW cost is a distance, not probability or standalone confidence.",
        },
    }
    (output_dir / "dataset_manifest.generated.json").write_text(
        json.dumps(expanded_manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    (output_dir / "synthetic-evaluation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    (output_dir / "natural-speech-evaluation.json").write_text(
        json.dumps(natural_speech, indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_plots(pitch, formants, output_dir)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).with_name("reports"),
        help="Directory for generated manifest, JSON report, and SVG plots.",
    )
    args = parser.parse_args()
    report = run(args.output_dir)
    print(json.dumps({
        "pitch": report["pitch"]["metrics"],
        "formants": report["formants"]["metrics"],
        "reports": str(args.output_dir.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
