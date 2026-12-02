import copy
import csv
from datetime import datetime, timedelta
import json
import math
import os

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from scipy.signal import resample_poly
import soundfile as sf

if __package__:
    from .dsp import validate_target_profile
else:
    from dsp import validate_target_profile


PRESET_TAGS = ("warmup", "reading", "conversation", "milestone")
VALID_SOURCES = ("vad", "manual", "imported")
MAX_IMPORT_DURATION_S = 120.0


def normalize_tags(tags):
    """Normalize a tag sequence or comma-separated string to deduplicated lowercase strings."""
    if isinstance(tags, str):
        raw_items = tags.split(",")
    elif isinstance(tags, (list, tuple, set)):
        raw_items = tags
    else:
        return []
    result = []
    seen = set()
    for item in raw_items:
        tag = str(item or "").strip().lower()
        if not tag or tag in seen:
            continue
        seen.add(tag)
        result.append(tag)
    return result


def normalize_clip_metadata(meta):
    """Return clip metadata with backward-compatible Tier 2 defaults filled in."""
    if not isinstance(meta, dict):
        return {
            "notes": "",
            "favorite": False,
            "tags": [],
            "source": "vad",
            "exclude_from_trends": False,
        }
    out = dict(meta)
    out.setdefault("notes", "")
    out["favorite"] = bool(out.get("favorite", False))
    out["tags"] = normalize_tags(out.get("tags", []))
    source = str(out.get("source") or "vad").strip().lower()
    out["source"] = source if source in VALID_SOURCES else "vad"
    out["exclude_from_trends"] = bool(out.get("exclude_from_trends", False))
    return out


def sanitize_for_strict_json(obj):
    """Recursively convert NumPy types and non-finite floats to strict JSON-safe values."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [sanitize_for_strict_json(item) for item in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_strict_json(item) for item in obj]
    return str(obj)


def atomic_write_json(path, data):
    """Write strict JSON (no NaN/Infinity) atomically using temp file + os.replace."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    clean = sanitize_for_strict_json(data)
    temp_path = path + ".tmp"
    try:
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(clean, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.flush()
        os.replace(temp_path, path)
    except Exception:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        raise


def supported_import_extensions():
    """Return sorted audio extensions natively supported by the installed soundfile backend."""
    formats = {k.upper() for k in sf.available_formats().keys()}
    exts = [".wav", ".flac", ".ogg"]
    for fmt, ext in (("AIFF", ".aiff"), ("MP3", ".mp3")):
        if fmt in formats and ext not in exts:
            exts.append(ext)
    return exts


def build_import_file_filter():
    exts = supported_import_extensions()
    patterns = " ".join(f"*{ext}" for ext in exts)
    return f"Audio Files ({patterns});;All Files (*)"


class ImportDurationExceededError(ValueError):
    """Raised when an imported audio file exceeds the configured safety ceiling."""

    def __init__(self, duration_s, max_duration_s):
        self.duration_s = float(duration_s)
        self.max_duration_s = float(max_duration_s)
        super().__init__(
            f"Audio file duration ({self.duration_s:.1f}s) exceeds maximum "
            f"import limit ({self.max_duration_s:.0f}s)."
        )


def load_and_prepare_imported_audio(
    source_path,
    target_sample_rate,
    max_duration_s=MAX_IMPORT_DURATION_S,
    trim_to_max=False,
):
    """Decode external audio, downmix to mono, resample if needed, and enforce duration guard."""
    if not source_path or not os.path.exists(source_path):
        raise FileNotFoundError(f"Audio file not found: {source_path}")
    target_sr = max(8000, int(target_sample_rate))
    max_dur = max(1.0, float(max_duration_s))

    try:
        info = sf.info(source_path)
    except Exception as exc:
        raise ValueError(f"Unsupported or unreadable audio file: {exc}") from exc

    src_sr = int(getattr(info, "samplerate", 0) or 0)
    if src_sr <= 0:
        raise ValueError("Audio file reported an invalid sample rate.")
    duration_s = float(getattr(info, "duration", 0.0) or 0.0)
    if duration_s <= 0.05:
        raise ValueError("Audio file is empty or too short (< 50 ms).")
    if duration_s > max_dur and not trim_to_max:
        raise ImportDurationExceededError(duration_s, max_dur)

    frames_to_read = int(round(min(duration_s, max_dur) * src_sr)) if trim_to_max else -1
    try:
        samples, read_sr = sf.read(
            source_path, frames=frames_to_read, dtype="float32", always_2d=True
        )
    except Exception as exc:
        raise ValueError(f"Failed to decode audio file: {exc}") from exc

    if samples.size == 0:
        raise ValueError("Decoded audio contains zero samples.")
    mono = np.mean(samples, axis=1).astype(np.float32)
    if not np.all(np.isfinite(mono)):
        raise ValueError("Decoded audio contains non-finite values.")

    if int(read_sr) != target_sr:
        gcd = math.gcd(int(target_sr), int(read_sr))
        up = int(target_sr) // gcd
        down = int(read_sr) // gcd
        mono = resample_poly(mono.astype(np.float64), up, down).astype(np.float32)

    if len(mono) < int(0.1 * target_sr):
        raise ValueError("Imported audio is too short after resampling.")

    clipped_input = bool(np.max(np.abs(mono)) >= 0.985)
    mono = np.clip(mono, -1.0, 1.0)
    pcm = np.clip(mono * 32767.0, -32768, 32767).astype(np.int16)

    return {
        "pcm": pcm,
        "sample_rate": target_sr,
        "source_sample_rate": int(read_sr),
        "source_channels": int(getattr(info, "channels", samples.shape[1])),
        "source_duration_s": round(duration_s, 2),
        "imported_duration_s": round(len(pcm) / float(target_sr), 2),
        "trimmed_on_import": bool(duration_s > max_dur and trim_to_max),
        "clipped_input": clipped_input,
        "original_filename": os.path.basename(source_path),
    }


def derive_target_profile_from_stats(stats, profile_name="Derived Profile", min_valid_frames=5):
    """Compute 10th-90th percentile target bounds strictly over valid gated voiced frames."""
    frames = stats.get("measurement_frames", []) if isinstance(stats, dict) else []
    if not isinstance(frames, list):
        frames = []

    pitch_vals = []
    res_vals = []
    weight_vals = []
    hnr_vals = []

    for frame in frames:
        if not isinstance(frame, dict):
            continue
        voiced = bool(frame.get("voiced"))
        valid = bool(frame.get("validity"))

        if voiced and valid:
            f0 = frame.get("f0_hz")
            if isinstance(f0, (int, float)) and np.isfinite(f0) and float(f0) > 0:
                pitch_vals.append(float(f0))

            w = frame.get("weight_shift_db")
            if isinstance(w, (int, float)) and np.isfinite(w):
                weight_vals.append(float(w))

            hnr = frame.get("hnr_db")
            if isinstance(hnr, (int, float)) and np.isfinite(hnr):
                hnr_vals.append(float(hnr))

        b_valid = frame.get("brightness_valid")
        if b_valid is True or (b_valid is None and voiced and valid):
            res = frame.get("brightness_relative_pct")
            if res is None:
                res = frame.get("resonance_pct")
            if isinstance(res, (int, float)) and np.isfinite(res):
                res_vals.append(float(res))

    counts = {
        "pitch": len(pitch_vals),
        "resonance": len(res_vals),
        "weight": len(weight_vals),
        "hnr": len(hnr_vals),
    }
    warnings = []
    raw_profile = {
        "name": str(profile_name or "Derived Profile").strip() or "Derived Profile",
        "pitch": None,
        "resonance": None,
        "weight": None,
        "hnr": None,
        "cpp": None,
        "consistency": None,
        "target_percentage": [0.0, 100.0],
    }

    for key, vals, label in (
        ("pitch", pitch_vals, "Pitch"),
        ("resonance", res_vals, "Brightness / Resonance"),
        ("weight", weight_vals, "Vocal Weight (H1*-H2*)"),
        ("hnr", hnr_vals, "Breathiness (HNR)"),
    ):
        if len(vals) < int(min_valid_frames):
            warnings.append(
                f"{label}: only {len(vals)} valid frame(s) (need >= {min_valid_frames}); left unset."
            )
            continue
        p10, p90 = np.percentile(np.asarray(vals, dtype=np.float64), [10.0, 90.0])
        lo = round(float(p10), 1)
        hi = round(float(p90), 1)
        if hi <= lo:
            pad = 1.0 if key in ("pitch", "resonance") else 0.5
            lo = round(lo - pad, 1)
            hi = round(hi + pad, 1)
        raw_profile[key] = [lo, hi]

    validated = validate_target_profile(raw_profile)
    return {
        "profile": validated,
        "counts": counts,
        "warnings": warnings,
    }


def filter_recording_entries(
    entries,
    *,
    query="",
    favorites_only=False,
    required_tags=(),
    source_filter="all",
    date_filter="all",
    now=None,
):
    """Filter recording entries by search text, favorite status, tags, source, and date."""
    q = str(query or "").strip().casefold()
    req_tags = normalize_tags(required_tags)
    src_filter = str(source_filter or "all").strip().lower()
    d_filter = str(date_filter or "all").strip().lower()
    ref_now = now if now is not None else datetime.now()

    filtered = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        meta = normalize_clip_metadata(entry.get("stats"))
        if favorites_only and not meta["favorite"]:
            continue
        if src_filter == "my" and meta["source"] == "imported":
            continue
        if src_filter == "references" and meta["source"] != "imported" and not meta["exclude_from_trends"]:
            continue
        if req_tags:
            clip_tags = set(meta["tags"])
            if not all(tag in clip_tags for tag in req_tags):
                continue

        if d_filter != "all":
            dt = entry.get("timestamp_dt")
            if dt is None:
                continue
            if d_filter == "today" and dt.date() != ref_now.date():
                continue
            elif d_filter == "7d" and dt < ref_now - timedelta(days=7):
                continue
            elif d_filter == "30d" and dt < ref_now - timedelta(days=30):
                continue

        if q:
            haystack = " ".join(
                (
                    str(entry.get("base_label") or ""),
                    os.path.basename(str(entry.get("path") or "")),
                    str(meta.get("notes") or ""),
                    " ".join(meta["tags"]),
                )
            ).casefold()
            if q not in haystack:
                continue

        filtered.append(entry)
    return filtered


def slice_pcm_audio(samples, sample_rate, start_s, end_s, fade_ms=5.0):
    """Trim 1-D int16 PCM samples to [start_s, end_s] with short edge ramps."""
    arr = np.asarray(samples, dtype=np.int16).reshape(-1)
    sr = max(1, int(sample_rate))
    dur_s = len(arr) / float(sr)
    s = max(0.0, float(start_s))
    e = min(dur_s, float(end_s))
    if e <= s + 0.05:
        raise ValueError("Trim selection must be longer than 0.05 seconds.")
    i0 = max(0, int(round(s * sr)))
    i1 = min(len(arr), int(round(e * sr)))
    sliced = arr[i0:i1].astype(np.float32)
    if sliced.size < 4:
        raise ValueError("Trimmed audio segment is too short.")
    n_fade = max(2, int(round(float(fade_ms) * sr / 1000.0)))
    n_fade = min(n_fade, sliced.size // 2)
    if n_fade >= 2:
        ramp_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n_fade, endpoint=True)))
        ramp_out = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, n_fade, endpoint=True)))
        sliced[:n_fade] *= ramp_in.astype(np.float32)
        sliced[-n_fade:] *= ramp_out.astype(np.float32)
    return np.clip(np.round(sliced), -32768, 32767).astype(np.int16)


def export_summary_csv(csv_path, records):
    """Export summary metrics for a list of recording records to a UTF-8 CSV file."""
    columns = [
        "timestamp",
        "filename",
        "source",
        "exclude_from_trends",
        "favorite",
        "tags",
        "duration_s",
        "valid_frame_pct",
        "pitch_median_hz",
        "pitch_p10_hz",
        "pitch_p90_hz",
        "brightness_voiced_hz",
        "brightness_shift_pct",
        "weight_shift_db",
        "hnr_db",
        "cpp_db",
        "target_pct",
        "notes",
    ]
    parent = os.path.dirname(csv_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    count = 0
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for rec in records:
            stats = normalize_clip_metadata(rec.get("stats") or {})
            row = {
                "timestamp": rec.get("timestamp_str", ""),
                "filename": os.path.basename(str(rec.get("path") or "")),
                "source": stats["source"],
                "exclude_from_trends": stats["exclude_from_trends"],
                "favorite": stats["favorite"],
                "tags": ", ".join(stats["tags"]),
                "duration_s": stats.get("duration", ""),
                "valid_frame_pct": stats.get("valid_frame_percentage", ""),
                "pitch_median_hz": stats.get("avg_pitch", ""),
                "pitch_p10_hz": stats.get("pitch_p10", ""),
                "pitch_p90_hz": stats.get("pitch_p90", ""),
                "brightness_voiced_hz": stats.get("brightness_voiced_median_hz", ""),
                "brightness_shift_pct": stats.get("avg_res_pct", ""),
                "weight_shift_db": stats.get("avg_weight_db", ""),
                "hnr_db": stats.get("avg_hnr_db", ""),
                "cpp_db": stats.get("avg_cpp_db", ""),
                "target_pct": stats.get("target_pct", ""),
                "notes": stats.get("notes", ""),
            }
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
            count += 1
    return count


class ImportAudioWorker(QThread):
    """Background worker to decode, normalize, analyze, and persist an external audio file."""

    import_ready = pyqtSignal(str, object)
    import_failed = pyqtSignal(str)

    def __init__(
        self,
        source_path,
        recordings_dir,
        target_sample_rate,
        analyze_clip_fn,
        settings,
        baselines,
        exclude_from_trends=True,
        tags=(),
        trim_to_max=False,
        max_duration_s=MAX_IMPORT_DURATION_S,
        session_id="imported",
    ):
        super().__init__()
        self.source_path = source_path
        self.recordings_dir = recordings_dir
        self.target_sample_rate = int(target_sample_rate)
        self.analyze_clip_fn = analyze_clip_fn
        self.settings = copy.deepcopy(settings)
        self.baselines = copy.deepcopy(baselines)
        self.exclude_from_trends = bool(exclude_from_trends)
        self.tags = normalize_tags(tags)
        self.trim_to_max = bool(trim_to_max)
        self.max_duration_s = float(max_duration_s)
        self.session_id = str(session_id)

    def run(self):
        try:
            prep = load_and_prepare_imported_audio(
                self.source_path,
                self.target_sample_rate,
                max_duration_s=self.max_duration_s,
                trim_to_max=self.trim_to_max,
            )
            os.makedirs(self.recordings_dir, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            wav_path = os.path.join(self.recordings_dir, f"imp_{stamp}.wav")
            sf.write(wav_path, prep["pcm"], prep["sample_rate"], subtype="PCM_16")

            stats = self.analyze_clip_fn(
                prep["pcm"],
                sample_rate=prep["sample_rate"],
                settings=self.settings,
                baselines=self.baselines,
            )
            metadata = normalize_clip_metadata(stats)
            metadata.update(
                {
                    "analysis_status": "complete",
                    "source": "imported",
                    "exclude_from_trends": self.exclude_from_trends,
                    "tags": self.tags,
                    "original_filename": prep["original_filename"],
                    "imported_clipped": prep["clipped_input"],
                    "trimmed_on_import": prep["trimmed_on_import"],
                    "session_id": self.session_id,
                    "sample_rate": prep["sample_rate"],
                }
            )
            meta_path = os.path.splitext(wav_path)[0] + ".json"
            atomic_write_json(meta_path, metadata)
        except Exception as exc:
            self.import_failed.emit(str(exc))
        else:
            self.import_ready.emit(wav_path, metadata)


class BatchReanalyzeWorker(QThread):
    """Background worker to re-analyze multiple clips while preserving user metadata."""

    progress = pyqtSignal(int, int, str)
    clip_updated = pyqtSignal(str)
    finished_batch = pyqtSignal(object)

    def __init__(self, paths, analyze_clip_fn, settings, baselines):
        super().__init__()
        self.paths = [str(p) for p in paths]
        self.analyze_clip_fn = analyze_clip_fn
        self.settings = copy.deepcopy(settings)
        self.baselines = copy.deepcopy(baselines)
        self._cancel_requested = False

    def cancel(self):
        self._cancel_requested = True

    def run(self):
        total = len(self.paths)
        succeeded = 0
        failed = []
        cancelled = False

        for idx, wav_path in enumerate(self.paths):
            if self._cancel_requested:
                cancelled = True
                break
            name = os.path.basename(wav_path)
            self.progress.emit(idx, total, name)
            meta_path = os.path.splitext(wav_path)[0] + ".json"

            existing = {}
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as handle:
                        loaded = json.load(handle)
                    if isinstance(loaded, dict):
                        existing = loaded
                except Exception:
                    existing = {}

            try:
                samples, sr = sf.read(wav_path, dtype="int16", always_2d=True)
                mono = np.mean(samples.astype(np.float32), axis=1).astype(np.int16)
                stats = self.analyze_clip_fn(
                    mono,
                    sample_rate=int(sr),
                    settings=self.settings,
                    baselines=self.baselines,
                )
                preserved = normalize_clip_metadata(existing)
                merged = dict(existing)
                merged.update(stats)
                merged["analysis_status"] = "complete"
                merged["analysis_error"] = None
                for key in (
                    "notes",
                    "favorite",
                    "tags",
                    "source",
                    "exclude_from_trends",
                ):
                    merged[key] = preserved[key]
                for opt_key in ("original_filename", "trim_bounds"):
                    if opt_key in existing:
                        merged[opt_key] = existing[opt_key]
                atomic_write_json(meta_path, merged)
                succeeded += 1
                self.clip_updated.emit(wav_path)
            except Exception as exc:
                failed.append((name, str(exc)))

        self.progress.emit(total if not cancelled else succeeded + len(failed), total, "")
        self.finished_batch.emit(
            {
                "total": total,
                "succeeded": succeeded,
                "failed": failed,
                "cancelled": cancelled,
            }
        )
