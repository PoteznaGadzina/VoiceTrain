"""Strict, atomic daily practice statistics and conservative clip backfill."""

from datetime import date, datetime, timedelta, timezone
import json
import math
import os
import re


LOG_SCHEMA_VERSION = 1
_CLIP_STAMP = re.compile(r"^(?:rec|man)_(\d{8})_(\d{6})")


def _strict_number(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) and number >= 0 else float(default)


def _strict_day(value):
    day = value.isoformat() if isinstance(value, date) else str(value)
    try:
        return date.fromisoformat(day).isoformat()
    except ValueError as exc:
        raise ValueError(f"Invalid practice date {day!r}; expected YYYY-MM-DD.") from exc


def _coerce_date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise ValueError(f"Invalid practice date {value!r}; expected YYYY-MM-DD.") from exc


def _clean_day(entry):
    return {
        "voiced_seconds": round(_strict_number(entry.get("voiced_seconds")), 3),
        "clip_count": max(0, int(_strict_number(entry.get("clip_count")))),
        "session_count": max(0, int(_strict_number(entry.get("session_count")))),
        "session_ids": sorted({
            str(item) for item in entry.get("session_ids", [])
            if isinstance(item, str) and item
        }),
    }


def load_practice_log(path):
    if not os.path.isfile(path):
        return {"schema_version": LOG_SCHEMA_VERSION, "days": {}}
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not isinstance(data.get("days", {}), dict):
        raise ValueError("Practice log must contain a days object.")
    days = {}
    for day, entry in data.get("days", {}).items():
        normalized_day = _strict_day(day)
        if not isinstance(entry, dict):
            raise ValueError(f"Practice log entry for {normalized_day} must be an object.")
        days[normalized_day] = _clean_day(entry)
    return {"schema_version": LOG_SCHEMA_VERSION, "days": days}


def save_practice_log(path, log):
    if not isinstance(log, dict) or not isinstance(log.get("days"), dict):
        raise ValueError("Practice log must contain a days object.")
    clean_days = {
        _strict_day(day): _clean_day(entry)
        for day, entry in log["days"].items()
    }
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    temporary = path + ".tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(
                {"schema_version": LOG_SCHEMA_VERSION, "days": clean_days},
                handle, indent=2, allow_nan=False,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise
    return {"schema_version": LOG_SCHEMA_VERSION, "days": clean_days}


def add_practice(
    log, day, *, voiced_seconds=0.0, clip_count=0, session_id=None
):
    result = {
        "schema_version": LOG_SCHEMA_VERSION,
        "days": {key: _clean_day(value) for key, value in log.get("days", {}).items()},
    }
    key = _strict_day(day)
    entry = result["days"].setdefault(key, _clean_day({}))
    entry["voiced_seconds"] = round(
        entry["voiced_seconds"] + _strict_number(voiced_seconds), 3
    )
    entry["clip_count"] += max(0, int(_strict_number(clip_count)))
    if session_id:
        session_id = str(session_id)
        if session_id not in entry["session_ids"]:
            entry["session_ids"].append(session_id)
            entry["session_ids"].sort()
            entry["session_count"] += 1
    return result


def _recording_date(entry):
    metadata = entry.get("stats") if isinstance(entry.get("stats"), dict) else {}
    for key in ("recorded_at_utc", "created_at_utc", "recorded_at", "created_at"):
        raw = metadata.get(key)
        if isinstance(raw, str):
            try:
                return datetime.fromisoformat(raw.replace("Z", "+00:00")).date()
            except ValueError:
                continue
    path = str(entry.get("path") or "")
    match = _CLIP_STAMP.match(os.path.basename(path))
    if match:
        try:
            return datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S").date()
        except ValueError:
            return None
    return None


def _clip_voiced_seconds(metadata):
    explicit = metadata.get("voiced_seconds")
    if explicit is not None:
        return _strict_number(explicit)
    duration = _strict_number(metadata.get("duration"))
    voiced_pct = metadata.get("voiced_frame_percentage")
    if voiced_pct is None:
        return 0.0
    pct = _strict_number(voiced_pct)
    return duration * min(100.0, pct) / 100.0


def backfill_missing_days(log, clip_entries, today=None):
    """Backfill only absent past days; never include trend-excluded/imported clips."""
    today = _coerce_date(today or date.today())
    result = {
        "schema_version": LOG_SCHEMA_VERSION,
        "days": {key: _clean_day(value) for key, value in log.get("days", {}).items()},
    }
    grouped = {}
    for item in clip_entries:
        if not isinstance(item, dict):
            continue
        metadata = item.get("stats") if isinstance(item.get("stats"), dict) else {}
        if metadata.get("exclude_from_trends") or metadata.get("source") == "imported":
            continue
        clip_day = _recording_date(item)
        if clip_day is None or clip_day >= today:
            continue
        grouped.setdefault(clip_day.isoformat(), []).append(metadata)
    for day, clips in grouped.items():
        if day in result["days"]:
            continue
        sessions = {
            str(metadata["session_id"])
            for metadata in clips
            if metadata.get("session_id")
        }
        result["days"][day] = _clean_day({
            "voiced_seconds": sum(_clip_voiced_seconds(item) for item in clips),
            "clip_count": len(clips),
            "session_count": len(sessions) if sessions else min(1, len(clips)),
            "session_ids": list(sessions),
        })
    return result


def calendar_summary(log, today=None, weeks=12):
    today = _coerce_date(today or date.today())
    days = log.get("days", {})

    def active(day):
        item = days.get(day.isoformat(), {})
        return _strict_number(item.get("voiced_seconds")) > 0

    streak_anchor = today if active(today) else today - timedelta(days=1)
    current_streak = 0
    cursor = streak_anchor
    while cursor <= today and active(cursor):
        current_streak += 1
        cursor -= timedelta(days=1)

    longest_streak = 0
    run = 0
    all_dates = sorted(date.fromisoformat(key) for key in days)
    if all_dates:
        cursor = all_dates[0]
        end = min(today, all_dates[-1])
        while cursor <= end:
            if active(cursor):
                run += 1
                longest_streak = max(longest_streak, run)
            else:
                run = 0
            cursor += timedelta(days=1)

    totals = {}
    for span in (7, 30):
        totals[span] = sum(
            _strict_number(days.get((today - timedelta(days=offset)).isoformat(), {}).get("voiced_seconds"))
            for offset in range(span)
        ) / 60.0

    count = max(1, int(weeks)) * 7
    start = today - timedelta(days=count - 1)
    activity = []
    for offset in range(count):
        current = start + timedelta(days=offset)
        item = days.get(current.isoformat(), {})
        activity.append({
            "date": current.isoformat(),
            "voiced_seconds": _strict_number(item.get("voiced_seconds")),
            "clip_count": max(0, int(_strict_number(item.get("clip_count")))),
            "session_count": max(0, int(_strict_number(item.get("session_count")))),
        })
    return {
        "current_streak_days": current_streak,
        "longest_streak_days": longest_streak,
        "voiced_minutes_7d": round(totals[7], 1),
        "voiced_minutes_30d": round(totals[30], 1),
        "activity": activity,
    }


def utc_today():
    return datetime.now(timezone.utc).date()
