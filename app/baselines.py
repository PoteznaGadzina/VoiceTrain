"""Named microphone calibration profiles and stable input-device matching."""

from datetime import datetime, timezone
import json
import math
import os
import uuid


SCHEMA_VERSION = 1


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _strict_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _strict_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_value(item) for item in value]
    return value


def atomic_write_json(path, value):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    temporary = path + ".tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(
                _strict_value(value), handle, indent=2, ensure_ascii=False,
                allow_nan=False,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise


def normalize_device_signature(device_name=None, host_api=None, nominal_sample_rate=None):
    """Normalize stable audio identity fields; intentionally excludes device indices."""
    name = " ".join(str(device_name or "").casefold().split())
    api = " ".join(str(host_api or "").casefold().split())
    try:
        rate = int(round(float(nominal_sample_rate)))
    except (TypeError, ValueError, OverflowError):
        rate = 0
    return {
        "device_name": name,
        "host_api": api,
        "nominal_sample_rate_hz": rate if rate > 0 else None,
    }


def signature_from_device_info(info, host_api_name=None):
    if not isinstance(info, dict):
        return normalize_device_signature()
    return normalize_device_signature(
        info.get("name"),
        host_api_name if host_api_name is not None else info.get("host_api_name"),
        info.get("defaultSampleRate", info.get("nominal_sample_rate_hz")),
    )


def signatures_match(left, right):
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    a = normalize_device_signature(
        left.get("device_name"), left.get("host_api"),
        left.get("nominal_sample_rate_hz"),
    )
    b = normalize_device_signature(
        right.get("device_name"), right.get("host_api"),
        right.get("nominal_sample_rate_hz"),
    )
    return bool(a["device_name"] and a == b)


def make_profile(name="Default", baselines=None, device_signature=None):
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Calibration profile name cannot be empty.")
    return {
        "id": uuid.uuid4().hex,
        "name": clean_name,
        "device_signature": (
            normalize_device_signature(
                device_signature.get("device_name"),
                device_signature.get("host_api"),
                device_signature.get("nominal_sample_rate_hz"),
            ) if isinstance(device_signature, dict) else None
        ),
        "baselines": dict(baselines or {}),
        "created_utc": _utc_now(),
        "updated_utc": _utc_now(),
        "last_used_utc": _utc_now(),
    }


def _normalize_store(store):
    if not isinstance(store, dict):
        raise ValueError("Calibration profile store must be a JSON object.")
    profiles = store.get("profiles")
    if not isinstance(profiles, list):
        raise ValueError("Calibration profile store needs a profiles list.")
    normalized = []
    seen_ids, seen_names = set(), set()
    for profile in profiles:
        if not isinstance(profile, dict):
            raise ValueError("Calibration profiles must be JSON objects.")
        name = str(profile.get("name") or "").strip()
        profile_id = str(profile.get("id") or "").strip()
        baselines = profile.get("baselines")
        if not name or not profile_id or not isinstance(baselines, dict):
            raise ValueError("Each calibration profile needs an id, name, and baselines object.")
        if profile_id in seen_ids or name.casefold() in seen_names:
            raise ValueError("Calibration profile ids and names must be unique.")
        seen_ids.add(profile_id)
        seen_names.add(name.casefold())
        item = dict(profile)
        item.update({
            "id": profile_id,
            "name": name,
            "baselines": baselines,
            "device_signature": (
                normalize_device_signature(
                    profile["device_signature"].get("device_name"),
                    profile["device_signature"].get("host_api"),
                    profile["device_signature"].get("nominal_sample_rate_hz"),
                ) if isinstance(profile.get("device_signature"), dict) else None
            ),
        })
        item.setdefault("created_utc", _utc_now())
        item.setdefault("updated_utc", item["created_utc"])
        item.setdefault("last_used_utc", item["updated_utc"])
        normalized.append(item)
    if not normalized:
        normalized.append(make_profile())
    active_id = str(store.get("active_profile_id") or "")
    if active_id not in seen_ids:
        active_id = normalized[0]["id"]
    return {
        "schema_version": SCHEMA_VERSION,
        "active_profile_id": active_id,
        "profiles": normalized,
    }


def _legacy_baselines(data):
    if not isinstance(data, dict):
        raise ValueError("Legacy calibration file must contain a JSON object.")
    if "baseline_resonance" in data and "vowel_a" not in data:
        return {
            "vowel_a": {
                "pitch": data.get("baseline_pitch"),
                "centroid": data.get("baseline_resonance"),
                "weight": data.get("baseline_weight"),
                "f1": None,
                "f2": None,
            }
        }
    return {
        key: value
        for key, value in data.items()
        if key in ("vowel_a", "vowel_i", "vowel_u", "speaking")
        and isinstance(value, dict)
    }


def load_profile_store(path, legacy_path=None):
    """Read the new profile store or non-destructively migrate baseline.json."""
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as handle:
            return _normalize_store(json.load(handle))
    profiles = []
    if legacy_path and os.path.isfile(legacy_path):
        with open(legacy_path, "r", encoding="utf-8") as handle:
            legacy = _legacy_baselines(json.load(handle))
        profiles.append(make_profile("Default", legacy))
    if not profiles:
        profiles.append(make_profile("Default"))
    store = _normalize_store({
        "schema_version": SCHEMA_VERSION,
        "active_profile_id": profiles[0]["id"],
        "profiles": profiles,
    })
    atomic_write_json(path, store)
    return store


def save_profile_store(path, store):
    normalized = _normalize_store(store)
    atomic_write_json(path, normalized)
    return normalized


def get_profile(store, profile_id=None):
    profiles = store.get("profiles", []) if isinstance(store, dict) else []
    selected_id = profile_id or store.get("active_profile_id")
    return next((item for item in profiles if item.get("id") == selected_id), None)


def select_matching_profile(store, signature, preferred_id=None):
    """Return exact signature match, preferring most recently used among matches."""
    matches = [
        item for item in store.get("profiles", [])
        if signatures_match(item.get("device_signature"), signature)
    ]
    if not matches:
        return None
    matches.sort(
        key=lambda item: (
            item.get("last_used_utc", ""),
            item.get("updated_utc", ""),
            item.get("id", ""),
        ),
        reverse=True,
    )
    preferred = next((item for item in matches if item["id"] == preferred_id), None)
    return preferred or matches[0]


def set_active_profile(store, profile_id):
    result = _normalize_store(store)
    if not any(item["id"] == profile_id for item in result["profiles"]):
        raise ValueError(f"Unknown calibration profile id: {profile_id}")
    result["active_profile_id"] = profile_id
    profile = get_profile(result, profile_id)
    profile["last_used_utc"] = _utc_now()
    return result


def rename_profile(store, profile_id, new_name):
    name = str(new_name or "").strip()
    if not name:
        raise ValueError("Calibration profile name cannot be empty.")
    result = _normalize_store(store)
    profile = get_profile(result, profile_id)
    if profile is None:
        raise ValueError(f"Unknown calibration profile id: {profile_id}")
    if any(item["id"] != profile_id and item["name"].casefold() == name.casefold()
           for item in result["profiles"]):
        raise ValueError(f"A calibration profile named {name!r} already exists.")
    profile["name"] = name
    profile["updated_utc"] = _utc_now()
    return result


def duplicate_profile(store, profile_id, new_name):
    name = str(new_name or "").strip()
    if not name:
        raise ValueError("Calibration profile name cannot be empty.")
    result = _normalize_store(store)
    source = get_profile(result, profile_id)
    if source is None:
        raise ValueError(f"Unknown calibration profile id: {profile_id}")
    if any(item["name"].casefold() == name.casefold() for item in result["profiles"]):
        raise ValueError(f"A calibration profile named {name!r} already exists.")
    duplicate = make_profile(name, source["baselines"])
    result["profiles"].append(duplicate)
    return result, duplicate["id"]


def delete_profile(store, profile_id):
    result = _normalize_store(store)
    if len(result["profiles"]) <= 1:
        raise ValueError("At least one calibration profile must remain.")
    if get_profile(result, profile_id) is None:
        raise ValueError(f"Unknown calibration profile id: {profile_id}")
    result["profiles"] = [
        item for item in result["profiles"] if item["id"] != profile_id
    ]
    if result["active_profile_id"] == profile_id:
        result["active_profile_id"] = result["profiles"][0]["id"]
    return result


def assign_profile_to_device(store, profile_id, signature):
    result = _normalize_store(store)
    profile = get_profile(result, profile_id)
    if profile is None:
        raise ValueError(f"Unknown calibration profile id: {profile_id}")
    profile["device_signature"] = normalize_device_signature(
        signature.get("device_name"),
        signature.get("host_api"),
        signature.get("nominal_sample_rate_hz"),
    )
    profile["updated_utc"] = _utc_now()
    return result
