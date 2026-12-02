"""Validated, checksummed ZIP backup and rollback-capable restore utilities."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import PurePosixPath, PureWindowsPath
import shutil
import stat
import tempfile
import zipfile


BACKUP_VERSION = 1
SCHEMA_VERSION = 1
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024
MAX_MEMBER_UNCOMPRESSED_BYTES = 1024 * 1024 * 1024
_AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".aiff", ".aif", ".mp3"}
_REQUIRED_DATA = {
    "data/settings.json",
    "data/baselines.json",
    "data/target_profiles.json",
    "data/reading_prompts.json",
    "data/practice_log.json",
}
_ALLOWED_DATA_FILES = frozenset(_REQUIRED_DATA | {"data/baseline_legacy.json"})


class BackupValidationError(ValueError):
    """Raised when a backup archive is unsafe or inconsistent."""


def _utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _utc_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _json_bytes(value):
    return json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _read_json_file(path, default):
    if not os.path.isfile(path):
        return default
    with open(path, "r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{os.path.basename(path)} must contain a JSON object.")
    return value


def _target_profile_bytes(settings):
    profiles = settings.get("target_profiles", [])
    if not isinstance(profiles, list) or any(not isinstance(item, dict) for item in profiles):
        raise ValueError("Settings target_profiles must be a list of profile objects.")
    return _json_bytes({
        "schema_version": SCHEMA_VERSION,
        "active_target_profile": settings.get("active_target_profile", "Default"),
        "profiles": profiles,
    })


def _iter_recording_files(recordings_dir):
    for root, dirs, files in os.walk(recordings_dir):
        dirs[:] = [
            name for name in dirs
            if name != "_trash" and os.path.normcase(name) != os.path.normcase("_trash")
        ]
        for name in files:
            extension = os.path.splitext(name)[1].lower()
            if extension not in _AUDIO_EXTENSIONS and extension != ".json":
                continue
            path = os.path.join(root, name)
            relative = os.path.relpath(path, recordings_dir).replace(os.sep, "/")
            if any(part.casefold() == "_trash" for part in relative.split("/")):
                continue
            yield path, relative


def export_backup(archive_path, audio_dir, include_recordings=False):
    """Write all personal JSON stores and optionally audio/clip metadata to a ZIP."""
    audio_dir = os.path.abspath(audio_dir)
    settings = _read_json_file(
        os.path.join(audio_dir, "settings.json"), {"target_profiles": []}
    )
    files = {
        "data/settings.json": _json_bytes(settings),
        "data/baselines.json": _read_bytes_or_default(
            os.path.join(audio_dir, "baselines.json"),
            {"schema_version": 1, "active_profile_id": "", "profiles": []},
        ),
        "data/target_profiles.json": _target_profile_bytes(settings),
        "data/reading_prompts.json": _read_bytes_or_default(
            os.path.join(audio_dir, "reading_prompts.json"), {}
        ),
        "data/practice_log.json": _read_bytes_or_default(
            os.path.join(audio_dir, "practice_log.json"),
            {"schema_version": 1, "days": {}},
        ),
    }
    legacy_baseline = os.path.join(audio_dir, "baseline.json")
    if os.path.isfile(legacy_baseline):
        files["data/baseline_legacy.json"] = _read_bytes_or_default(legacy_baseline, {})

    recording_files = []
    recordings_dir = os.path.join(audio_dir, "recordings")
    if include_recordings and os.path.isdir(recordings_dir):
        recording_files = list(_iter_recording_files(recordings_dir))

    hashes = {
        name: hashlib.sha256(content).hexdigest()
        for name, content in files.items()
    }
    for path, relative in recording_files:
        archive_name = f"data/recordings/{relative}"
        hashes[archive_name] = _sha256_file(path)

    manifest = {
        "backup_version": BACKUP_VERSION,
        "schema_version": SCHEMA_VERSION,
        "created_utc": _utc_iso(),
        "checksums_sha256": hashes,
        "includes_recordings": bool(include_recordings),
    }
    archive_path = os.path.abspath(archive_path)
    os.makedirs(os.path.dirname(archive_path), exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=os.path.basename(archive_path) + ".", suffix=".tmp",
        dir=os.path.dirname(archive_path),
    )
    os.close(fd)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", _json_bytes(manifest))
            for name, content in files.items():
                archive.writestr(name, content)
            for path, relative in recording_files:
                archive.write(path, f"data/recordings/{relative}")
        os.replace(temporary, archive_path)
    except Exception:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise
    return {
        "archive_path": archive_path,
        "file_count": len(files) + len(recording_files),
        "recording_file_count": len(recording_files),
        "includes_recordings": bool(include_recordings),
    }


def _read_bytes_or_default(path, default):
    if not os.path.isfile(path):
        return _json_bytes(default)
    with open(path, "rb") as handle:
        return handle.read()


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_member_name(name):
    if not isinstance(name, str) or not name or "\\" in name:
        raise BackupValidationError("Backup contains an invalid archive path.")
    posix = PurePosixPath(name)
    windows = PureWindowsPath(name)
    if (
        posix.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or any(part in ("", ".", "..") for part in name.split("/"))
    ):
        raise BackupValidationError(f"Unsafe archive path rejected: {name!r}.")
    if name != "manifest.json" and not (
        name in _ALLOWED_DATA_FILES or name.startswith("data/recordings/")
    ):
        raise BackupValidationError(f"Unexpected backup member: {name!r}.")
    if name.startswith("data/recordings/") and any(
        part.casefold() == "_trash" for part in name.split("/")
    ):
        raise BackupValidationError("Backup archives must not contain recordings/_trash.")


def _zip_member_is_symlink(info):
    unix_mode = (info.external_attr >> 16) & 0xFFFF
    return stat.S_ISLNK(unix_mode)


def validate_backup(archive_path):
    """Fully validate manifest, paths, size limits, checksums, and required JSON."""
    try:
        archive = zipfile.ZipFile(archive_path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise BackupValidationError(f"Could not open backup ZIP: {exc}") from exc
    with archive:
        infos = archive.infolist()
        names = set()
        total_size = 0
        for info in infos:
            _validate_member_name(info.filename)
            if info.filename in names:
                raise BackupValidationError(f"Duplicate archive member: {info.filename!r}.")
            names.add(info.filename)
            if info.is_dir() or _zip_member_is_symlink(info):
                raise BackupValidationError("Backup may not contain directory or symbolic-link entries.")
            if info.flag_bits & 0x1:
                raise BackupValidationError("Encrypted ZIP members are not supported.")
            if info.file_size < 0 or info.file_size > MAX_MEMBER_UNCOMPRESSED_BYTES:
                raise BackupValidationError("Backup member exceeds the uncompressed size limit.")
            total_size += info.file_size
            if total_size > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                raise BackupValidationError("Backup exceeds the total uncompressed size limit.")

        if "manifest.json" not in names:
            raise BackupValidationError("Backup is missing manifest.json.")
        try:
            manifest_info = archive.getinfo("manifest.json")
            if manifest_info.file_size > 1024 * 1024:
                raise BackupValidationError("Backup manifest is too large.")
            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError) as exc:
            raise BackupValidationError("Backup manifest is not valid UTF-8 JSON.") from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get("backup_version") != BACKUP_VERSION
            or manifest.get("schema_version") != SCHEMA_VERSION
            or not isinstance(manifest.get("checksums_sha256"), dict)
        ):
            raise BackupValidationError("Unsupported or incomplete backup manifest.")
        checksums = manifest["checksums_sha256"]
        if set(checksums) != names - {"manifest.json"}:
            raise BackupValidationError("Backup manifest members do not match archive contents.")
        for name, expected in checksums.items():
            if not isinstance(expected, str) or len(expected) != 64:
                raise BackupValidationError(f"Invalid SHA-256 checksum for {name!r}.")
            digest = hashlib.sha256()
            try:
                with archive.open(name, "r") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
            except (KeyError, OSError, zipfile.BadZipFile, RuntimeError) as exc:
                raise BackupValidationError(f"Could not read backup member {name!r}.") from exc
            if digest.hexdigest() != expected.lower():
                raise BackupValidationError(f"SHA-256 checksum mismatch for {name!r}.")

        missing = _REQUIRED_DATA - names
        if missing:
            raise BackupValidationError(
                "Backup is missing required data: " + ", ".join(sorted(missing))
            )
        try:
            settings = json.loads(archive.read("data/settings.json").decode("utf-8"))
            targets = json.loads(archive.read("data/target_profiles.json").decode("utf-8"))
            baselines_data = json.loads(archive.read("data/baselines.json").decode("utf-8"))
            for required_json in (
                "data/reading_prompts.json",
                "data/practice_log.json",
            ):
                json.loads(archive.read(required_json).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BackupValidationError("Backup data contains invalid JSON.") from exc
        if (
            not isinstance(settings, dict)
            or not isinstance(targets, dict)
            or not isinstance(targets.get("profiles"), list)
            or any(not isinstance(item, dict) for item in targets["profiles"])
            or not isinstance(baselines_data, dict)
            or not isinstance(baselines_data.get("profiles", []), list)
            or any(not isinstance(item, dict) for item in baselines_data.get("profiles", []))
        ):
            raise BackupValidationError("Settings, calibration, or target profiles have an invalid structure.")
        recording_count = sum(
            name.startswith("data/recordings/") for name in names
        )
        return {
            "manifest": manifest,
            "member_names": sorted(names),
            "recording_file_count": recording_count,
            "settings_profile_count": len(targets["profiles"]),
            "calibration_profile_count": len(baselines_data.get("profiles", [])),
            "includes_recordings": bool(manifest.get("includes_recordings")),
            "uncompressed_size_bytes": total_size,
        }


def create_pre_restore_backup(audio_dir):
    backup_dir = os.path.join(audio_dir, "backups")
    os.makedirs(backup_dir, exist_ok=True)
    path = os.path.join(backup_dir, f"pre_restore_{_utc_stamp()}.zip")
    suffix = 1
    while os.path.exists(path):
        path = os.path.join(
            backup_dir, f"pre_restore_{_utc_stamp()}_{suffix}.zip"
        )
        suffix += 1
    return export_backup(path, audio_dir, include_recordings=True)


def restore_backup(archive_path, audio_dir):
    """Validate first, create pre-restore backup, then replace known files atomically."""
    report = validate_backup(archive_path)
    audio_dir = os.path.abspath(audio_dir)
    os.makedirs(audio_dir, exist_ok=True)
    pre_restore = create_pre_restore_backup(audio_dir)
    archive = zipfile.ZipFile(archive_path, "r")
    with archive, tempfile.TemporaryDirectory(prefix="voicetrain_restore_", dir=audio_dir) as stage:
        staged_targets = {}
        settings = json.loads(archive.read("data/settings.json").decode("utf-8"))
        targets = json.loads(archive.read("data/target_profiles.json").decode("utf-8"))
        settings["target_profiles"] = targets["profiles"]
        settings["active_target_profile"] = targets.get(
            "active_target_profile", settings.get("active_target_profile", "Default")
        )
        content_overrides = {"data/settings.json": _json_bytes(settings)}

        for member in report["member_names"]:
            if member == "manifest.json" or member == "data/target_profiles.json":
                continue
            if member.startswith("data/recordings/"):
                relative = member[len("data/recordings/"):]
                destination = os.path.join(audio_dir, "recordings", *relative.split("/"))
            else:
                destination = os.path.join(audio_dir, member[len("data/"):])
            stage_path = os.path.join(stage, "new", *member.split("/"))
            os.makedirs(os.path.dirname(stage_path), exist_ok=True)
            payload = content_overrides.get(member)
            if payload is None:
                with archive.open(member, "r") as source, open(stage_path, "wb") as target:
                    shutil.copyfileobj(source, target, 1024 * 1024)
            else:
                with open(stage_path, "wb") as target:
                    target.write(payload)
            staged_targets[destination] = stage_path

        original_copies = {}
        replaced = []
        try:
            for index, destination in enumerate(staged_targets):
                os.makedirs(os.path.dirname(destination), exist_ok=True)
                if os.path.isfile(destination):
                    backup_copy = os.path.join(stage, "old", str(index))
                    os.makedirs(os.path.dirname(backup_copy), exist_ok=True)
                    shutil.copy2(destination, backup_copy)
                    original_copies[destination] = backup_copy
                os.replace(staged_targets[destination], destination)
                replaced.append(destination)
        except Exception:
            for destination in reversed(replaced):
                old_copy = original_copies.get(destination)
                if old_copy and os.path.exists(old_copy):
                    os.replace(old_copy, destination)
                elif os.path.exists(destination):
                    os.remove(destination)
            raise

    return {
        **report,
        "pre_restore_backup": pre_restore["archive_path"],
        "restored_file_count": len(staged_targets),
    }
