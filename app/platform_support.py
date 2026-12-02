"""Cross-platform and ChromeOS (Crostini Linux) runtime compatibility helpers."""

import math
import os
import sys

import numpy as np

try:
    import pyaudio as _pyaudio
except ImportError:
    _pyaudio = None


def _home_dir(env):
    if env is not None and env is not os.environ:
        for key in ("HOME", "USERPROFILE"):
            val = env.get(key)
            if val:
                return str(val)
    return os.path.expanduser("~")


def detect_runtime_environment(env=None, platform_name=None, path_exists=None):
    """Detect OS, display server, Qt platform, audio server, and ChromeOS Crostini markers."""
    active_env = os.environ if env is None else env
    plat = str(platform_name or sys.platform)
    plat_lower = plat.lower()
    is_windows = plat_lower.startswith("win")
    is_linux = plat_lower.startswith("linux")
    is_macos = plat_lower == "darwin"
    exists_fn = os.path.exists if path_exists is None else path_exists

    is_chromeos = False
    if is_linux:
        if (
            bool(active_env.get("SOMMELIER_VERSION"))
            or exists_fn("/dev/.cros_milestone")
            or exists_fn("/etc/systemd/user/sommelier@.service")
        ):
            is_chromeos = True
        elif path_exists is None and os.path.exists("/etc/os-release"):
            try:
                with open("/etc/os-release", "r", encoding="utf-8", errors="ignore") as f:
                    if "cros-container" in f.read().lower():
                        is_chromeos = True
            except OSError:
                pass

    audio_server = "unknown"
    if active_env.get("PULSE_SERVER"):
        audio_server = "pulseaudio"
    else:
        xdg_rt = active_env.get("XDG_RUNTIME_DIR")
        if xdg_rt:
            if exists_fn(os.path.join(str(xdg_rt), "pulse")):
                audio_server = "pulseaudio"
            elif exists_fn(os.path.join(str(xdg_rt), "pipewire-0")):
                audio_server = "pipewire"

    return {
        "platform": plat,
        "is_windows": is_windows,
        "is_linux": is_linux,
        "is_macos": is_macos,
        "is_chromeos": is_chromeos,
        "display": str(active_env.get("DISPLAY") or ""),
        "wayland_display": str(active_env.get("WAYLAND_DISPLAY") or ""),
        "qt_qpa_platform": str(active_env.get("QT_QPA_PLATFORM") or ""),
        "audio_server": audio_server,
    }


def configure_qt_environment(env=None, platform_name=None):
    """Set safe Qt/Sommelier environment defaults before creating QApplication."""
    active_env = os.environ if env is None else env
    plat = str(platform_name or sys.platform).lower()

    if plat.startswith("linux"):
        if not active_env.get("QT_QPA_PLATFORM") and active_env.get("DISPLAY"):
            active_env["QT_QPA_PLATFORM"] = "xcb"
        if not active_env.get("QT_AUTO_SCREEN_SCALE_FACTOR"):
            active_env["QT_AUTO_SCREEN_SCALE_FACTOR"] = "1"
    else:
        if not active_env.get("QT_AUTO_SCREEN_SCALE_FACTOR"):
            active_env["QT_AUTO_SCREEN_SCALE_FACTOR"] = "1"
    return active_env


def apply_qt_app_attributes():
    """Enable Qt5 HiDPI attributes before instantiating QApplication."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    for attr_name in ("AA_EnableHighDpiScaling", "AA_UseHighDpiPixmaps"):
        attr = getattr(Qt, attr_name, None)
        if attr is not None:
            QApplication.setAttribute(attr, True)
    rounding_enum = getattr(Qt, "HighDpiScaleFactorRoundingPolicy", None)
    if rounding_enum is not None and hasattr(QApplication, "setHighDpiScaleFactorRoundingPolicy"):
        pass_through = getattr(rounding_enum, "PassThrough", None)
        if pass_through is not None:
            QApplication.setHighDpiScaleFactorRoundingPolicy(pass_through)


def resolve_audio_data_dir(
    app_file,
    is_frozen=None,
    env=None,
    platform_name=None,
    writable_check=None,
):
    """Resolve a writable directory for recordings, baselines, and settings."""
    active_env = os.environ if env is None else env
    override = str(active_env.get("VOICETRAIN_DATA_DIR") or "").strip()
    if override:
        return os.path.abspath(override)

    frozen = bool(getattr(sys, "frozen", False)) if is_frozen is None else bool(is_frozen)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(app_file)))
    is_writable = (
        os.access(repo_root, os.W_OK)
        if writable_check is None
        else bool(writable_check(repo_root))
    )

    if not frozen and is_writable:
        return os.path.join(repo_root, "audio")

    plat = str(platform_name or sys.platform).lower()
    home = _home_dir(active_env)
    if plat.startswith("win"):
        base = active_env.get("APPDATA") or home
        return os.path.join(base, "VoiceTrain", "audio")
    if plat == "darwin":
        return os.path.join(home, "Library", "Application Support", "VoiceTrain", "audio")

    xdg_data = active_env.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share")
    xdg_path = os.path.join(xdg_data, "VoiceTrain", "audio")
    legacy_path = os.path.join(home, "VoiceTrain", "audio")
    if os.path.isdir(legacy_path) and not os.path.exists(xdg_path):
        return legacy_path
    return xdg_path


def resolve_asset_path(filename, app_file=None):
    """Find a bundled or system asset path by filename."""
    candidates = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(os.path.join(meipass, "assets", filename))
    if app_file:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(app_file)))
        candidates.append(os.path.join(repo_root, "assets", filename))
    candidates.extend(
        [
            os.path.join("/opt/voicetrain/assets", filename),
            os.path.join("/usr/share/icons/hicolor/256x256/apps", filename),
            os.path.join("/usr/share/icons/hicolor/128x128/apps", filename),
        ]
    )
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def chromebook_microphone_help(error_message="", is_chromeos=None):
    """Format an audio error message with ChromeOS Crostini mic tips when applicable."""
    base = str(error_message or "Audio device unavailable.").strip()
    if is_chromeos is None:
        env_info = detect_runtime_environment()
        show_cros_help = bool(env_info["is_chromeos"] or env_info["is_linux"])
    else:
        show_cros_help = bool(is_chromeos)
    if not show_cros_help:
        return base
    return (
        f"{base}\n\n"
        "Chromebook / Linux audio checklist:\n"
        "1. Open ChromeOS Settings > Developers > Linux development environment.\n"
        "2. Enable 'Allow Linux to access your microphone' and restart VoiceTrain.\n"
        "3. If audio stopped in the Linux container, run: pulseaudio --start"
    )


def create_pyaudio(pyaudio_module=None):
    """Initialize PyAudio safely, returning (instance, error_message)."""
    mod = pyaudio_module if pyaudio_module is not None else _pyaudio
    if mod is None:
        return None, "PyAudio is not installed."
    try:
        return mod.PyAudio(), None
    except Exception as exc:
        return None, str(exc)


def resolve_input_device(p, requested_index=None):
    """Resolve an input device index and info dict with Linux/PulseAudio fallback."""
    if p is None:
        raise RuntimeError("Audio subsystem (PyAudio) is unavailable.")

    if requested_index is not None:
        try:
            idx = int(requested_index)
            info = p.get_device_info_by_index(idx)
            if int(info.get("maxInputChannels", 0)) > 0:
                return idx, dict(info)
        except Exception:
            pass

    try:
        info = p.get_default_input_device_info()
        if int(info.get("maxInputChannels", 0)) > 0:
            return int(info.get("index", 0)), dict(info)
    except Exception:
        pass

    preferred = None
    fallback = None
    try:
        count = int(p.get_device_count())
    except Exception:
        count = 0

    for idx in range(count):
        try:
            info = p.get_device_info_by_index(idx)
        except Exception:
            continue
        if int(info.get("maxInputChannels", 0)) <= 0:
            continue
        name = str(info.get("name", "")).lower()
        if any(token in name for token in ("pulse", "pipewire", "default")):
            preferred = (idx, dict(info))
            break
        if fallback is None:
            fallback = (idx, dict(info))

    if preferred is not None:
        return preferred
    if fallback is not None:
        return fallback
    raise OSError("No audio input device available.")


def mono_to_channels(samples_int16, channels):
    """Convert 1D int16 mono PCM to interleaved multi-channel int16 PCM."""
    arr = np.asarray(samples_int16, dtype=np.int16).reshape(-1)
    ch = max(1, int(channels))
    if ch == 1 or arr.size == 0:
        return arr
    return np.repeat(arr, ch).astype(np.int16, copy=False)


def downmix_int16_to_mono_bytes(in_data, channels):
    """Downmix interleaved multi-channel int16 bytes to mono int16 bytes."""
    ch = max(1, int(channels))
    if ch == 1:
        return in_data
    raw = np.frombuffer(in_data, dtype=np.int16)
    usable = (raw.size // ch) * ch
    if usable <= 0:
        return b""
    frames = raw[:usable].reshape(-1, ch)
    mono = np.rint(np.mean(frames.astype(np.float32), axis=1))
    mono = np.clip(mono, -32768.0, 32767.0).astype(np.int16)
    return mono.tobytes()


def prepare_output_pcm(samples_int16, src_rate, dst_rate, dst_channels=1):
    """Resample int16 mono PCM if needed and expand to destination channel count."""
    arr = np.asarray(samples_int16, dtype=np.int16).reshape(-1)
    src = max(1, int(src_rate))
    dst = max(1, int(dst_rate))
    if src != dst and arr.size > 0:
        from scipy.signal import resample_poly

        divisor = math.gcd(dst, src)
        up = dst // divisor
        down = src // divisor
        resampled = resample_poly(arr.astype(np.float64), up, down)
        arr = np.clip(np.rint(resampled), -32768.0, 32767.0).astype(np.int16)
    return mono_to_channels(arr, dst_channels)


def _dedupe_positive_ints(values):
    seen = set()
    result = []
    for val in values:
        try:
            iv = int(round(float(val)))
        except (TypeError, ValueError):
            continue
        if iv > 0 and iv not in seen:
            seen.add(iv)
            result.append(iv)
    return result


def open_input_stream_with_fallback(
    p,
    sample_rate,
    chunk_size,
    callback,
    device_index=None,
    pyaudio_module=None,
):
    """Open a PyAudio input stream with sample-rate and stereo-to-mono fallbacks."""
    if p is None:
        raise RuntimeError("Audio subsystem (PyAudio) is unavailable.")
    mod = pyaudio_module if pyaudio_module is not None else _pyaudio
    pa_int16 = getattr(mod, "paInt16", 8)

    candidate_devices = []
    if device_index is not None:
        candidate_devices.append(int(device_index))
    try:
        resolved_idx, resolved_info = resolve_input_device(p, None)
        if resolved_idx not in candidate_devices:
            candidate_devices.append(resolved_idx)
        dev_default_rate = resolved_info.get("defaultSampleRate")
    except Exception:
        dev_default_rate = None
    if None not in candidate_devices:
        candidate_devices.append(None)

    candidate_rates = _dedupe_positive_ints(
        [sample_rate, dev_default_rate, 48000, 44100, 16000]
    )

    last_exc = None
    for dev in candidate_devices:
        for ch in (1, 2):
            def _make_cb(active_ch):
                if active_ch == 1:
                    return callback
                return lambda in_data, frame_count, time_info, status: callback(
                    downmix_int16_to_mono_bytes(in_data, active_ch),
                    frame_count,
                    time_info,
                    status,
                )

            cb = _make_cb(ch)
            for rate in candidate_rates:
                opts = dict(
                    format=pa_int16,
                    channels=ch,
                    rate=rate,
                    input=True,
                    frames_per_buffer=int(chunk_size),
                    stream_callback=cb,
                )
                if dev is not None:
                    opts["input_device_index"] = int(dev)
                try:
                    stream = p.open(**opts)
                    stream.start_stream()
                    return stream, int(rate), int(ch)
                except Exception as exc:
                    last_exc = exc
                    continue

    if last_exc is not None:
        raise last_exc
    raise OSError("Could not open any audio input stream.")


def open_output_stream_with_fallback(
    p,
    sample_rate,
    chunk_size,
    device_index=None,
    pyaudio_module=None,
):
    """Open a PyAudio output stream with sample-rate, channel, and default-device fallbacks."""
    if p is None:
        raise RuntimeError("Audio subsystem (PyAudio) is unavailable.")
    mod = pyaudio_module if pyaudio_module is not None else _pyaudio
    pa_int16 = getattr(mod, "paInt16", 8)

    candidate_devices = []
    dev_default_rate = None
    if device_index is not None:
        idx = int(device_index)
        candidate_devices.append(idx)
        try:
            info = p.get_device_info_by_index(idx)
            dev_default_rate = info.get("defaultSampleRate")
        except Exception:
            pass
    try:
        default_out = p.get_default_output_device_info()
        if dev_default_rate is None:
            dev_default_rate = default_out.get("defaultSampleRate")
    except Exception:
        pass
    candidate_devices.append(None)

    candidate_rates = _dedupe_positive_ints(
        [sample_rate, dev_default_rate, 48000, 44100]
    )

    last_exc = None
    for dev in candidate_devices:
        for ch in (1, 2):
            for rate in candidate_rates:
                opts = dict(
                    format=pa_int16,
                    channels=ch,
                    rate=rate,
                    output=True,
                    frames_per_buffer=int(chunk_size),
                )
                if dev is not None:
                    opts["output_device_index"] = int(dev)
                try:
                    stream = p.open(**opts)
                    return stream, int(rate), int(ch)
                except Exception as exc:
                    last_exc = exc
                    continue

    if last_exc is not None:
        raise last_exc
    raise OSError("Could not open any audio output stream.")


def preferred_pitch_pipe_chunk_size(default_chunk=512, platform_name=None):
    """Use slightly larger output buffers on Linux/ChromeOS to prevent underruns."""
    plat = str(platform_name or sys.platform).lower()
    if plat.startswith("linux"):
        return max(1024, int(default_chunk))
    return int(default_chunk)
