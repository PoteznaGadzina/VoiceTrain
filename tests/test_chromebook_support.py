import os
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PyQt5.QtWidgets import QApplication

from app.dialogs import WINDOW_RESOLUTION_PRESETS, build_diagnostic_report
from app.platform_support import (
    chromebook_microphone_help,
    configure_qt_environment,
    detect_runtime_environment,
    downmix_int16_to_mono_bytes,
    mono_to_channels,
    open_input_stream_with_fallback,
    open_output_stream_with_fallback,
    preferred_pitch_pipe_chunk_size,
    prepare_output_pcm,
    resolve_audio_data_dir,
    resolve_input_device,
)
from scripts.build_chromebook_deb import validate_deb


class _FakeStream:
    def __init__(self, callback=None):
        self.callback = callback
        self.started = False
        self.written = []

    def start_stream(self):
        self.started = True

    def stop_stream(self):
        self.started = False

    def close(self):
        pass

    def write(self, data):
        self.written.append(data)


class _FakePyAudio:
    def __init__(self, devices, default_input=None, default_output=None, open_fn=None):
        self._devices = devices
        self._default_input = default_input
        self._default_output = default_output
        self._open_fn = open_fn
        self.terminated = False

    def get_device_count(self):
        return len(self._devices)

    def get_device_info_by_index(self, idx):
        if idx < 0 or idx >= len(self._devices):
            raise IOError("Invalid device index")
        return dict(self._devices[idx])

    def get_default_input_device_info(self):
        if self._default_input is None:
            raise OSError("No default input device")
        if isinstance(self._default_input, Exception):
            raise self._default_input
        return dict(self._default_input)

    def get_default_output_device_info(self):
        if self._default_output is None:
            raise OSError("No default output device")
        return dict(self._default_output)

    def get_host_api_info_by_index(self, idx):
        return {"index": idx, "name": "ALSA"}

    def open(self, **kwargs):
        if self._open_fn is not None:
            return self._open_fn(kwargs)
        return _FakeStream(callback=kwargs.get("stream_callback"))

    def terminate(self):
        self.terminated = True


class ChromebookSupportTests(unittest.TestCase):
    def test_detect_runtime_environment_chromeos_markers(self):
        env_cros = {"DISPLAY": ":0", "SOMMELIER_VERSION": "0.1"}
        info = detect_runtime_environment(
            env=env_cros,
            platform_name="linux",
            path_exists=lambda p: p == "/dev/.cros_milestone",
        )
        self.assertTrue(info["is_linux"])
        self.assertTrue(info["is_chromeos"])
        self.assertFalse(info["is_windows"])

        info_win = detect_runtime_environment(
            env={},
            platform_name="win32",
            path_exists=lambda p: False,
        )
        self.assertTrue(info_win["is_windows"])
        self.assertFalse(info_win["is_chromeos"])

    def test_configure_qt_environment_sommelier_and_windows(self):
        linux_env = {"DISPLAY": ":0"}
        configure_qt_environment(env=linux_env, platform_name="linux")
        self.assertEqual(linux_env["QT_QPA_PLATFORM"], "xcb")
        self.assertEqual(linux_env["QT_AUTO_SCREEN_SCALE_FACTOR"], "1")

        explicit_env = {"DISPLAY": ":0", "QT_QPA_PLATFORM": "wayland"}
        configure_qt_environment(env=explicit_env, platform_name="linux")
        self.assertEqual(explicit_env["QT_QPA_PLATFORM"], "wayland")

        win_env = {}
        configure_qt_environment(env=win_env, platform_name="win32")
        self.assertNotIn("QT_QPA_PLATFORM", win_env)
        self.assertEqual(win_env["QT_AUTO_SCREEN_SCALE_FACTOR"], "1")

    def test_resolve_audio_data_dir_cross_platform(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_app_file = os.path.join(tmp, "app", "main.py")
            os.makedirs(os.path.dirname(fake_app_file), exist_ok=True)

            # Writable source checkout preserves repo/audio
            self.assertEqual(
                resolve_audio_data_dir(
                    fake_app_file,
                    is_frozen=False,
                    env={},
                    platform_name="linux",
                    writable_check=lambda _p: True,
                ),
                os.path.join(tmp, "audio"),
            )

            # Explicit override
            override = os.path.join(tmp, "custom-data")
            self.assertEqual(
                resolve_audio_data_dir(
                    fake_app_file,
                    is_frozen=True,
                    env={"VOICETRAIN_DATA_DIR": override},
                    platform_name="linux",
                ),
                os.path.abspath(override),
            )

            # Windows frozen
            appdata = os.path.join(tmp, "AppData")
            self.assertEqual(
                resolve_audio_data_dir(
                    fake_app_file,
                    is_frozen=True,
                    env={"APPDATA": appdata, "HOME": tmp},
                    platform_name="win32",
                ),
                os.path.join(appdata, "VoiceTrain", "audio"),
            )

            # Linux / Chromebook frozen XDG_DATA_HOME & read-only /opt install
            xdg = os.path.join(tmp, "xdg_data")
            expected_xdg = os.path.join(xdg, "VoiceTrain", "audio")
            self.assertEqual(
                resolve_audio_data_dir(
                    "/opt/voicetrain/app/main.py",
                    is_frozen=False,
                    env={"XDG_DATA_HOME": xdg, "HOME": tmp},
                    platform_name="linux",
                    writable_check=lambda _p: False,
                ),
                expected_xdg,
            )

            # Legacy ~/VoiceTrain/audio preserved if present and XDG dir doesn't exist yet
            legacy = os.path.join(tmp, "VoiceTrain", "audio")
            os.makedirs(legacy, exist_ok=True)
            self.assertEqual(
                resolve_audio_data_dir(
                    fake_app_file,
                    is_frozen=True,
                    env={"XDG_DATA_HOME": xdg, "HOME": tmp},
                    platform_name="linux",
                ),
                legacy,
            )

    def test_resolve_input_device_linux_pulse_fallback(self):
        devices = [
            {"index": 0, "name": "HDA Analog", "maxInputChannels": 0, "defaultSampleRate": 48000},
            {"index": 1, "name": "pulse", "maxInputChannels": 2, "defaultSampleRate": 48000},
        ]
        pa = _FakePyAudio(devices, default_input=OSError("no default"))
        idx, info = resolve_input_device(pa, requested_index=99)
        self.assertEqual(idx, 1)
        self.assertEqual(info["name"], "pulse")

    def test_open_input_stream_with_rate_and_stereo_fallback(self):
        devices = [
            {"index": 0, "name": "pulse", "maxInputChannels": 2, "defaultSampleRate": 48000}
        ]
        captured = []

        def open_fn(kwargs):
            if kwargs["channels"] == 1 or kwargs["rate"] != 48000:
                raise OSError("Unsupported format")
            return _FakeStream(callback=kwargs["stream_callback"])

        pa = _FakePyAudio(devices, default_input=devices[0], open_fn=open_fn)
        stream, actual_rate, actual_ch = open_input_stream_with_fallback(
            pa,
            sample_rate=44100,
            chunk_size=1024,
            callback=lambda data, fc, ti, st: (captured.append(data) or (None, 0)),
        )
        self.assertEqual(actual_rate, 48000)
        self.assertEqual(actual_ch, 2)

        # Verify stereo int16 frame [1000, 3000] downmixes to mono 2000
        stereo_bytes = np.array([1000, 3000, -1000, -3000], dtype=np.int16).tobytes()
        stream.callback(stereo_bytes, 2, None, 0)
        mono_arr = np.frombuffer(captured[0], dtype=np.int16)
        np.testing.assert_array_equal(mono_arr, np.array([2000, -2000], dtype=np.int16))

    def test_open_output_stream_and_prepare_pcm(self):
        devices = [
            {"index": 0, "name": "pulse", "maxOutputChannels": 2, "defaultSampleRate": 48000}
        ]

        def open_fn(kwargs):
            if kwargs["channels"] == 1 or kwargs["rate"] != 48000:
                raise OSError("Unsupported output format")
            return _FakeStream()

        pa = _FakePyAudio(devices, default_output=devices[0], open_fn=open_fn)
        _stream, out_rate, out_ch = open_output_stream_with_fallback(pa, 22050, 1024)
        self.assertEqual(out_rate, 48000)
        self.assertEqual(out_ch, 2)

        src = (np.sin(2.0 * np.pi * 440.0 * np.arange(2205) / 22050.0) * 10000.0).astype(np.int16)
        prepared = prepare_output_pcm(src, 22050, out_rate, out_ch)
        self.assertEqual(prepared.dtype, np.int16)
        self.assertEqual(len(prepared), 4800 * 2)
        np.testing.assert_array_equal(prepared[0::2], prepared[1::2])

        self.assertEqual(
            downmix_int16_to_mono_bytes(mono_to_channels(np.array([123, -456], dtype=np.int16), 2).tobytes(), 2),
            np.array([123, -456], dtype=np.int16).tobytes(),
        )

    def test_chromebook_helpers_and_diagnostic_report(self):
        msg = chromebook_microphone_help("Stream error", is_chromeos=True)
        self.assertIn("Allow Linux to access your microphone", msg)
        self.assertIn("pulseaudio --start", msg)
        self.assertGreaterEqual(preferred_pitch_pipe_chunk_size(512, "linux"), 1024)

        preset_keys = [row[0] for row in WINDOW_RESOLUTION_PRESETS]
        self.assertIn("1366x768", preset_keys)

        report = build_diagnostic_report({}, [])
        self.assertIn("Runtime:", report)
        self.assertIn("Audio server:", report)

    def test_voicetrain_app_survives_missing_pyaudio(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"VOICETRAIN_DATA_DIR": os.path.join(tmp, "audio")}):
                with patch("app.main.pyaudio.PyAudio", side_effect=OSError("PortAudio init failed")):
                    from app.main import VoiceTrainApp

                    win = VoiceTrainApp()
                    try:
                        self.assertIsNone(win.p)
                        self.assertEqual(win.sample_rate, 44100)
                        self.assertEqual(win._get_audio_devices(), [])
                        self.assertTrue(
                            any("PortAudio init failed" in err for err in win.recent_processing_errors)
                        )
                    finally:
                        win.close()

    def test_chromebook_deb_and_tarball_artifacts_valid(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        deb_path = os.path.join(root, "dist", "voicetrain_1.0.0_all.deb")
        tar_path = os.path.join(root, "dist", "VoiceTrain-Chromebook.tar.gz")

        self.assertTrue(os.path.isfile(deb_path), f"Missing {deb_path}")
        info = validate_deb(deb_path)
        self.assertGreaterEqual(info["data_file_count"], 18)

        self.assertTrue(os.path.isfile(tar_path), f"Missing {tar_path}")
        with tarfile.open(tar_path, "r:gz") as tar:
            members = {m.name: m for m in tar.getmembers()}
            for script in (
                "VoiceTrain-Chromebook/install-chromebook.sh",
                "VoiceTrain-Chromebook/run-voicetrain.sh",
                "VoiceTrain-Chromebook/uninstall-chromebook.sh",
            ):
                self.assertIn(script, members)
                self.assertEqual(members[script].mode & 0o777, 0o755)
                payload = tar.extractfile(members[script]).read()
                self.assertNotIn(b"\r\n", payload)
            self.assertIn("VoiceTrain-Chromebook/app/main.py", members)
            self.assertIn("VoiceTrain-Chromebook/app/platform_support.py", members)


if __name__ == "__main__":
    unittest.main()
