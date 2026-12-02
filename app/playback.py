import threading
import time

import numpy as np
import pyaudio
from PyQt5.QtCore import QThread, pyqtSignal

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    librosa = None
    HAS_LIBROSA = False

if __package__:
    from .platform_support import (
        mono_to_channels,
        open_output_stream_with_fallback,
        prepare_output_pcm,
    )
else:
    from platform_support import (
        mono_to_channels,
        open_output_stream_with_fallback,
        prepare_output_pcm,
    )


def playback_time_to_original(playback_t, speed, original_duration_s):
    """Map stretched-buffer playback timestamp back to original clip timeline."""
    dur = max(0.0, float(original_duration_s))
    spd = max(0.1, float(speed))
    return float(np.clip(float(playback_t) * spd, 0.0, dur))


def original_time_to_playback(original_t, speed, stretched_duration_s):
    """Map original clip timestamp onto stretched-buffer playback timeline."""
    dur = max(0.0, float(stretched_duration_s))
    spd = max(0.1, float(speed))
    return float(np.clip(float(original_t) / spd, 0.0, dur))


def apply_edge_ramp(samples, sample_rate, ramp_ms=7.0, fade_in=True, fade_out=True):
    """Apply short raised-cosine ramps (5-10 ms) for click-free seeks and loop boundaries."""
    arr = np.asarray(samples, dtype=np.float32).copy()
    if arr.size == 0 or float(sample_rate) <= 0.0:
        return arr
    n_ramp = max(2, int(round(max(1.0, float(ramp_ms)) * float(sample_rate) / 1000.0)))
    n_in = min(n_ramp, arr.size // 2 if (fade_in and fade_out) else arr.size) if fade_in else 0
    n_out = min(n_ramp, arr.size // 2 if (fade_in and fade_out) else arr.size) if fade_out else 0
    if n_in >= 2:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n_in, endpoint=True)))
        arr[:n_in] *= ramp.astype(np.float32)
    if n_out >= 2:
        ramp = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, n_out, endpoint=True)))
        arr[-n_out:] *= ramp.astype(np.float32)
    return arr


def wsola_time_stretch(samples_float32, sample_rate, speed):
    """Pure-NumPy WSOLA overlap-add time-stretching fallback (pitch-preserving)."""
    y = np.asarray(samples_float32, dtype=np.float32).reshape(-1)
    spd = float(speed)
    if y.size == 0 or abs(spd - 1.0) < 1e-4:
        return y.copy()
    if spd <= 0.0:
        raise ValueError("Playback speed must be positive.")

    sr = max(8000, int(sample_rate))
    win_len = max(256, int(round(0.032 * sr)))
    if win_len % 2 != 0:
        win_len += 1
    if y.size <= win_len:
        target_len = max(1, int(round(y.size / spd)))
        x_old = np.linspace(0.0, 1.0, y.size, endpoint=True)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=True)
        return np.interp(x_new, x_old, y).astype(np.float32)

    syn_hop = win_len // 2
    ana_hop = max(16, int(round(syn_hop * spd)))
    search_rad = max(16, win_len // 4)
    hann = np.hanning(win_len).astype(np.float32)

    target_len = max(win_len, int(round(y.size / spd)))
    out = np.zeros(target_len + win_len, dtype=np.float32)
    norm = np.zeros(target_len + win_len, dtype=np.float32)

    # First frame verbatim
    out[:win_len] += y[:win_len] * hann
    norm[:win_len] += hann ** 2

    out_pos = syn_hop
    ana_pos = ana_hop
    overlap_len = syn_hop

    while out_pos + win_len <= target_len + win_len and ana_pos < y.size:
        lo = max(0, ana_pos - search_rad)
        hi = min(max(0, y.size - win_len), ana_pos + search_rad)
        best_idx = min(ana_pos, max(0, y.size - win_len))
        if hi > lo and out_pos >= overlap_len:
            ref = out[out_pos : out_pos + overlap_len]
            ref_norm = float(np.sqrt(np.sum(ref * ref))) + 1e-8
            best_score = -1.0
            # Step by 4 samples for fast alignment
            for cand in range(lo, hi + 1, 4):
                seg = y[cand : cand + overlap_len]
                seg_norm = float(np.sqrt(np.sum(seg * seg))) + 1e-8
                score = float(np.dot(ref, seg)) / (ref_norm * seg_norm)
                if score > best_score:
                    best_score = score
                    best_idx = cand
        frame = y[best_idx : best_idx + win_len]
        if frame.size < win_len:
            frame = np.pad(frame, (0, win_len - frame.size))
        out[out_pos : out_pos + win_len] += frame * hann
        norm[out_pos : out_pos + win_len] += hann ** 2
        out_pos += syn_hop
        ana_pos = best_idx + ana_hop

    valid = norm[:target_len] > 1e-6
    result = np.zeros(target_len, dtype=np.float32)
    result[valid] = out[:target_len][valid] / norm[:target_len][valid]
    peak = float(np.max(np.abs(result))) if result.size else 0.0
    if peak > 0.98:
        result *= 0.98 / peak
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def time_stretch_audio(samples_float32, sample_rate, speed=1.0, prefer_librosa=True):
    """Pitch-preserving time stretch using librosa when available, else pure-NumPy WSOLA."""
    y = np.asarray(samples_float32, dtype=np.float32).reshape(-1)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    spd = float(speed)
    if y.size == 0 or abs(spd - 1.0) < 1e-4:
        return np.clip(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), -0.98, 0.98).astype(np.float32), "passthrough"

    backend = "wsola"
    stretched = None
    if prefer_librosa and HAS_LIBROSA and hasattr(librosa.effects, "time_stretch") and y.size >= 512:
        try:
            stretched = librosa.effects.time_stretch(y.astype(np.float32), rate=spd)
            backend = "librosa"
        except Exception:
            stretched = None

    if stretched is None:
        stretched = wsola_time_stretch(y, sample_rate, spd)
        backend = "wsola"

    stretched = np.nan_to_num(stretched, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    peak = float(np.max(np.abs(stretched))) if stretched.size else 0.0
    if peak > 0.98:
        stretched *= 0.98 / peak
    return stretched, backend


class TimeStretchWorker(QThread):
    """Compute time-stretched PCM off the Qt UI thread."""

    stretch_ready = pyqtSignal(str, object, int, float, str)
    stretch_failed = pyqtSignal(str, str)

    def __init__(self, cache_key, samples_int16, sample_rate, speed):
        super().__init__()
        self.cache_key = str(cache_key)
        self.samples_int16 = np.asarray(samples_int16, dtype=np.int16).copy()
        self.sample_rate = int(sample_rate)
        self.speed = float(speed)

    def run(self):
        try:
            orig_dur = float(len(self.samples_int16) / max(1, self.sample_rate))
            y = self.samples_int16.astype(np.float32) / 32768.0
            stretched_f, backend = time_stretch_audio(y, self.sample_rate, speed=self.speed)
            pcm = np.clip(stretched_f * 32767.0, -32768, 32767).astype(np.int16)
        except Exception as exc:
            self.stretch_failed.emit(self.cache_key, str(exc))
        else:
            self.stretch_ready.emit(self.cache_key, pcm, self.sample_rate, orig_dur, backend)


class InteractivePlaybackThread(QThread):
    """Non-blocking seekable/loopable playback thread emitting synchronized original-time playhead updates."""

    position_changed = pyqtSignal(float)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        p,
        audio_data,
        sample_rate,
        chunk_size=1024,
        output_device_index=None,
        speed=1.0,
        original_duration_s=None,
        start_time_s=0.0,
        loop_start_s=None,
        loop_end_s=None,
        loop_enabled=False,
    ):
        super().__init__()
        self.p = p
        self.audio_data = np.asarray(audio_data, dtype=np.int16).reshape(-1)
        self.sample_rate = max(1, int(sample_rate))
        self.chunk_size = max(128, int(chunk_size))
        self.output_device_index = output_device_index
        self.speed = max(0.1, float(speed))
        self.stretched_duration_s = float(len(self.audio_data) / self.sample_rate)
        self.original_duration_s = (
            float(original_duration_s)
            if original_duration_s is not None
            else self.stretched_duration_s * self.speed
        )

        self._lock = threading.Lock()
        self._stop_requested = False
        self._pending_seek_s = float(start_time_s) if start_time_s and start_time_s > 0.0 else None
        self._loop_start_s = float(loop_start_s) if loop_start_s is not None else None
        self._loop_end_s = float(loop_end_s) if loop_end_s is not None else None
        self._loop_enabled = bool(loop_enabled)

    def seek(self, original_time_s):
        with self._lock:
            self._pending_seek_s = float(np.clip(original_time_s, 0.0, self.original_duration_s))

    def set_loop_region(self, start_s, end_s, enabled):
        with self._lock:
            self._loop_start_s = float(start_s) if start_s is not None else None
            self._loop_end_s = float(end_s) if end_s is not None else None
            self._loop_enabled = bool(enabled)

    def stop(self):
        with self._lock:
            self._stop_requested = True

    def _orig_to_index(self, orig_s):
        pb_t = original_time_to_playback(orig_s, self.speed, self.stretched_duration_s)
        return int(np.clip(round(pb_t * self.sample_rate), 0, len(self.audio_data)))

    def run(self):
        stream = None
        try:
            if self.p is None:
                raise RuntimeError("Audio output is unavailable.")
            stream, out_rate, out_channels = open_output_stream_with_fallback(
                self.p,
                self.sample_rate,
                self.chunk_size,
                device_index=self.output_device_index,
                pyaudio_module=pyaudio,
            )
            play_rate = max(1, int(out_rate))
            if play_rate != self.sample_rate:
                play_data = prepare_output_pcm(
                    self.audio_data, self.sample_rate, play_rate, 1
                )
            else:
                play_data = self.audio_data
            play_stretched_duration_s = float(len(play_data) / play_rate)

            def _to_index(orig_s):
                pb_t = original_time_to_playback(
                    orig_s, self.speed, play_stretched_duration_s
                )
                return int(np.clip(round(pb_t * play_rate), 0, len(play_data)))

            play_idx = 0
            need_fade_in = True
            last_emit_ts = 0.0
            total = len(play_data)
            if total == 0:
                return

            while True:
                with self._lock:
                    stop_req = self._stop_requested
                    pending_seek = self._pending_seek_s
                    self._pending_seek_s = None
                    loop_enabled = self._loop_enabled
                    loop_s = self._loop_start_s
                    loop_e = self._loop_end_s

                if stop_req:
                    break

                if pending_seek is not None:
                    play_idx = _to_index(pending_seek)
                    need_fade_in = True

                loop_active = (
                    loop_enabled
                    and loop_s is not None
                    and loop_e is not None
                    and loop_e > loop_s + 0.02
                )
                if loop_active:
                    start_idx = _to_index(loop_s)
                    end_idx = _to_index(loop_e)
                    if end_idx <= start_idx + 16:
                        loop_active = False
                    elif play_idx < start_idx or play_idx >= end_idx:
                        play_idx = start_idx
                        need_fade_in = True
                else:
                    start_idx, end_idx = 0, total

                if not loop_active and play_idx >= total:
                    break

                limit = end_idx if loop_active else total
                next_idx = min(limit, play_idx + self.chunk_size)
                chunk_f = play_data[play_idx:next_idx].astype(np.float32)
                if chunk_f.size == 0:
                    if loop_active:
                        play_idx = start_idx
                        need_fade_in = True
                        continue
                    break

                hit_loop_end = loop_active and next_idx >= end_idx
                if need_fade_in or hit_loop_end:
                    chunk_f = apply_edge_ramp(
                        chunk_f,
                        play_rate,
                        ramp_ms=7.0,
                        fade_in=need_fade_in,
                        fade_out=hit_loop_end,
                    )
                    need_fade_in = False

                chunk_pcm = np.clip(chunk_f, -32768.0, 32767.0).astype(np.int16)
                stream.write(mono_to_channels(chunk_pcm, out_channels).tobytes())

                orig_pos = playback_time_to_original(
                    next_idx / float(play_rate), self.speed, self.original_duration_s
                )
                now = time.monotonic()
                if now - last_emit_ts >= 0.04 or next_idx >= limit:
                    self.position_changed.emit(orig_pos)
                    last_emit_ts = now

                if hit_loop_end:
                    play_idx = start_idx
                    need_fade_in = True
                else:
                    play_idx = next_idx
        except Exception as exc:
            self.error_occurred.emit(str(exc))
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
