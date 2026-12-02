import math

import numpy as np
from PyQt5.QtCore import QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

if __package__:
    from .dsp import HAS_PARSELMOUTH, classify_vowel_reference
    from .meters import VowelSpacePlot, draw_outlined_text
else:
    from dsp import HAS_PARSELMOUTH, classify_vowel_reference
    from meters import VowelSpacePlot, draw_outlined_text


SOVT_PRESETS = {
    "lip_trill": {
        "label": "Lip Trills (Gentle Siren)",
        "cue": "Relax your lips and glide gently up and down in pitch with steady airflow.",
    },
    "straw_phonation": {
        "label": "Straw Phonation (Steady Hum)",
        "cue": "Hum steadily through a narrow straw; focus on smooth voicing without pushing.",
    },
    "hum_siren": {
        "label": "Gentle Hum Siren (Low → High → Low)",
        "cue": "Hum on /m/ or /n/ and trace the smooth guide curve up and back down.",
    },
}


class VoicedSessionTimer:
    """Track active voiced speaking time separately from wall-clock silence and manage rest cues."""

    def __init__(self, rest_cue_enabled=True, rest_cue_interval_min=15.0):
        self.rest_cue_enabled = bool(rest_cue_enabled)
        self.rest_cue_interval_min = max(1.0, float(rest_cue_interval_min))
        self.total_session_seconds = 0.0
        self.voiced_seconds = 0.0
        self.rest_cue_active = False
        self._next_cue_voiced_s = self.rest_cue_interval_min * 60.0

    def configure(self, rest_cue_enabled=True, rest_cue_interval_min=15.0):
        self.rest_cue_enabled = bool(rest_cue_enabled)
        self.rest_cue_interval_min = max(1.0, float(rest_cue_interval_min))
        if not self.rest_cue_enabled:
            self.rest_cue_active = False
        elif not self.rest_cue_active:
            target = self.voiced_seconds + self.rest_cue_interval_min * 60.0
            if self._next_cue_voiced_s > target:
                self._next_cue_voiced_s = target

    def tick(self, dt_s, is_voiced, paused=False):
        dt = max(0.0, float(dt_s))
        if dt <= 0.0:
            return self.rest_cue_active
        self.total_session_seconds += dt
        if bool(is_voiced) and not bool(paused):
            self.voiced_seconds += dt
        if (
            self.rest_cue_enabled
            and not self.rest_cue_active
            and self.voiced_seconds >= self._next_cue_voiced_s
        ):
            self.rest_cue_active = True
        return self.rest_cue_active

    def snooze(self, minutes=5.0):
        self.rest_cue_active = False
        self._next_cue_voiced_s = self.voiced_seconds + max(0.5, float(minutes)) * 60.0

    def reset_cue(self):
        self.rest_cue_active = False
        self._next_cue_voiced_s = self.voiced_seconds + self.rest_cue_interval_min * 60.0

    def reset_session(self):
        self.total_session_seconds = 0.0
        self.voiced_seconds = 0.0
        self.rest_cue_active = False
        self._next_cue_voiced_s = self.rest_cue_interval_min * 60.0


class TargetHoldDrillState:
    """Target Hold drill state machine with confidence gating and brief consonant grace window."""

    METRIC_PAIRS = ("pitch_brightness", "pitch_weight")

    def __init__(self, metric_pair="pitch_brightness", goal_seconds=5.0, grace_seconds=0.20):
        self.metric_pair = metric_pair if metric_pair in self.METRIC_PAIRS else "pitch_brightness"
        self.goal_seconds = float(np.clip(float(goal_seconds), 1.0, 30.0))
        self.grace_seconds = float(np.clip(float(grace_seconds), 0.15, 0.25))
        self.held_seconds = 0.0
        self.grace_elapsed = 0.0
        self.in_grace = False
        self.in_target = False
        self.completed_count = 0
        self.status_reason = "Waiting for reliable voiced speech"

    def set_goal_seconds(self, goal_seconds):
        self.goal_seconds = float(np.clip(float(goal_seconds), 1.0, 30.0))
        self.held_seconds = min(self.held_seconds, self.goal_seconds)

    def set_metric_pair(self, metric_pair):
        if metric_pair in self.METRIC_PAIRS and metric_pair != self.metric_pair:
            self.metric_pair = metric_pair
            self.reset()

    def reset(self):
        self.held_seconds = 0.0
        self.grace_elapsed = 0.0
        self.in_grace = False
        self.in_target = False
        self.status_reason = "Ready"

    @staticmethod
    def _in_bounds(value, bounds):
        if (
            value is None
            or not isinstance(bounds, (list, tuple))
            or len(bounds) != 2
            or not np.isfinite(value)
        ):
            return False
        lo, hi = float(bounds[0]), float(bounds[1])
        return lo <= float(value) <= hi

    def update(
        self,
        dt_s,
        *,
        valid_voiced,
        pitch_hz=None,
        brightness_pct=None,
        brightness_valid=False,
        weight_shift_db=None,
        weight_valid=False,
        pitch_bounds=None,
        brightness_bounds=None,
        weight_bounds=None,
        paused=False,
    ):
        dt = max(0.0, float(dt_s))
        if paused:
            self.in_target = False
            self.in_grace = False
            self.status_reason = "Paused during audio playback"
            return self.snapshot()

        if not valid_voiced or pitch_hz is None or not np.isfinite(pitch_hz):
            valid_frame = False
            reason = "Waiting for reliable voiced speech"
        elif not self._in_bounds(pitch_hz, pitch_bounds):
            valid_frame = False
            reason = "Pitch outside target range"
        elif self.metric_pair == "pitch_brightness":
            if not brightness_valid or brightness_pct is None or not np.isfinite(brightness_pct):
                valid_frame = False
                reason = "Brightness reference unavailable or frame rejected"
            elif not self._in_bounds(brightness_pct, brightness_bounds):
                valid_frame = False
                reason = "Brightness outside target range"
            else:
                valid_frame = True
                reason = "In target (Pitch + Brightness)"
        else:
            if not weight_valid or weight_shift_db is None or not np.isfinite(weight_shift_db):
                valid_frame = False
                reason = "Vocal weight proxy unavailable or low-confidence"
            elif not self._in_bounds(weight_shift_db, weight_bounds):
                valid_frame = False
                reason = "Vocal weight outside target range"
            else:
                valid_frame = True
                reason = "In target (Pitch + Vocal Weight)"

        if valid_frame:
            self.in_target = True
            self.in_grace = False
            self.grace_elapsed = 0.0
            self.held_seconds = min(self.goal_seconds, self.held_seconds + dt)
            if self.held_seconds >= self.goal_seconds:
                self.completed_count += 1
                self.held_seconds = 0.0
                reason = f"Hold complete! ({self.completed_count})"
        else:
            self.in_target = False
            if self.held_seconds > 0.0:
                self.grace_elapsed += dt
                if self.grace_elapsed <= self.grace_seconds:
                    self.in_grace = True
                    reason = f"Grace window ({reason})"
                else:
                    self.in_grace = False
                    self.held_seconds = 0.0
            else:
                self.in_grace = False
                self.grace_elapsed = 0.0

        self.status_reason = reason
        return self.snapshot()

    def snapshot(self):
        progress = self.held_seconds / max(1e-6, self.goal_seconds)
        return {
            "held_seconds": self.held_seconds,
            "goal_seconds": self.goal_seconds,
            "progress": float(np.clip(progress, 0.0, 1.0)),
            "in_target": self.in_target,
            "in_grace": self.in_grace,
            "completed_count": self.completed_count,
            "status_reason": self.status_reason,
        }


class SOVTDrillState:
    """SOVT / Pitch Siren drill: evaluates voicing continuity and pitch smoothness only."""

    def __init__(self, preset="lip_trill", duration_s=30.0, cycle_s=6.0):
        self.preset = preset if preset in SOVT_PRESETS else "lip_trill"
        self.duration_s = float(np.clip(float(duration_s), 5.0, 180.0))
        self.cycle_s = max(2.0, float(cycle_s))
        self.reset()

    def reset(self):
        self.active_seconds = 0.0
        self.voiced_seconds = 0.0
        self.pitch_trail = []  # list of (elapsed_s, pitch_hz or None)
        self._last_voiced_pitch = None
        self._step_deltas_st = []

    def guide_hz(self, t_s, low_hz, high_hz):
        lo = max(50.0, float(low_hz))
        hi = max(lo + 5.0, float(high_hz))
        if self.preset == "straw_phonation":
            return 0.5 * (lo + hi)
        phase = 0.5 - 0.5 * math.cos(2.0 * math.pi * (float(t_s) / self.cycle_s))
        return float(math.exp(math.log(lo) + phase * (math.log(hi) - math.log(lo))))

    def update(self, dt_s, *, valid_voiced, pitch_hz=None, paused=False):
        if paused:
            return self.snapshot()
        dt = max(0.0, float(dt_s))
        self.active_seconds += dt
        if valid_voiced and pitch_hz is not None and np.isfinite(pitch_hz) and pitch_hz > 0:
            p_val = float(pitch_hz)
            self.voiced_seconds += dt
            self.pitch_trail.append((self.active_seconds, p_val))
            if self._last_voiced_pitch is not None and self._last_voiced_pitch > 0:
                delta_st = abs(12.0 * math.log2(p_val / self._last_voiced_pitch))
                self._step_deltas_st.append(delta_st)
            self._last_voiced_pitch = p_val
        else:
            self.pitch_trail.append((self.active_seconds, None))
            self._last_voiced_pitch = None
        if len(self.pitch_trail) > 300:
            self.pitch_trail = self.pitch_trail[-300:]
        return self.snapshot()

    def snapshot(self):
        continuity_pct = (
            100.0 * self.voiced_seconds / self.active_seconds
            if self.active_seconds > 0
            else 0.0
        )
        median_step_st = (
            float(np.median(self._step_deltas_st)) if self._step_deltas_st else None
        )
        return {
            "active_seconds": self.active_seconds,
            "duration_s": self.duration_s,
            "voiced_seconds": self.voiced_seconds,
            "continuity_pct": float(continuity_pct),
            "median_step_st": median_step_st,
            "smooth": (median_step_st is not None and median_step_st <= 1.5),
            "complete": self.active_seconds >= self.duration_s,
        }


class VowelSweepDrillState:
    """Guided /u/ -> /a/ -> /i/ resonance sweep state machine with calibration/Parselmouth guards."""

    SEQUENCE = ("/u/", "/a/", "/i/")
    VOWEL_KEYS = {"/u/": "vowel_u", "/a/": "vowel_a", "/i/": "vowel_i"}

    def __init__(self, hold_goal_s=1.0):
        self.hold_goal_s = max(0.3, float(hold_goal_s))
        self.reset()

    def reset(self):
        self.step_index = 0
        self.step_hold_s = 0.0
        self.completed_sweeps = 0
        self.brightness_by_vowel = {v: [] for v in self.SEQUENCE}
        self.last_detected_vowel = None

    @classmethod
    def check_readiness(cls, baselines, has_parselmouth=HAS_PARSELMOUTH):
        if not has_parselmouth:
            return {
                "ready": False,
                "missing_vowels": list(cls.SEQUENCE),
                "reason": "Optional dependency praat-parselmouth is unavailable for live F1/F2 vowel tracking.",
            }
        missing = []
        bases = baselines if isinstance(baselines, dict) else {}
        for label in cls.SEQUENCE:
            entry = bases.get(cls.VOWEL_KEYS[label])
            if not isinstance(entry, dict):
                missing.append(label)
                continue
            f1, f2 = entry.get("f1"), entry.get("f2")
            try:
                ok = f1 is not None and f2 is not None and np.isfinite(float(f1)) and np.isfinite(float(f2))
            except (TypeError, ValueError):
                ok = False
            if not ok:
                missing.append(label)
        if missing:
            return {
                "ready": False,
                "missing_vowels": missing,
                "reason": f"Calibrate {', '.join(missing)} in the Calibration Wizard to enable guided vowel sweep.",
            }
        return {"ready": True, "missing_vowels": [], "reason": "Ready"}

    @property
    def target_vowel(self):
        return self.SEQUENCE[self.step_index]

    def update(
        self,
        dt_s,
        *,
        valid_voiced,
        f1_hz=None,
        f2_hz=None,
        formant_valid=False,
        brightness_pct=None,
        brightness_valid=False,
        baselines=None,
        paused=False,
    ):
        if paused:
            return self.snapshot()
        if (
            not valid_voiced
            or not formant_valid
            or f1_hz is None
            or f2_hz is None
            or not np.isfinite(f1_hz)
            or not np.isfinite(f2_hz)
        ):
            self.last_detected_vowel = None
            return self.snapshot()

        cls = classify_vowel_reference(float(f1_hz), float(f2_hz), baselines or {})
        detected = cls.get("label")
        self.last_detected_vowel = detected
        if detected == self.target_vowel:
            self.step_hold_s += max(0.0, float(dt_s))
            if brightness_valid and brightness_pct is not None and np.isfinite(brightness_pct):
                self.brightness_by_vowel[detected].append(float(brightness_pct))
            if self.step_hold_s >= self.hold_goal_s:
                self.step_hold_s = 0.0
                self.step_index += 1
                if self.step_index >= len(self.SEQUENCE):
                    self.step_index = 0
                    self.completed_sweeps += 1
        return self.snapshot()

    def snapshot(self):
        return {
            "target_vowel": self.target_vowel,
            "step_index": self.step_index,
            "step_hold_s": self.step_hold_s,
            "hold_goal_s": self.hold_goal_s,
            "completed_sweeps": self.completed_sweeps,
            "last_detected_vowel": self.last_detected_vowel,
            "median_brightness": {
                k: (round(float(np.median(vals)), 1) if vals else None)
                for k, vals in self.brightness_by_vowel.items()
            },
        }


class DecouplingDrillState:
    """Pitch vs. Vocal Weight decoupling drill tracking steady weight across pitch steps."""

    def __init__(self, pitch_bounds=(165.0, 255.0), weight_bounds=(-8.0, -1.0)):
        self.pitch_bounds = tuple(map(float, pitch_bounds))
        self.weight_bounds = tuple(map(float, weight_bounds))
        self.reset()

    def set_bounds(self, pitch_bounds, weight_bounds):
        if isinstance(pitch_bounds, (list, tuple)) and len(pitch_bounds) == 2:
            self.pitch_bounds = (float(pitch_bounds[0]), float(pitch_bounds[1]))
        if isinstance(weight_bounds, (list, tuple)) and len(weight_bounds) == 2:
            self.weight_bounds = (float(weight_bounds[0]), float(weight_bounds[1]))

    def pitch_targets(self):
        lo, hi = self.pitch_bounds
        if hi <= lo:
            lo, hi = 165.0, 255.0
        mid = 0.5 * (lo + hi)
        return (lo + 0.15 * (hi - lo), mid, hi - 0.15 * (hi - lo))

    def reset(self):
        self.points = []  # list of (pitch_hz, weight_db, in_weight_band)
        self.steps_visited = set()
        self.weight_confidence_warning = False
        self.valid_weight_frames = 0
        self.in_band_weight_frames = 0

    def update(
        self,
        *,
        valid_voiced,
        pitch_hz=None,
        weight_shift_db=None,
        weight_valid=False,
        paused=False,
    ):
        if paused or not valid_voiced or pitch_hz is None or not np.isfinite(pitch_hz):
            return self.snapshot()

        if not weight_valid or weight_shift_db is None or not np.isfinite(weight_shift_db):
            self.weight_confidence_warning = True
            return self.snapshot()

        self.weight_confidence_warning = False
        w_val = float(weight_shift_db)
        p_val = float(pitch_hz)
        in_band = self.weight_bounds[0] <= w_val <= self.weight_bounds[1]
        self.valid_weight_frames += 1
        if in_band:
            self.in_band_weight_frames += 1

        targets = self.pitch_targets()
        nearest_idx = int(np.argmin([abs(p_val - t) for t in targets]))
        if abs(p_val - targets[nearest_idx]) <= max(12.0, 0.08 * targets[nearest_idx]) and in_band:
            self.steps_visited.add(nearest_idx)

        self.points.append((p_val, w_val, in_band))
        if len(self.points) > 120:
            self.points = self.points[-120:]
        return self.snapshot()

    def snapshot(self):
        pct = (
            100.0 * self.in_band_weight_frames / self.valid_weight_frames
            if self.valid_weight_frames > 0
            else None
        )
        return {
            "steps_visited": sorted(self.steps_visited),
            "weight_in_band_pct": pct,
            "weight_confidence_warning": self.weight_confidence_warning,
            "point_count": len(self.points),
        }


# ================= Guided Drills UI Widgets =================


class ProgressRingWidget(QWidget):
    """Compact circular progress arc for Target Hold drill."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(130, 130)
        self.setMaximumSize(180, 180)
        self.progress = 0.0
        self.held_s = 0.0
        self.goal_s = 5.0
        self.in_grace = False
        self.completed_count = 0
        self.surface_color = QColor("#202833")
        self.text_color = QColor("#ffffff")
        self.text_outline_color = None
        self.accent_color = QColor("#4cc9f0")

    def set_theme(self, surface_color, text_color, accent_color, text_outline_color=None):
        self.surface_color = QColor(surface_color)
        self.text_color = QColor(text_color)
        self.accent_color = QColor(accent_color)
        self.text_outline_color = (
            QColor(text_outline_color) if text_outline_color is not None else None
        )
        self.update()

    def set_state(self, snapshot):
        self.progress = float(snapshot.get("progress", 0.0))
        self.held_s = float(snapshot.get("held_seconds", 0.0))
        self.goal_s = float(snapshot.get("goal_seconds", 5.0))
        self.in_grace = bool(snapshot.get("in_grace", False))
        self.completed_count = int(snapshot.get("completed_count", 0))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        size = min(self.width(), self.height()) - 18
        if size <= 16:
            return
        x = (self.width() - size) / 2.0
        y = (self.height() - size) / 2.0
        rect = QRectF(x, y, size, size)

        track_pen = QPen(self.surface_color.lighter(135), 10, Qt.SolidLine, Qt.RoundCap)
        painter.setPen(track_pen)
        painter.drawArc(rect, 0, 360 * 16)

        if self.progress > 0.0:
            arc_color = QColor("#ff9f1c") if self.in_grace else QColor("#06d6a0")
            arc_pen = QPen(arc_color, 10, Qt.SolidLine, Qt.RoundCap)
            painter.setPen(arc_pen)
            painter.drawArc(rect, 90 * 16, -int(round(self.progress * 360.0 * 16)))

        center_rect = rect.toRect()
        font = QFont(painter.font())
        font.setBold(True)
        painter.setFont(font)
        draw_outlined_text(
            painter,
            center_rect,
            int(Qt.AlignCenter),
            f"{self.held_s:.1f} / {self.goal_s:.0f}s\nDone: {self.completed_count}",
            self.text_color,
            self.text_outline_color,
        )


class DrillGuidePlot(QWidget):
    """Lightweight custom-painted guide for SOVT pitch sirens and Pitch-vs-Weight decoupling."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(220, 140)
        self.mode = "sovt"
        self.surface_color = QColor("#202833")
        self.text_color = QColor("#ffffff")
        self.text_outline_color = None
        self.accent_color = QColor("#4cc9f0")
        self.sovt_state = None
        self.pitch_bounds = (165.0, 255.0)
        self.decoupling_state = None

    def set_theme(self, surface_color, text_color, accent_color, text_outline_color=None):
        self.surface_color = QColor(surface_color)
        self.text_color = QColor(text_color)
        self.accent_color = QColor(accent_color)
        self.text_outline_color = (
            QColor(text_outline_color) if text_outline_color is not None else None
        )
        self.update()

    def set_sovt_data(self, sovt_state, pitch_bounds):
        self.mode = "sovt"
        self.sovt_state = sovt_state
        self.pitch_bounds = pitch_bounds
        self.update()

    def set_decoupling_data(self, decoupling_state):
        self.mode = "decoupling"
        self.decoupling_state = decoupling_state
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = max(1, self.width()), max(1, self.height())
        painter.fillRect(self.rect(), self.surface_color)

        left, top = 46, 16
        right, bottom = w - 16, h - 26
        if right <= left or bottom <= top:
            return
        painter.setPen(QPen(self.surface_color.lighter(145), 1))
        painter.drawRect(left, top, right - left, bottom - top)

        if self.mode == "sovt" and self.sovt_state is not None:
            lo = max(60.0, float(self.pitch_bounds[0]) * 0.85)
            hi = max(lo + 40.0, float(self.pitch_bounds[1]) * 1.1)
            span_s = max(self.sovt_state.cycle_s * 1.5, 9.0)
            t_end = max(span_s, self.sovt_state.active_seconds)
            t_start = max(0.0, t_end - span_s)

            def to_xy(t_val, f_val):
                px = left + ((t_val - t_start) / span_s) * (right - left)
                py = bottom - ((np.clip(f_val, lo, hi) - lo) / (hi - lo)) * (bottom - top)
                return float(px), float(py)

            guide_path = QPainterPath()
            n_pts = 80
            for idx in range(n_pts + 1):
                t_val = t_start + (idx / n_pts) * span_s
                g_hz = self.sovt_state.guide_hz(t_val, self.pitch_bounds[0], self.pitch_bounds[1])
                px, py = to_xy(t_val, g_hz)
                if idx == 0:
                    guide_path.moveTo(px, py)
                else:
                    guide_path.lineTo(px, py)
            painter.setPen(QPen(self.accent_color, 2, Qt.DashLine))
            painter.drawPath(guide_path)

            trail = [pt for pt in self.sovt_state.pitch_trail if pt[0] >= t_start]
            live_path = QPainterPath()
            started = False
            for t_val, p_val in trail:
                if p_val is None:
                    started = False
                    continue
                px, py = to_xy(t_val, p_val)
                if not started:
                    live_path.moveTo(px, py)
                    started = True
                else:
                    live_path.lineTo(px, py)
            painter.setPen(QPen(QColor("#06d6a0"), 2.5))
            painter.drawPath(live_path)

            draw_outlined_text(
                painter,
                self.rect().adjusted(left + 4, 2, -4, 0),
                int(Qt.AlignTop | Qt.AlignLeft),
                "Dashed: Pitch guide  |  Green: Live voice",
                self.text_color,
                self.text_outline_color,
            )
        elif self.mode == "decoupling" and self.decoupling_state is not None:
            p_lo, p_hi = self.decoupling_state.pitch_bounds
            p_min = max(50.0, p_lo * 0.85)
            p_max = max(p_min + 40.0, p_hi * 1.15)
            w_lo, w_hi = self.decoupling_state.weight_bounds
            w_min = min(-12.0, w_lo - 4.0)
            w_max = max(12.0, w_hi + 4.0)

            def map_pt(p_val, w_val):
                px = left + ((np.clip(w_val, w_min, w_max) - w_min) / (w_max - w_min)) * (right - left)
                py = bottom - ((np.clip(p_val, p_min, p_max) - p_min) / (p_max - p_min)) * (bottom - top)
                return float(px), float(py)

            x1, _ = map_pt(p_min, w_lo)
            x2, _ = map_pt(p_min, w_hi)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(6, 214, 160, 45))
            painter.drawRect(QRectF(x1, top, max(2.0, x2 - x1), bottom - top))
            painter.setPen(QPen(QColor("#06d6a0"), 1, Qt.DashLine))
            painter.drawLine(int(x1), top, int(x1), bottom)
            painter.drawLine(int(x2), top, int(x2), bottom)

            for step_idx, target_p in enumerate(self.decoupling_state.pitch_targets()):
                _, sy = map_pt(target_p, w_lo)
                color = QColor("#06d6a0") if step_idx in self.decoupling_state.steps_visited else self.accent_color
                painter.setPen(QPen(color, 1, Qt.DotLine))
                painter.drawLine(left, int(sy), right, int(sy))

            for p_val, w_val, in_band in self.decoupling_state.points[-50:]:
                px, py = map_pt(p_val, w_val)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#06d6a0") if in_band else QColor("#ef476f"))
                painter.drawEllipse(QRectF(px - 3.5, py - 3.5, 7, 7))

            draw_outlined_text(
                painter,
                self.rect().adjusted(left, bottom + 2, -4, 0),
                int(Qt.AlignTop | Qt.AlignCenter),
                "Vocal Weight Shift (dB) — stay in shaded band while moving Pitch",
                self.text_color,
                self.text_outline_color,
            )


class DrillsTabWidget(QWidget):
    """Interactive Guided Drills tab integrating with live DSP frames and active target profile."""

    start_stop_requested = pyqtSignal()
    open_calibration_requested = pyqtSignal()

    def __init__(self, get_settings, get_baselines, get_active_profile, parent=None):
        super().__init__(parent)
        self.get_settings = get_settings
        self.get_baselines = get_baselines
        self.get_active_profile = get_active_profile

        settings = self.get_settings() or {}
        self.session_timer = VoicedSessionTimer(
            rest_cue_enabled=settings.get("rest_cue_enabled", True),
            rest_cue_interval_min=settings.get("rest_cue_interval_min", 15),
        )
        self.target_hold_state = TargetHoldDrillState()
        self.sovt_state = SOVTDrillState()
        self.vowel_sweep_state = VowelSweepDrillState()
        self.decoupling_state = DecouplingDrillState()

        self._build_ui()
        self.sync_settings(settings)
        self.sync_baselines(self.get_baselines() or {})

    def _build_ui(self):
        root = QVBoxLayout(self)

        # Session timer & practice control bar
        top_row = QHBoxLayout()
        self.toggle_practice_btn = QPushButton("Start Practice")
        self.toggle_practice_btn.setToolTip("Start or stop live practice microphone capture (Space)")
        self.toggle_practice_btn.clicked.connect(self.start_stop_requested.emit)
        self.voiced_timer_label = QLabel("Voiced: 00:00  |  Session: 00:00")
        self.reset_timer_btn = QPushButton("Reset Timer")
        self.reset_timer_btn.clicked.connect(self._reset_session_timer)
        top_row.addWidget(self.toggle_practice_btn)
        top_row.addWidget(self.voiced_timer_label, stretch=1)
        top_row.addWidget(self.reset_timer_btn)
        root.addLayout(top_row)

        # Non-blocking educational vocal rest cue banner
        self.rest_banner = QFrame()
        self.rest_banner.setFrameShape(QFrame.StyledPanel)
        banner_row = QHBoxLayout(self.rest_banner)
        banner_row.setContentsMargins(8, 6, 8, 6)
        self.rest_banner_label = QLabel(
            "Practice break reminder: consider taking a short pause and drinking some water."
        )
        self.rest_banner_label.setWordWrap(True)
        self.snooze_rest_btn = QPushButton("Snooze (5 min)")
        self.reset_rest_btn = QPushButton("Reset")
        self.snooze_rest_btn.clicked.connect(self._snooze_rest_cue)
        self.reset_rest_btn.clicked.connect(self._reset_rest_cue)
        banner_row.addWidget(self.rest_banner_label, stretch=1)
        banner_row.addWidget(self.snooze_rest_btn)
        banner_row.addWidget(self.reset_rest_btn)
        self.rest_banner.setVisible(False)
        root.addWidget(self.rest_banner)

        # Drill selector
        selector_row = QHBoxLayout()
        selector_row.addWidget(QLabel("Guided Drill:"))
        self.drill_combo = QComboBox()
        self.drill_combo.addItem("1. Target Hold Drill", 0)
        self.drill_combo.addItem("2. SOVT / Warm-up & Pitch Sirens", 1)
        self.drill_combo.addItem("3. Vowel Resonance Sweep (/u/ → /a/ → /i/)", 2)
        self.drill_combo.addItem("4. Decoupling Drill (Pitch vs. Weight)", 3)
        self.drill_combo.currentIndexChanged.connect(self._on_drill_changed)
        selector_row.addWidget(self.drill_combo, stretch=1)
        root.addLayout(selector_row)

        self.stack = QStackedWidget()
        root.addWidget(self.stack, stretch=1)

        # Page 0: Target Hold
        hold_page = QGroupBox("Target Hold Drill (Educational Self-Monitoring)")
        hold_layout = QVBoxLayout(hold_page)
        hold_ctrl = QHBoxLayout()
        self.hold_pair_combo = QComboBox()
        self.hold_pair_combo.addItem("Pitch + Brightness", "pitch_brightness")
        self.hold_pair_combo.addItem("Pitch + Vocal Weight", "pitch_weight")
        self.hold_pair_combo.currentIndexChanged.connect(
            lambda _: self.target_hold_state.set_metric_pair(self.hold_pair_combo.currentData())
        )
        self.hold_goal_spin = QDoubleSpinBox()
        self.hold_goal_spin.setRange(3.0, 10.0)
        self.hold_goal_spin.setDecimals(1)
        self.hold_goal_spin.setSingleStep(1.0)
        self.hold_goal_spin.setSuffix(" s")
        self.hold_goal_spin.setValue(5.0)
        self.hold_goal_spin.valueChanged.connect(self.target_hold_state.set_goal_seconds)
        hold_reset_btn = QPushButton("Reset Hold")
        hold_reset_btn.clicked.connect(self._reset_target_hold)
        hold_ctrl.addWidget(QLabel("Metrics:"))
        hold_ctrl.addWidget(self.hold_pair_combo, stretch=1)
        hold_ctrl.addWidget(QLabel("Hold Goal:"))
        hold_ctrl.addWidget(self.hold_goal_spin)
        hold_ctrl.addWidget(hold_reset_btn)
        hold_layout.addLayout(hold_ctrl)

        self.progress_ring = ProgressRingWidget()
        self.hold_status_label = QLabel("Start practice and speak steadily in your target zone.")
        self.hold_status_label.setWordWrap(True)
        self.hold_status_label.setAlignment(Qt.AlignCenter)
        hold_layout.addWidget(self.progress_ring, alignment=Qt.AlignCenter)
        hold_layout.addWidget(self.hold_status_label)
        hold_layout.addStretch(1)
        self.stack.addWidget(hold_page)

        # Page 1: SOVT / Pitch Sirens
        sovt_page = QGroupBox("SOVT / Warm-up & Pitch Sirens")
        sovt_layout = QVBoxLayout(sovt_page)
        sovt_ctrl = QHBoxLayout()
        self.sovt_preset_combo = QComboBox()
        for key, spec in SOVT_PRESETS.items():
            self.sovt_preset_combo.addItem(spec["label"], key)
        self.sovt_preset_combo.currentIndexChanged.connect(self._on_sovt_preset_changed)
        self.sovt_duration_spin = QDoubleSpinBox()
        self.sovt_duration_spin.setRange(10.0, 120.0)
        self.sovt_duration_spin.setDecimals(0)
        self.sovt_duration_spin.setSingleStep(5.0)
        self.sovt_duration_spin.setSuffix(" s")
        self.sovt_duration_spin.setValue(30.0)
        self.sovt_duration_spin.valueChanged.connect(self._on_sovt_duration_changed)
        sovt_reset_btn = QPushButton("Reset Drill")
        sovt_reset_btn.clicked.connect(self._reset_sovt)
        sovt_ctrl.addWidget(self.sovt_preset_combo, stretch=1)
        sovt_ctrl.addWidget(QLabel("Duration:"))
        sovt_ctrl.addWidget(self.sovt_duration_spin)
        sovt_ctrl.addWidget(sovt_reset_btn)
        sovt_layout.addLayout(sovt_ctrl)

        self.sovt_cue_label = QLabel(SOVT_PRESETS["lip_trill"]["cue"])
        self.sovt_cue_label.setWordWrap(True)
        self.sovt_guardrail_label = QLabel(
            "SOVT guardrail: tracks voicing continuity and pitch smoothness only (resonance and weight targets are not scored)."
        )
        self.sovt_guardrail_label.setWordWrap(True)
        self.sovt_guide_plot = DrillGuidePlot()
        self.sovt_status_label = QLabel("Voiced continuity: --%  |  Pitch smoothness: --")
        self.sovt_status_label.setWordWrap(True)
        sovt_layout.addWidget(self.sovt_cue_label)
        sovt_layout.addWidget(self.sovt_guardrail_label)
        sovt_layout.addWidget(self.sovt_guide_plot, stretch=1)
        sovt_layout.addWidget(self.sovt_status_label)
        self.stack.addWidget(sovt_page)

        # Page 2: Vowel Resonance Sweep
        vowel_page = QGroupBox("Vowel Resonance Sweep (/u/ → /a/ → /i/)")
        vowel_layout = QVBoxLayout(vowel_page)
        vowel_top = QHBoxLayout()
        self.vowel_prompt_label = QLabel("Target Vowel: /u/ (\"oo\")")
        self.vowel_prompt_label.setStyleSheet("font-weight: bold;")
        self.vowel_calibrate_btn = QPushButton("Open Calibration Wizard…")
        self.vowel_calibrate_btn.clicked.connect(self.open_calibration_requested.emit)
        vowel_reset_btn = QPushButton("Reset Sweep")
        vowel_reset_btn.clicked.connect(self._reset_vowel_sweep)
        vowel_top.addWidget(self.vowel_prompt_label, stretch=1)
        vowel_top.addWidget(self.vowel_calibrate_btn)
        vowel_top.addWidget(vowel_reset_btn)
        vowel_layout.addLayout(vowel_top)

        self.vowel_readiness_label = QLabel()
        self.vowel_readiness_label.setWordWrap(True)
        self.drill_vowel_plot = VowelSpacePlot()
        self.vowel_status_label = QLabel("Glide smoothly from /u/ to /a/ to /i/.")
        self.vowel_status_label.setWordWrap(True)
        vowel_layout.addWidget(self.vowel_readiness_label)
        vowel_layout.addWidget(self.drill_vowel_plot, stretch=1)
        vowel_layout.addWidget(self.vowel_status_label)
        self.stack.addWidget(vowel_page)

        # Page 3: Decoupling Drill
        decouple_page = QGroupBox("Decoupling Drill (Move Pitch, Keep Weight Steady)")
        decouple_layout = QVBoxLayout(decouple_page)
        decouple_top = QHBoxLayout()
        self.decouple_cue_label = QLabel(
            "Step pitch across low / mid / high targets while keeping H1*-H2* vocal weight inside your target band."
        )
        self.decouple_cue_label.setWordWrap(True)
        decouple_reset_btn = QPushButton("Reset Drill")
        decouple_reset_btn.clicked.connect(self._reset_decoupling)
        decouple_top.addWidget(self.decouple_cue_label, stretch=1)
        decouple_top.addWidget(decouple_reset_btn)
        decouple_layout.addLayout(decouple_top)

        self.decouple_warning_label = QLabel()
        self.decouple_warning_label.setWordWrap(True)
        self.decouple_warning_label.setVisible(False)
        self.decouple_plot = DrillGuidePlot()
        self.decouple_status_label = QLabel("Pitch steps visited: 0/3  |  Weight in band: --%")
        self.decouple_status_label.setWordWrap(True)
        decouple_layout.addWidget(self.decouple_warning_label)
        decouple_layout.addWidget(self.decouple_plot, stretch=1)
        decouple_layout.addWidget(self.decouple_status_label)
        self.stack.addWidget(decouple_page)

    def set_recording_active(self, recording):
        self.toggle_practice_btn.setText("Stop Practice" if recording else "Start Practice")

    def set_theme(self, surface_color, text_color, accent_color, opacity=1.0, text_outline_color=None):
        self.progress_ring.set_theme(
            surface_color, text_color, accent_color, text_outline_color=text_outline_color
        )
        self.sovt_guide_plot.set_theme(
            surface_color, text_color, accent_color, text_outline_color=text_outline_color
        )
        self.decouple_plot.set_theme(
            surface_color, text_color, accent_color, text_outline_color=text_outline_color
        )
        self.drill_vowel_plot.set_theme(
            surface_color,
            text_color,
            accent_color,
            opacity=opacity,
            text_outline_color=text_outline_color,
        )

    def sync_settings(self, settings):
        cfg = settings or {}
        self.session_timer.configure(
            rest_cue_enabled=cfg.get("rest_cue_enabled", True),
            rest_cue_interval_min=cfg.get("rest_cue_interval_min", 15),
        )
        self.rest_banner.setVisible(self.session_timer.rest_cue_active)
        p_bounds, _, w_bounds = self._active_bounds()
        self.decoupling_state.set_bounds(p_bounds, w_bounds)
        self.sovt_guide_plot.set_sovt_data(self.sovt_state, p_bounds)
        self.decouple_plot.set_decoupling_data(self.decoupling_state)

    def sync_baselines(self, baselines):
        bases = baselines if isinstance(baselines, dict) else {}
        self.drill_vowel_plot.set_formants_available(HAS_PARSELMOUTH)
        self.drill_vowel_plot.set_baselines(bases)
        readiness = VowelSweepDrillState.check_readiness(bases, HAS_PARSELMOUTH)
        self.vowel_readiness_label.setText(readiness["reason"])
        self.vowel_readiness_label.setVisible(not readiness["ready"])
        self.vowel_calibrate_btn.setVisible(not readiness["ready"])

    def _active_bounds(self):
        settings = self.get_settings() or {}
        profile = self.get_active_profile() or {}
        p_bounds = profile.get("pitch") or [
            settings.get("target_pitch_min", 165.0),
            settings.get("target_pitch_max", 255.0),
        ]
        b_bounds = profile.get("resonance") or [
            settings.get("target_res_min", 5.0),
            settings.get("target_res_max", 20.0),
        ]
        w_bounds = profile.get("weight") or [
            settings.get("target_weight_min", -8.0),
            settings.get("target_weight_max", -1.0),
        ]
        return p_bounds, b_bounds, w_bounds

    @staticmethod
    def _fmt_mmss(seconds):
        total = max(0, int(round(float(seconds))))
        return f"{total // 60:02d}:{total % 60:02d}"

    def _on_drill_changed(self, index):
        self.stack.setCurrentIndex(max(0, min(index, self.stack.count() - 1)))

    def _reset_session_timer(self):
        self.session_timer.reset_session()
        self.rest_banner.setVisible(False)
        self.voiced_timer_label.setText("Voiced: 00:00  |  Session: 00:00")

    def _snooze_rest_cue(self):
        self.session_timer.snooze(5.0)
        self.rest_banner.setVisible(False)

    def _reset_rest_cue(self):
        self.session_timer.reset_cue()
        self.rest_banner.setVisible(False)

    def _reset_target_hold(self):
        self.target_hold_state.reset()
        self.progress_ring.set_state(self.target_hold_state.snapshot())
        self.hold_status_label.setText("Ready — speak steadily inside the target zone.")

    def _on_sovt_preset_changed(self):
        key = self.sovt_preset_combo.currentData()
        if key in SOVT_PRESETS:
            self.sovt_state.preset = key
            self.sovt_cue_label.setText(SOVT_PRESETS[key]["cue"])
            self._reset_sovt()

    def _on_sovt_duration_changed(self, value):
        self.sovt_state.duration_s = float(value)
        self._reset_sovt()

    def _reset_sovt(self):
        self.sovt_state.reset()
        p_bounds, _, _ = self._active_bounds()
        self.sovt_guide_plot.set_sovt_data(self.sovt_state, p_bounds)
        self.sovt_status_label.setText("Voiced continuity: --%  |  Pitch smoothness: --")

    def _reset_vowel_sweep(self):
        self.vowel_sweep_state.reset()
        self.vowel_prompt_label.setText(f"Target Vowel: {self.vowel_sweep_state.target_vowel}")
        self.vowel_status_label.setText("Glide smoothly from /u/ to /a/ to /i/.")

    def _reset_decoupling(self):
        self.decoupling_state.reset()
        self.decouple_warning_label.setVisible(False)
        self.decouple_plot.set_decoupling_data(self.decoupling_state)
        self.decouple_status_label.setText("Pitch steps visited: 0/3  |  Weight in band: --%")

    def on_live_frame(self, frame):
        """Consume a live analysis frame snapshot from the main Practice loop."""
        dt_s = float(frame.get("dt_s", 0.1))
        paused = bool(frame.get("paused", False))
        valid_voiced = bool(frame.get("valid_voiced", False))
        cue_active = self.session_timer.tick(dt_s, is_voiced=valid_voiced, paused=paused)
        self.voiced_timer_label.setText(
            f"Voiced: {self._fmt_mmss(self.session_timer.voiced_seconds)}  |  "
            f"Session: {self._fmt_mmss(self.session_timer.total_session_seconds)}"
        )
        if cue_active != self.rest_banner.isVisible():
            self.rest_banner.setVisible(cue_active)

        p_bounds, b_bounds, w_bounds = self._active_bounds()
        pitch_hz = frame.get("pitch_hz")
        brightness_pct = frame.get("brightness_pct")
        brightness_valid = bool(frame.get("brightness_valid", False))
        weight_shift_db = frame.get("weight_shift_db")
        weight_valid = bool(frame.get("weight_valid", False))
        f1_hz = frame.get("f1_hz")
        f2_hz = frame.get("f2_hz")
        formant_valid = bool(frame.get("formant_valid", False))

        active_idx = self.stack.currentIndex()
        if active_idx == 0:
            snap = self.target_hold_state.update(
                dt_s,
                valid_voiced=valid_voiced,
                pitch_hz=pitch_hz,
                brightness_pct=brightness_pct,
                brightness_valid=brightness_valid,
                weight_shift_db=weight_shift_db,
                weight_valid=weight_valid,
                pitch_bounds=p_bounds,
                brightness_bounds=b_bounds,
                weight_bounds=w_bounds,
                paused=paused,
            )
            self.progress_ring.set_state(snap)
            self.hold_status_label.setText(snap["status_reason"])
        elif active_idx == 1:
            snap = self.sovt_state.update(
                dt_s, valid_voiced=valid_voiced, pitch_hz=pitch_hz, paused=paused
            )
            self.sovt_guide_plot.set_sovt_data(self.sovt_state, p_bounds)
            step_txt = (
                f"{snap['median_step_st']:.2f} st/frame"
                if snap["median_step_st"] is not None
                else "--"
            )
            done_txt = "  |  Drill timer reached!" if snap["complete"] else ""
            self.sovt_status_label.setText(
                f"Elapsed: {snap['active_seconds']:.0f}/{snap['duration_s']:.0f}s  |  "
                f"Voiced continuity: {snap['continuity_pct']:.0f}%  |  Pitch step: {step_txt}{done_txt}"
            )
        elif active_idx == 2:
            bases = self.get_baselines() or {}
            readiness = VowelSweepDrillState.check_readiness(bases, HAS_PARSELMOUTH)
            self.drill_vowel_plot.set_live_formants(
                f1_hz if formant_valid else None, f2_hz if formant_valid else None
            )
            if not readiness["ready"]:
                self.vowel_readiness_label.setText(readiness["reason"])
                self.vowel_readiness_label.setVisible(True)
                self.vowel_calibrate_btn.setVisible(True)
                return
            self.vowel_readiness_label.setVisible(False)
            self.vowel_calibrate_btn.setVisible(False)
            snap = self.vowel_sweep_state.update(
                dt_s,
                valid_voiced=valid_voiced,
                f1_hz=f1_hz,
                f2_hz=f2_hz,
                formant_valid=formant_valid,
                brightness_pct=brightness_pct,
                brightness_valid=brightness_valid,
                baselines=bases,
                paused=paused,
            )
            self.vowel_prompt_label.setText(
                f"Target Vowel: {snap['target_vowel']} ({snap['step_hold_s']:.1f}/{snap['hold_goal_s']:.1f}s)"
            )
            med_b = snap["median_brightness"]
            b_summary = "  |  ".join(
                f"{v}: {med_b[v]:+.1f}%" if med_b[v] is not None else f"{v}: --%"
                for v in VowelSweepDrillState.SEQUENCE
            )
            self.vowel_status_label.setText(
                f"Detected: {snap['last_detected_vowel'] or '--'}  |  "
                f"Sweeps completed: {snap['completed_sweeps']}  |  {b_summary}"
            )
        elif active_idx == 3:
            self.decoupling_state.set_bounds(p_bounds, w_bounds)
            snap = self.decoupling_state.update(
                valid_voiced=valid_voiced,
                pitch_hz=pitch_hz,
                weight_shift_db=weight_shift_db,
                weight_valid=weight_valid,
                paused=paused,
            )
            self.decouple_plot.set_decoupling_data(self.decoupling_state)
            if snap["weight_confidence_warning"]:
                self.decouple_warning_label.setText(
                    "Low-confidence or missing H1*-H2* frames (ensure Praat formants and baseline calibration are available)."
                )
                self.decouple_warning_label.setVisible(True)
            else:
                self.decouple_warning_label.setVisible(False)
            pct_txt = (
                f"{snap['weight_in_band_pct']:.0f}%"
                if snap["weight_in_band_pct"] is not None
                else "--%"
            )
            self.decouple_status_label.setText(
                f"Pitch steps visited: {len(snap['steps_visited'])}/3  |  "
                f"Weight in target band: {pct_txt}"
            )
