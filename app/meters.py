from collections import deque
import time

import numpy as np
from PyQt5.QtCore import QEvent, QObject, QPointF, QRect, QSize, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QProxyStyle,
    QSizePolicy,
    QStyle,
    QStyleOptionFrame,
    QStyleOptionMenuItem,
    QStyleOptionViewItem,
    QWidget,
)


# ================= Outlined Glyph Rendering Helpers =================

# Circular 2px bold outline kernel drawn behind each glyph without any box.
TEXT_OUTLINE_OFFSETS = (
    (-2, 0), (2, 0), (0, -2), (0, 2),
    (-1, -2), (1, -2), (-1, 2), (1, 2),
    (-2, -1), (2, -1), (-2, 1), (2, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
    (-1, 0), (1, 0), (0, -1), (0, 1),
)
CRISP_OUTLINE_OFFSETS = (
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),           (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
)
DEFAULT_DARK_OUTLINE = "#0b0d14"


def draw_outlined_text(painter, rect, flags, text, fill_color, outline_color=None, offsets=None):
    """Draw text inside a QRect with an optional glyph outline (no background box)."""
    if not text:
        return
    fill = QColor(fill_color)
    if outline_color is None:
        painter.setPen(fill)
        painter.drawText(rect, flags, text)
        return
    outline = QColor(outline_color)
    kernel = TEXT_OUTLINE_OFFSETS if offsets is None else offsets
    painter.save()
    painter.setRenderHint(QPainter.TextAntialiasing, True)
    painter.setPen(outline)
    for dx, dy in kernel:
        painter.drawText(rect.translated(dx, dy), flags, text)
    painter.setPen(fill)
    painter.drawText(rect, flags, text)
    painter.restore()


def draw_outlined_text_at(painter, x, y, text, fill_color, outline_color=None, offsets=None):
    """Draw text at baseline coordinates (x, y) with an optional glyph outline."""
    if not text:
        return
    fill = QColor(fill_color)
    if outline_color is None:
        painter.setPen(fill)
        painter.drawText(int(x), int(y), text)
        return
    outline = QColor(outline_color)
    kernel = TEXT_OUTLINE_OFFSETS if offsets is None else offsets
    painter.save()
    painter.setRenderHint(QPainter.TextAntialiasing, True)
    painter.setPen(outline)
    ix, iy = int(x), int(y)
    for dx, dy in kernel:
        painter.drawText(ix + dx, iy + dy, text)
    painter.setPen(fill)
    painter.drawText(ix, iy, text)
    painter.restore()


class OutlinedTextStyle(QProxyStyle):
    """Application proxy style that renders a bold outline around every letter."""

    def __init__(self, base_style=None):
        super().__init__(base_style) if base_style is not None else super().__init__()
        self.outline_enabled = False
        self.fill_color = QColor("#ffffff")
        self.outline_color = QColor("#000000")

    def configure(self, enabled, fill_color=None, outline_color=None):
        self.outline_enabled = bool(enabled)
        if fill_color is not None:
            self.fill_color = QColor(fill_color)
        if outline_color is not None:
            self.outline_color = QColor(outline_color)

    def _effective_colors(self, enabled=True):
        fill = QColor(self.fill_color)
        outline = QColor(self.outline_color)
        if not enabled:
            fill.setAlpha(155)
            outline.setAlpha(155)
        return fill, outline

    def drawItemText(self, painter, rect, flags, pal, enabled, text, textRole=None):
        if not self.outline_enabled or not text:
            if textRole is None:
                return super().drawItemText(painter, rect, flags, pal, enabled, text)
            return super().drawItemText(painter, rect, flags, pal, enabled, text, textRole)
        fill, outline = self._effective_colors(enabled)
        draw_outlined_text(painter, rect, flags, text, fill, outline)

    def drawControl(self, element, option, painter, widget=None):
        if self.outline_enabled and element == QStyle.CE_ItemViewItem:
            opt = QStyleOptionViewItem(option)
            text = opt.text
            opt.text = ""
            super().drawControl(element, opt, painter, widget)
            if text:
                text_rect = self.subElementRect(
                    QStyle.SE_ItemViewItemText, option, widget
                )
                draw_rect = text_rect.adjusted(2, 0, -2, 0)
                if draw_rect.width() > 4:
                    elide_mode = getattr(opt, "textElideMode", Qt.ElideRight)
                    text = option.fontMetrics.elidedText(
                        text, elide_mode, draw_rect.width()
                    )
                align = (
                    int(opt.displayAlignment)
                    if opt.displayAlignment
                    else int(Qt.AlignLeft | Qt.AlignVCenter)
                )
                enabled = bool(option.state & QStyle.State_Enabled)
                fill, outline = self._effective_colors(enabled)
                draw_outlined_text(painter, draw_rect, align, text, fill, outline)
            return
        if self.outline_enabled and element == QStyle.CE_ProgressBarLabel:
            text = getattr(option, "text", "")
            if text:
                enabled = bool(option.state & QStyle.State_Enabled)
                fill, outline = self._effective_colors(enabled)
                draw_outlined_text(
                    painter, option.rect, int(Qt.AlignCenter), text, fill, outline
                )
            return
        if self.outline_enabled and element == QStyle.CE_MenuBarItem:
            opt = QStyleOptionMenuItem(option)
            text = opt.text
            opt.text = ""
            super().drawControl(element, opt, painter, widget)
            if text:
                enabled = bool(option.state & QStyle.State_Enabled)
                fill, outline = self._effective_colors(enabled)
                draw_outlined_text(
                    painter,
                    option.rect,
                    int(Qt.AlignCenter | Qt.TextShowMnemonic),
                    text,
                    fill,
                    outline,
                )
            return
        return super().drawControl(element, option, painter, widget)


class OutlinedInputEventFilter(QObject):
    """Event filter that renders outlined text inside QLineEdit, SpinBox, and QPlainTextEdit."""

    def __init__(self, style, parent=None):
        super().__init__(parent)
        self.style = style

    def eventFilter(self, obj, event):
        if not self.style.outline_enabled or event.type() != QEvent.Paint:
            return False
        if isinstance(obj, QLineEdit):
            self._paint_line_edit(obj)
            return True
        parent = obj.parent() if hasattr(obj, "parent") else None
        if isinstance(parent, QPlainTextEdit) and obj is parent.viewport():
            self._paint_plain_text_viewport(parent, obj)
            return True
        return False

    def _paint_line_edit(self, line_edit):
        painter = QPainter(line_edit)
        opt = QStyleOptionFrame()
        line_edit.initStyleOption(opt)
        if not isinstance(line_edit.parentWidget(), QAbstractSpinBox):
            line_edit.style().drawPrimitive(
                QStyle.PE_PanelLineEdit, opt, painter, line_edit
            )
        rect = line_edit.style().subElementRect(
            QStyle.SE_LineEditContents, opt, line_edit
        )
        margins = line_edit.textMargins()
        rect = rect.adjusted(
            margins.left() + 2, margins.top(), -margins.right() - 2, -margins.bottom()
        )
        text = line_edit.displayText()
        is_placeholder = False
        if not text and line_edit.placeholderText():
            text = line_edit.placeholderText()
            is_placeholder = True

        painter.setFont(line_edit.font())
        painter.setClipRect(rect.adjusted(-2, -2, 2, 2))
        fm = line_edit.fontMetrics()
        cursor_pos = max(0, min(len(text), line_edit.cursorPosition()))
        cursor_x_rel = fm.horizontalAdvance(text[:cursor_pos]) if not is_placeholder else 0
        scroll_x = max(0, cursor_x_rel - max(10, rect.width() - 6))
        draw_rect = rect.translated(-scroll_x, 0)
        if scroll_x > 0:
            draw_rect.setWidth(max(rect.width() + scroll_x, fm.horizontalAdvance(text) + 8))

        if not is_placeholder and line_edit.hasSelectedText():
            sel_start = max(0, line_edit.selectionStart())
            sel_text = line_edit.selectedText()
            x0 = draw_rect.left() + fm.horizontalAdvance(text[:sel_start])
            w_sel = fm.horizontalAdvance(sel_text)
            painter.fillRect(
                QRect(x0, rect.top() + 1, w_sel, max(1, rect.height() - 2)),
                line_edit.palette().highlight(),
            )

        fill, outline = self.style._effective_colors(line_edit.isEnabled())
        if is_placeholder:
            fill.setAlpha(min(fill.alpha(), 170))
            outline.setAlpha(min(outline.alpha(), 170))

        align = int(line_edit.alignment()) | int(Qt.AlignVCenter) | int(Qt.TextSingleLine)
        draw_outlined_text(painter, draw_rect, align, text, fill, outline)

        if line_edit.hasFocus() and not line_edit.isReadOnly() and line_edit.isEnabled():
            cx = draw_rect.left() + cursor_x_rel
            painter.setPen(self.style.outline_color)
            painter.drawLine(cx - 1, rect.top() + 2, cx - 1, rect.bottom() - 2)
            painter.drawLine(cx + 1, rect.top() + 2, cx + 1, rect.bottom() - 2)
            painter.setPen(self.style.fill_color)
            painter.drawLine(cx, rect.top() + 2, cx, rect.bottom() - 2)
        painter.end()

    def _paint_plain_text_viewport(self, edit, viewport):
        painter = QPainter(viewport)
        painter.fillRect(viewport.rect(), edit.palette().base())
        painter.setFont(edit.font())
        painter.setRenderHint(QPainter.TextAntialiasing, True)
        fill, outline = self.style._effective_colors(edit.isEnabled())

        doc = edit.document()
        if doc is None or (doc.isEmpty() and edit.placeholderText()):
            placeholder = edit.placeholderText()
            if placeholder:
                p_fill = QColor(fill)
                p_outline = QColor(outline)
                p_fill.setAlpha(min(p_fill.alpha(), 170))
                p_outline.setAlpha(min(p_outline.alpha(), 170))
                draw_outlined_text(
                    painter,
                    viewport.rect().adjusted(4, 4, -4, -4),
                    int(Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap),
                    placeholder,
                    p_fill,
                    p_outline,
                )
            painter.end()
            return

        offset = edit.contentOffset()
        block = edit.firstVisibleBlock()
        vp_rect = viewport.rect()
        cursor = edit.textCursor()
        has_selection = cursor.hasSelection()
        sel_start = cursor.selectionStart() if has_selection else -1
        sel_end = cursor.selectionEnd() if has_selection else -1
        highlight_brush = edit.palette().highlight()

        top = edit.blockBoundingGeometry(block).translated(offset).top()
        while block.isValid() and top <= vp_rect.bottom():
            if block.isVisible():
                rect = edit.blockBoundingGeometry(block).translated(offset)
                layout = block.layout()
                if layout is not None:
                    pos = QPointF(rect.left() + 2.0, rect.top())
                    if has_selection:
                        b_start = block.position()
                        b_end = b_start + max(0, block.length() - 1)
                        ov_start = max(sel_start, b_start)
                        ov_end = min(sel_end, b_end)
                        if ov_end > ov_start:
                            rel_s = ov_start - b_start
                            rel_e = ov_end - b_start
                            for line_idx in range(layout.lineCount()):
                                line = layout.lineAt(line_idx)
                                l_start = line.textStart()
                                l_end = l_start + line.textLength()
                                seg_s = max(rel_s, l_start)
                                seg_e = min(rel_e, l_end)
                                if seg_e > seg_s:
                                    x1 = pos.x() + line.cursorToX(seg_s)[0]
                                    x2 = pos.x() + line.cursorToX(seg_e)[0]
                                    ly = pos.y() + line.y()
                                    painter.fillRect(
                                        QRect(
                                            int(x1),
                                            int(ly),
                                            max(1, int(x2 - x1)),
                                            max(1, int(line.height())),
                                        ),
                                        highlight_brush,
                                    )
                    painter.setPen(outline)
                    for dx, dy in TEXT_OUTLINE_OFFSETS:
                        layout.draw(painter, pos + QPointF(dx, dy))
                    painter.setPen(fill)
                    layout.draw(painter, pos)
                    if (
                        edit.hasFocus()
                        and not edit.isReadOnly()
                        and edit.isEnabled()
                        and cursor.block() == block
                    ):
                        painter.setPen(outline)
                        layout.drawCursor(painter, pos + QPointF(-1, 0), cursor.positionInBlock(), 1)
                        layout.drawCursor(painter, pos + QPointF(1, 0), cursor.positionInBlock(), 1)
                        painter.setPen(fill)
                        layout.drawCursor(painter, pos, cursor.positionInBlock(), 1)
            block = block.next()
            if block.isValid():
                top = edit.blockBoundingGeometry(block).translated(offset).top()
        painter.end()


def install_outlined_text_support(application):
    """Install the shared OutlinedTextStyle and input filter once per QApplication."""
    if application is None:
        return None, None
    style = getattr(application, "_voicetrain_outlined_style", None)
    event_filter = getattr(application, "_voicetrain_input_filter", None)
    if style is None:
        style = OutlinedTextStyle()
        application.setStyle(style)
        application._voicetrain_outlined_style = style
    if event_filter is None:
        event_filter = OutlinedInputEventFilter(style, application)
        application.installEventFilter(event_filter)
        application._voicetrain_input_filter = event_filter
    return style, event_filter


class ElidingLabel(QLabel):
    """Fixed-height label that elides overflow without changing size hints or wrapping."""

    def __init__(self, text="", max_lines=1, elide_mode=Qt.ElideRight, parent=None):
        super().__init__(text, parent)
        self._max_lines = max(1, int(max_lines))
        self._elide_mode = elide_mode
        self.text_outline_color = None
        self._outline_offsets = CRISP_OUTLINE_OFFSETS
        super().setWordWrap(False)

    def set_text_outline(self, outline_color, bold=False):
        new_color = QColor(outline_color) if outline_color is not None else None
        if new_color is not None and not new_color.isValid():
            new_color = None
        new_offsets = TEXT_OUTLINE_OFFSETS if bold else CRISP_OUTLINE_OFFSETS
        if new_color == self.text_outline_color and new_offsets == self._outline_offsets:
            return
        self.text_outline_color = new_color
        self._outline_offsets = new_offsets
        self.update()

    def setWordWrap(self, on):
        super().setWordWrap(False)

    def sizeHint(self):
        w = self.minimumWidth() if self.minimumWidth() > 0 else 0
        h = (
            self.minimumHeight()
            if self.minimumHeight() > 0
            else (self._max_lines * max(14, self.fontMetrics().lineSpacing()) + 4)
        )
        return QSize(w, h)

    def minimumSizeHint(self):
        return self.sizeHint()

    def paintEvent(self, event):
        QFrame.paintEvent(self, event)
        text = self.text()
        cr = self.contentsRect()
        if not text or cr.width() <= 0 or cr.height() <= 0:
            return

        if self._max_lines > 1:
            raw_lines = text.splitlines() or [""]
            if len(raw_lines) > self._max_lines:
                lines = raw_lines[: self._max_lines - 1] + [
                    " ".join(raw_lines[self._max_lines - 1 :]).strip()
                ]
            else:
                lines = raw_lines
        else:
            lines = [text.replace("\n", " ")]

        align = int(self.alignment())
        h_align = align & int(Qt.AlignHorizontal_Mask)
        if not h_align:
            h_align = int(Qt.AlignLeft)
        v_align = align & int(Qt.AlignVertical_Mask)

        painter = QPainter(self)
        painter.setFont(self.font())
        fm = painter.fontMetrics()
        line_h = max(1, fm.lineSpacing())
        total_h = line_h * len(lines)
        if v_align & int(Qt.AlignTop):
            start_y = cr.top()
        elif v_align & int(Qt.AlignBottom):
            start_y = cr.bottom() - total_h + 1
        else:
            start_y = cr.top() + (cr.height() - total_h) // 2

        app = QApplication.instance()
        app_style = getattr(app, "_voicetrain_outlined_style", None) if app is not None else None
        use_crisp_local = (
            self.text_outline_color is not None
            and not (app_style is not None and app_style.outline_enabled)
        )

        avail_w = max(1, cr.width())
        for idx, line in enumerate(lines):
            elided = fm.elidedText(line, self._elide_mode, avail_w)
            line_rect = QRect(cr.left(), start_y + idx * line_h, cr.width(), line_h)
            if use_crisp_local:
                fill = self.palette().color(self.foregroundRole())
                outline = QColor(self.text_outline_color)
                if not self.isEnabled():
                    fill.setAlpha(155)
                    outline.setAlpha(155)
                draw_outlined_text(
                    painter,
                    line_rect,
                    h_align | int(Qt.AlignVCenter) | int(Qt.TextSingleLine),
                    elided,
                    fill,
                    outline,
                    offsets=self._outline_offsets,
                )
            else:
                self.style().drawItemText(
                    painter,
                    line_rect,
                    h_align | int(Qt.AlignVCenter) | int(Qt.TextSingleLine),
                    self.palette(),
                    self.isEnabled(),
                    elided,
                    self.foregroundRole(),
                )
        painter.end()


class OutlinedLabel(QLabel):
    """QLabel that draws a crisp glyph outline when no global contrast outline is active."""

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.text_outline_color = None
        self._outline_offsets = CRISP_OUTLINE_OFFSETS

    def set_text_outline(self, outline_color, bold=False):
        new_color = QColor(outline_color) if outline_color is not None else None
        if new_color is not None and not new_color.isValid():
            new_color = None
        new_offsets = TEXT_OUTLINE_OFFSETS if bold else CRISP_OUTLINE_OFFSETS
        if new_color == self.text_outline_color and new_offsets == self._outline_offsets:
            return
        self.text_outline_color = new_color
        self._outline_offsets = new_offsets
        self.update()

    def paintEvent(self, event):
        app = QApplication.instance()
        app_style = getattr(app, "_voicetrain_outlined_style", None) if app is not None else None
        if self.text_outline_color is None or (app_style is not None and app_style.outline_enabled):
            super().paintEvent(event)
            return
        QFrame.paintEvent(self, event)
        text = self.text()
        cr = self.contentsRect()
        if not text or cr.width() <= 0 or cr.height() <= 0:
            return
        painter = QPainter(self)
        painter.setFont(self.font())
        fill = self.palette().color(self.foregroundRole())
        outline = QColor(self.text_outline_color)
        if not self.isEnabled():
            fill.setAlpha(155)
            outline.setAlpha(155)
        align = int(self.alignment()) or int(Qt.AlignLeft | Qt.AlignVCenter)
        if self.wordWrap():
            align |= int(Qt.TextWordWrap)
        draw_outlined_text(
            painter,
            cr,
            align,
            text,
            fill,
            outline,
            offsets=self._outline_offsets,
        )
        painter.end()


# ================= Meter Widgets =================


class RelativeMeter(QWidget):
    """Centered horizontal meter with optional custom target zone overlay."""

    def __init__(
        self,
        max_range=30.0,
        left_label="Darker",
        right_label="Brighter",
        left_color="#4cc9f0",
        right_color="#ff9f1c",
        parent=None,
    ):
        super().__init__(parent)
        self.setFixedHeight(30)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.max_range = float(max_range)
        self.left_label = left_label
        self.right_label = right_label
        self.left_color = QColor(left_color)
        self.right_color = QColor(right_color)
        self.track_color = QColor("#2b2d42")
        self.text_color = QColor("#cfd2dc")
        self.text_outline_color = None
        self._outline_offsets = TEXT_OUTLINE_OFFSETS
        self.target_color = QColor("#06d6a0")
        self.value = 0.0
        self.active = False

        self.show_target = False
        self.target_min = 0.0
        self.target_max = 0.0

    def set_range(self, max_range):
        self.max_range = max(1.0, float(max_range))
        self.update()

    def set_theme(
        self,
        surface_color,
        text_color,
        accent_color,
        text_outline_color=None,
        crisp_outline=False,
    ):
        accent = QColor(accent_color)
        self.track_color = QColor(surface_color)
        self.text_color = QColor(text_color)
        self.text_outline_color = (
            QColor(text_outline_color) if text_outline_color is not None else None
        )
        self._outline_offsets = CRISP_OUTLINE_OFFSETS if crisp_outline else TEXT_OUTLINE_OFFSETS
        self.right_color = accent
        self.left_color = accent.darker(125)
        self.update()

    def set_target_zone(self, t_min, t_max, visible=True):
        self.target_min = float(t_min)
        self.target_max = float(t_max)
        self.show_target = bool(visible)
        self.update()

    def set_value(self, value, active=True):
        clipped = float(np.clip(value, -self.max_range, self.max_range))
        new_active = bool(active)
        if new_active == self.active and (
            not new_active or abs(clipped - self.value) < 0.05
        ):
            return
        self.value = clipped
        self.active = new_active
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        bar_y, bar_h = 4, h - 8
        center_x = w / 2.0

        painter.setPen(Qt.NoPen)
        painter.setBrush(self.track_color)
        painter.drawRoundedRect(0, bar_y, w, bar_h, 6, 6)

        tx1 = tx2 = None
        if self.show_target and self.target_max > self.target_min:
            c_min = float(np.clip(self.target_min, -self.max_range, self.max_range))
            c_max = float(np.clip(self.target_max, -self.max_range, self.max_range))
            if c_max > c_min:
                tx1 = int(center_x + (c_min / self.max_range) * (w / 2.0))
                tx2 = int(center_x + (c_max / self.max_range) * (w / 2.0))
                painter.setBrush(QColor(self.target_color.red(), self.target_color.green(), self.target_color.blue(), 55))
                painter.drawRect(tx1, bar_y, tx2 - tx1, bar_h)

        if self.active:
            ratio = self.value / self.max_range
            fill_w = int(abs(ratio) * (w / 2.0))
            in_target = (
                self.show_target and self.target_min <= self.value <= self.target_max
            )
            if in_target:
                painter.setBrush(self.target_color)
            elif ratio >= 0:
                painter.setBrush(self.right_color)
            else:
                painter.setBrush(self.left_color)

            if ratio >= 0:
                painter.drawRoundedRect(int(center_x), bar_y, fill_w, bar_h, 4, 4)
            else:
                painter.drawRoundedRect(
                    int(center_x - fill_w), bar_y, fill_w, bar_h, 4, 4
                )

        if tx1 is not None and tx2 is not None:
            painter.setPen(QPen(self.target_color, 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(tx1, bar_y, tx2 - tx1, bar_h)

        painter.setPen(QPen(self.text_color, 2))
        painter.drawLine(int(center_x), 2, int(center_x), h - 2)

        draw_outlined_text(
            painter,
            QRect(8, bar_y, 100, bar_h),
            Qt.AlignVCenter | Qt.AlignLeft,
            self.left_label,
            self.text_color,
            self.text_outline_color,
            offsets=self._outline_offsets,
        )
        if w >= 240:
            draw_outlined_text(
                painter,
                QRect(int(center_x - 45), bar_y, 90, bar_h),
                Qt.AlignVCenter | Qt.AlignCenter,
                "Baseline",
                self.text_color,
                self.text_outline_color,
                offsets=self._outline_offsets,
            )
        draw_outlined_text(
            painter,
            QRect(w - 108, bar_y, 100, bar_h),
            Qt.AlignVCenter | Qt.AlignRight,
            self.right_label,
            self.text_color,
            self.text_outline_color,
            offsets=self._outline_offsets,
        )


class LinearMeter(QWidget):
    """Left-to-right meter (0 to max_value) with optional custom target zone."""

    def __init__(
        self,
        max_value=6.0,
        left_label="Monotone",
        right_label="Expressive",
        fill_color="#f72585",
        parent=None,
    ):
        super().__init__(parent)
        self.setFixedHeight(30)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.max_value = float(max_value)
        self.left_label = left_label
        self.right_label = right_label
        self.fill_color = QColor(fill_color)
        self.track_color = QColor("#2b2d42")
        self.text_color = QColor("#cfd2dc")
        self.text_outline_color = None
        self._outline_offsets = TEXT_OUTLINE_OFFSETS
        self.target_color = QColor("#06d6a0")
        self.value = 0.0
        self.active = False

        self.show_target = False
        self.target_min = 0.0
        self.target_max = 0.0

    def set_range(self, max_value):
        self.max_value = max(1.0, float(max_value))
        self.update()

    def set_theme(
        self,
        surface_color,
        text_color,
        accent_color,
        text_outline_color=None,
        crisp_outline=False,
    ):
        self.track_color = QColor(surface_color)
        self.text_color = QColor(text_color)
        self.text_outline_color = (
            QColor(text_outline_color) if text_outline_color is not None else None
        )
        self._outline_offsets = CRISP_OUTLINE_OFFSETS if crisp_outline else TEXT_OUTLINE_OFFSETS
        self.fill_color = QColor(accent_color)
        self.update()

    def set_target_zone(self, t_min, t_max, visible=True):
        self.target_min = float(t_min)
        self.target_max = float(t_max)
        self.show_target = bool(visible)
        self.update()

    def set_value(self, value, active=True):
        clipped = float(np.clip(value, 0.0, self.max_value))
        new_active = bool(active)
        if new_active == self.active and (
            not new_active or abs(clipped - self.value) < 0.05
        ):
            return
        self.value = clipped
        self.active = new_active
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        bar_y, bar_h = 4, h - 8

        painter.setPen(Qt.NoPen)
        painter.setBrush(self.track_color)
        painter.drawRoundedRect(0, bar_y, w, bar_h, 6, 6)

        tx1 = tx2 = None
        if self.show_target and self.target_max > self.target_min:
            c_min = float(np.clip(self.target_min, 0.0, self.max_value))
            c_max = float(np.clip(self.target_max, 0.0, self.max_value))
            if c_max > c_min:
                tx1 = int((c_min / self.max_value) * w)
                tx2 = int((c_max / self.max_value) * w)
                painter.setBrush(QColor(self.target_color.red(), self.target_color.green(), self.target_color.blue(), 55))
                painter.drawRect(tx1, bar_y, tx2 - tx1, bar_h)

        if self.active:
            fill_w = int((self.value / self.max_value) * w)
            in_target = (
                self.show_target and self.target_min <= self.value <= self.target_max
            )
            painter.setBrush(self.target_color if in_target else self.fill_color)
            painter.drawRoundedRect(0, bar_y, fill_w, bar_h, 4, 4)

        if tx1 is not None and tx2 is not None:
            painter.setPen(QPen(self.target_color, 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(tx1, bar_y, tx2 - tx1, bar_h)

        draw_outlined_text(
            painter,
            QRect(8, bar_y, 100, bar_h),
            Qt.AlignVCenter | Qt.AlignLeft,
            self.left_label,
            self.text_color,
            self.text_outline_color,
            offsets=self._outline_offsets,
        )
        draw_outlined_text(
            painter,
            QRect(w - 108, bar_y, 100, bar_h),
            Qt.AlignVCenter | Qt.AlignRight,
            self.right_label,
            self.text_color,
            self.text_outline_color,
            offsets=self._outline_offsets,
        )


class BreathinessMeter(QWidget):
    """Display estimated harmonic-to-noise ratio and input level."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(30)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.hnr_label = OutlinedLabel("HNR: -- dB")
        self.hnr_label.setFixedWidth(100)
        self.hnr_label.setWordWrap(False)
        self.hnr_label.setFixedHeight(24)
        self.hnr_label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.hnr_label.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        self.loudness_label = OutlinedLabel("Loudness: -- dBFS")
        self.loudness_label.setFixedWidth(136)
        self.loudness_label.setWordWrap(False)
        self.loudness_label.setFixedHeight(24)
        self.loudness_label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.loudness_label.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
        self.bar = QProgressBar()
        self.bar.setRange(0, 40)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(18)
        self.bar.setToolTip(
            "Estimated HNR: lower values are typically breathier. "
            "Level is digital dBFS, not calibrated sound pressure."
        )
        layout.addWidget(self.hnr_label)
        layout.addWidget(self.bar, stretch=1)
        layout.addWidget(self.loudness_label)
        self._last_active = None
        self._last_hnr = None
        self._last_loudness = None
        self._last_bar_val = None
        self.set_metrics(None, None, active=False)

    def set_theme(self, text_outline_color=None, bold_outline=False):
        self.hnr_label.set_text_outline(text_outline_color, bold=bold_outline)
        self.loudness_label.set_text_outline(text_outline_color, bold=bold_outline)

    def set_metrics(self, hnr_db, loudness_dbfs, active=True):
        new_active = bool(active)
        if not new_active:
            if self._last_active is False:
                return
            self._last_active = False
            self._last_hnr = None
            self._last_loudness = None
            self._last_bar_val = 0
            self.hnr_label.setText("HNR: -- dB")
            self.loudness_label.setText("Loudness: -- dBFS")
            self.bar.setValue(0)
            self.bar.setEnabled(False)
            return

        hnr_val = (
            float(hnr_db)
            if hnr_db is not None and np.isfinite(hnr_db)
            else None
        )
        loud_val = (
            float(loudness_dbfs)
            if loudness_dbfs is not None and np.isfinite(loudness_dbfs)
            else None
        )
        bar_val = (
            0
            if hnr_val is None
            else int(np.clip(round(hnr_val + 10.0), 0, 40))
        )

        hnr_same = (
            (hnr_val is None and self._last_hnr is None)
            or (
                hnr_val is not None
                and self._last_hnr is not None
                and abs(hnr_val - self._last_hnr) < 0.05
            )
        )
        loud_same = (
            (loud_val is None and self._last_loudness is None)
            or (
                loud_val is not None
                and self._last_loudness is not None
                and abs(loud_val - self._last_loudness) < 0.05
            )
        )
        if (
            self._last_active is True
            and hnr_same
            and loud_same
            and bar_val == self._last_bar_val
        ):
            return

        if self._last_active is not True:
            self.bar.setEnabled(True)
        self._last_active = True

        if not hnr_same or self._last_hnr is None and hnr_val is None:
            new_hnr_txt = "HNR: -- dB" if hnr_val is None else f"HNR: {hnr_val:.1f} dB"
            if self.hnr_label.text() != new_hnr_txt:
                self.hnr_label.setText(new_hnr_txt)
            self._last_hnr = hnr_val
        if bar_val != self._last_bar_val:
            self.bar.setValue(bar_val)
            self._last_bar_val = bar_val

        if not loud_same or self._last_loudness is None and loud_val is None:
            new_loud_txt = (
                "Loudness: -- dBFS"
                if loud_val is None
                else f"Loudness: {loud_val:.1f} dBFS"
            )
            if self.loudness_label.text() != new_loud_txt:
                self.loudness_label.setText(new_loud_txt)
            self._last_loudness = loud_val


class VowelSpacePlot(QWidget):
    """Plot calibrated vowel formants and the current live F1/F2 point."""

    VOWELS = (
        ("vowel_i", "/i/"),
        ("vowel_a", "/a/"),
        ("vowel_u", "/u/"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(140, 140)
        self.baselines = {}
        self.live_formants = None
        self.formants_available = True
        self.background_color = QColor("#1a1b26")
        self.text_color = QColor("#cfd2dc")
        self.text_outline_color = None
        self.grid_color = QColor("#353949")
        self.accent_color = QColor("#4cc9f0")
        self.background_opacity = 1.0

    def set_theme(
        self, surface_color, text_color, accent_color, opacity=1.0, text_outline_color=None
    ):
        surface = QColor(surface_color)
        self.background_color = surface
        self.background_opacity = float(np.clip(opacity, 0.0, 1.0))
        self.background_color.setAlphaF(self.background_opacity)
        self.text_color = QColor(text_color)
        self.text_outline_color = (
            QColor(text_outline_color) if text_outline_color is not None else None
        )
        self.accent_color = QColor(accent_color)
        self.grid_color = (
            surface.darker(125) if surface.lightness() > 127
            else surface.lighter(145)
        )
        self.setAttribute(
            Qt.WA_TranslucentBackground, self.background_opacity < 1.0
        )
        self.update()

    def set_formants_available(self, available):
        self.formants_available = bool(available)
        self.update()

    def set_baselines(self, baselines):
        self.baselines = {}
        for key, _ in self.VOWELS:
            entry = baselines.get(key)
            if not isinstance(entry, dict):
                continue
            f1, f2 = entry.get("f1"), entry.get("f2")
            try:
                f1, f2 = float(f1), float(f2)
            except (TypeError, ValueError):
                continue
            if (
                np.isfinite(f1)
                and np.isfinite(f2)
                and f1 > 0
                and f2 > 0
            ):
                self.baselines[key] = (f1, f2)
        self.update()

    def set_live_formants(self, f1, f2):
        if (
            f1 is None
            or f2 is None
            or not np.isfinite(f1)
            or not np.isfinite(f2)
            or f1 <= 0
            or f2 <= 0
        ):
            if self.live_formants is None:
                return
            self.live_formants = None
        else:
            new_val = (float(f1), float(f2))
            if (
                self.live_formants is not None
                and abs(self.live_formants[0] - new_val[0]) < 0.05
                and abs(self.live_formants[1] - new_val[1]) < 0.05
            ):
                return
            self.live_formants = new_val
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), self.background_color)
        draw_outlined_text_at(
            painter, 12, 21, "Vowel Space (F1 vs. F2)", self.text_color, self.text_outline_color
        )
        painter.setPen(QPen(self.text_color, 1))
        painter.setBrush(QColor("#ff9f1c"))
        painter.drawEllipse(self.width() - 52, 12, 9, 9)
        draw_outlined_text_at(
            painter, self.width() - 39, 21, "Live", self.text_color, self.text_outline_color
        )

        left, top = 48, 34
        right, bottom = self.width() - 14, self.height() - 38
        if right <= left or bottom <= top:
            return

        f1_min, f1_max = 150.0, 1200.0
        f2_min, f2_max = 500.0, 3200.0

        def to_point(formants):
            f1, f2 = formants
            x = left + (f2_max - f2) / (f2_max - f2_min) * (right - left)
            y = top + (f1 - f1_min) / (f1_max - f1_min) * (bottom - top)
            return int(round(x)), int(round(y))

        painter.setPen(QPen(self.grid_color, 1))
        painter.drawRect(left, top, right - left, bottom - top)
        for fraction in (0.25, 0.5, 0.75):
            x = int(left + fraction * (right - left))
            y = int(top + fraction * (bottom - top))
            painter.setPen(QPen(self.grid_color, 1))
            painter.drawLine(x, top, x, bottom)
            painter.drawLine(left, y, right, y)
            f2_tick = int(round(f2_max - fraction * (f2_max - f2_min)))
            f1_tick = int(round(f1_min + fraction * (f1_max - f1_min)))
            draw_outlined_text_at(
                painter, x - 18, bottom + 15, str(f2_tick), self.text_color, self.text_outline_color
            )
            draw_outlined_text_at(
                painter, 4, y + 4, str(f1_tick), self.text_color, self.text_outline_color
            )

        draw_outlined_text_at(
            painter,
            left,
            self.height() - 8,
            "F2 (Hz)  Front \u2192 Back",
            self.text_color,
            self.text_outline_color,
        )
        painter.save()
        painter.translate(14, bottom)
        painter.rotate(-90)
        draw_outlined_text_at(
            painter, 0, 0, "F1 (Hz)", self.text_color, self.text_outline_color
        )
        painter.restore()

        calibrated = [key for key, _ in self.VOWELS if key in self.baselines]
        painter.save()
        painter.setClipRect(left + 1, top + 1, right - left - 2, bottom - top - 2)
        if len(calibrated) == len(self.VOWELS):
            triangle = [to_point(self.baselines[key]) for key, _ in self.VOWELS]
            painter.setPen(QPen(self.accent_color, 2))
            for start, end in zip(triangle, triangle[1:] + triangle[:1]):
                painter.drawLine(start[0], start[1], end[0], end[1])

        for key, label in self.VOWELS:
            if key not in self.baselines:
                continue
            x, y = to_point(self.baselines[key])
            painter.setPen(QPen(self.text_color, 1))
            painter.setBrush(self.accent_color)
            painter.drawEllipse(x - 5, y - 5, 10, 10)
            draw_outlined_text_at(
                painter, x + 7, y - 5, label, self.text_color, self.text_outline_color
            )

        if self.live_formants is not None:
            x, y = to_point(self.live_formants)
            painter.setPen(QPen(self.text_color, 2))
            painter.setBrush(QColor("#ff9f1c"))
            painter.drawEllipse(x - 7, y - 7, 14, 14)
        painter.restore()

        if not self.formants_available:
            draw_outlined_text_at(
                painter,
                left + 4,
                bottom - 6,
                "Install praat-parselmouth for live formants",
                self.text_color,
                self.text_outline_color,
            )
        elif len(calibrated) < len(self.VOWELS):
            draw_outlined_text_at(
                painter,
                left + 4,
                bottom - 6,
                "Calibrate /a/, /i/, and /u/ to draw the triangle",
                self.text_color,
                self.text_outline_color,
            )


INPUT_METER_MIN_DBFS = -60.0
INPUT_METER_MAX_DBFS = 0.0
INPUT_METER_CLIP_THRESHOLD = 0.98
INPUT_METER_CLIP_LATCH_SECONDS = 1.75
INPUT_METER_QUIET_SPEECH_DBFS = -29.0
INPUT_METER_QUIET_MIN_FRAMES = 6
INPUT_METER_QUIET_WINDOW_FRAMES = 12
INPUT_METER_PEAK_DECAY_DB_PER_SEC = 18.0


def amplitude_to_dbfs(amplitude, min_db=INPUT_METER_MIN_DBFS, max_db=INPUT_METER_MAX_DBFS):
    """Map linear sample/RMS amplitude in [0, 1] to clamped dBFS."""
    try:
        val = float(amplitude)
    except (TypeError, ValueError):
        return float(min_db)
    if not np.isfinite(val) or val <= 0.0:
        return float(min_db)
    db = 20.0 * np.log10(max(val, 1e-12))
    return float(np.clip(db, min_db, max_db))


def dbfs_to_ratio(dbfs, min_db=INPUT_METER_MIN_DBFS, max_db=INPUT_METER_MAX_DBFS):
    """Map dBFS value onto [0.0, 1.0] for unified meter and gate-marker rendering."""
    try:
        val = float(dbfs)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(val) or max_db <= min_db:
        return 0.0
    return float(np.clip((val - min_db) / (max_db - min_db), 0.0, 1.0))


class InputLevelMeter(QWidget):
    """Compact live dBFS RMS/peak meter with aligned noise-gate line, clip latch, and low-level hint."""

    def __init__(self, gate_rms=0.012, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(150)
        self.setFixedHeight(26)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setToolTip(
            "Live microphone input level (-60 to 0 dBFS). Vertical line shows the Noise Gate "
            "threshold; red CLIP latches on peaks >= 0.98 (click to clear)."
        )

        self.track_color = QColor("#202833")
        self.text_color = QColor("#ffffff")
        self.text_outline_color = None
        self._outline_offsets = TEXT_OUTLINE_OFFSETS
        self.accent_color = QColor("#4cc9f0")

        self.rms_dbfs = INPUT_METER_MIN_DBFS
        self.peak_dbfs = INPUT_METER_MIN_DBFS
        self.peak_hold_dbfs = INPUT_METER_MIN_DBFS
        self.gate_rms = max(float(gate_rms), 1e-6)
        self.gate_dbfs = amplitude_to_dbfs(self.gate_rms)

        self.active = False
        self.clip_latched = False
        self.too_quiet = False
        self._clip_latch_until = 0.0
        self._last_update_ts = None
        self._silence_since = None
        self._active_speech_peaks = deque(maxlen=INPUT_METER_QUIET_WINDOW_FRAMES)

    def set_theme(
        self,
        surface_color,
        text_color,
        accent_color,
        text_outline_color=None,
        crisp_outline=False,
    ):
        self.track_color = QColor(surface_color)
        self.text_color = QColor(text_color)
        self.text_outline_color = (
            QColor(text_outline_color) if text_outline_color is not None else None
        )
        self._outline_offsets = CRISP_OUTLINE_OFFSETS if crisp_outline else TEXT_OUTLINE_OFFSETS
        self.accent_color = QColor(accent_color)
        self.update()

    def set_gate_threshold(self, rms_threshold):
        try:
            val = float(rms_threshold)
        except (TypeError, ValueError):
            return
        self.gate_rms = max(val, 1e-6)
        self.gate_dbfs = amplitude_to_dbfs(self.gate_rms)
        self.update()

    def gate_ratio(self):
        return dbfs_to_ratio(self.gate_dbfs, INPUT_METER_MIN_DBFS, INPUT_METER_MAX_DBFS)

    def rms_ratio(self):
        return dbfs_to_ratio(self.rms_dbfs, INPUT_METER_MIN_DBFS, INPUT_METER_MAX_DBFS)

    def update_level(self, rms, peak, active=True, now=None):
        ts = time.monotonic() if now is None else float(now)
        if not active:
            self.reset()
            return

        rms_val = max(0.0, float(rms)) if np.isfinite(rms) else 0.0
        peak_val = max(0.0, float(peak)) if np.isfinite(peak) else 0.0

        prev_active = self.active
        prev_rms_dbfs = self.rms_dbfs
        prev_peak_hold_dbfs = self.peak_hold_dbfs
        prev_clip_latched = self.clip_latched
        prev_too_quiet = self.too_quiet

        self.active = True
        self.rms_dbfs = amplitude_to_dbfs(rms_val)
        self.peak_dbfs = amplitude_to_dbfs(peak_val)

        if self._last_update_ts is None:
            self.peak_hold_dbfs = self.peak_dbfs
        else:
            dt = max(0.0, ts - self._last_update_ts)
            decayed = max(
                INPUT_METER_MIN_DBFS,
                self.peak_hold_dbfs - INPUT_METER_PEAK_DECAY_DB_PER_SEC * dt,
            )
            self.peak_hold_dbfs = max(self.peak_dbfs, decayed)
        self._last_update_ts = ts

        if peak_val >= INPUT_METER_CLIP_THRESHOLD:
            self.clip_latched = True
            self._clip_latch_until = ts + INPUT_METER_CLIP_LATCH_SECONDS
        elif self.clip_latched and ts >= self._clip_latch_until:
            self.clip_latched = False

        if rms_val >= self.gate_rms:
            self._silence_since = None
            self._active_speech_peaks.append(self.peak_dbfs)
            if self.peak_dbfs >= INPUT_METER_QUIET_SPEECH_DBFS:
                self.too_quiet = False
            elif (
                len(self._active_speech_peaks) >= INPUT_METER_QUIET_MIN_FRAMES
                and max(self._active_speech_peaks) < INPUT_METER_QUIET_SPEECH_DBFS
            ):
                self.too_quiet = True
        else:
            if self._silence_since is None:
                self._silence_since = ts
            if ts - self._silence_since >= 2.0:
                self.too_quiet = False
                self._active_speech_peaks.clear()

        if (
            prev_active
            and self.clip_latched == prev_clip_latched
            and self.too_quiet == prev_too_quiet
            and abs(self.rms_dbfs - prev_rms_dbfs) < 0.05
            and abs(self.peak_hold_dbfs - prev_peak_hold_dbfs) < 0.05
        ):
            return
        self.update()

    def clear_clip(self):
        self.clip_latched = False
        self._clip_latch_until = 0.0
        self.update()

    def reset(self):
        changed = (
            self.active
            or self.clip_latched
            or self.too_quiet
            or abs(self.rms_dbfs - INPUT_METER_MIN_DBFS) >= 0.05
            or abs(self.peak_hold_dbfs - INPUT_METER_MIN_DBFS) >= 0.05
        )
        self.rms_dbfs = INPUT_METER_MIN_DBFS
        self.peak_dbfs = INPUT_METER_MIN_DBFS
        self.peak_hold_dbfs = INPUT_METER_MIN_DBFS
        self.active = False
        self.clip_latched = False
        self.too_quiet = False
        self._clip_latch_until = 0.0
        self._last_update_ts = None
        self._silence_since = None
        self._active_speech_peaks.clear()
        if changed:
            self.update()

    def mousePressEvent(self, event):
        if self.clip_latched:
            self.clear_clip()
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w = max(1, self.width())
        h = max(1, self.height())
        clip_w = 42
        gap = 4
        bar_w = max(40, w - clip_w - gap)
        bar_y = 3
        bar_h = max(8, h - 6)

        painter.setPen(Qt.NoPen)
        painter.setBrush(self.track_color)
        painter.drawRoundedRect(0, bar_y, bar_w, bar_h, 4, 4)

        if self.active:
            rms_w = int(round(self.rms_ratio() * bar_w))
            if rms_w > 0:
                if self.rms_dbfs >= -1.5:
                    fill = QColor("#ef476f")
                elif self.rms_dbfs >= -6.0:
                    fill = QColor("#ff9f1c")
                elif self.rms_dbfs >= self.gate_dbfs:
                    fill = QColor("#06d6a0")
                else:
                    fill = QColor("#5c677d")
                painter.setBrush(fill)
                painter.drawRoundedRect(0, bar_y, rms_w, bar_h, 3, 3)

            peak_ratio = dbfs_to_ratio(
                self.peak_hold_dbfs, INPUT_METER_MIN_DBFS, INPUT_METER_MAX_DBFS
            )
            if peak_ratio > 0.0:
                peak_x = int(np.clip(round(peak_ratio * (bar_w - 2)), 0, max(0, bar_w - 2)))
                peak_color = (
                    QColor("#ef476f") if self.peak_hold_dbfs >= -1.5 else QColor(self.text_color)
                )
                painter.setPen(QPen(peak_color, 2))
                painter.drawLine(peak_x, bar_y + 1, peak_x, bar_y + bar_h - 1)

        # Noise-gate threshold marker mapped onto the identical dBFS scale
        gate_x = int(np.clip(round(self.gate_ratio() * (bar_w - 1)), 1, max(1, bar_w - 2)))
        painter.setPen(QPen(self.accent_color, 2))
        painter.drawLine(gate_x, 1, gate_x, h - 1)

        if self.too_quiet and not self.clip_latched and bar_w >= 80:
            small_font = QFont(painter.font())
            small_font.setPointSize(max(7, small_font.pointSize() - 1))
            painter.setFont(small_font)
            draw_outlined_text(
                painter,
                QRect(6, bar_y, bar_w - 12, bar_h),
                int(Qt.AlignVCenter | Qt.AlignRight),
                "Low level",
                QColor("#ffd166"),
                self.text_outline_color,
                offsets=self._outline_offsets,
            )

        clip_rect = QRect(bar_w + gap, bar_y, clip_w, bar_h)
        clip_font = QFont(painter.font())
        clip_font.setBold(True)
        clip_font.setPointSize(max(7, clip_font.pointSize() - 1))
        painter.setFont(clip_font)
        if self.clip_latched:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#ef476f"))
            painter.drawRoundedRect(clip_rect, 4, 4)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(clip_rect, Qt.AlignCenter, "CLIP")
        else:
            border_color = QColor(self.track_color).lighter(145)
            painter.setPen(QPen(border_color, 1))
            painter.setBrush(self.track_color)
            painter.drawRoundedRect(clip_rect, 4, 4)
            dim_text = QColor(self.text_color)
            dim_text.setAlpha(110)
            painter.setPen(dim_text)
            painter.drawText(clip_rect, Qt.AlignCenter, "CLIP")

