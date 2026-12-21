# -*- coding: utf-8 -*-
"""
Interactive Crop & Rotate Panels Dialog (PyQt6).

Lets the user isolate individual chart panels from a multi-panel figure and/or rotate
a sideways figure in 90-degree increments without leaving Plot-in.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QIcon,
    QImage,
    QKeyEvent,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QGraphicsItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from core.panel_splitter import (
    PanelCropSpec,
    detect_panels_in_image,
    normalize_rotation_deg,
    read_image_bgr,
    rotate_bbox_90,
    rotate_image_90,
)

logger = logging.getLogger(__name__)

_ICONS_DIR = Path(__file__).resolve().parent.parent / "ui" / "rendering" / "icons"

_HANDLE_NONE = ""
_HANDLE_CURSORS = {
    "nw": Qt.CursorShape.SizeFDiagCursor,
    "se": Qt.CursorShape.SizeFDiagCursor,
    "ne": Qt.CursorShape.SizeBDiagCursor,
    "sw": Qt.CursorShape.SizeBDiagCursor,
    "n": Qt.CursorShape.SizeVerCursor,
    "s": Qt.CursorShape.SizeVerCursor,
    "e": Qt.CursorShape.SizeHorCursor,
    "w": Qt.CursorShape.SizeHorCursor,
}


def _load_dialog_icon(icon_name: str) -> QIcon:
    path = _ICONS_DIR / icon_name
    if path.is_file():
        return QIcon(str(path))
    return QIcon()


def _bgr_to_qpixmap(img_bgr: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class PanelBoxItem(QGraphicsRectItem):
    """Resizable, movable panel ROI rectangle with numbered badge and 8 resize handles."""

    MIN_SIZE = 16.0

    def __init__(
        self,
        rect: QRectF,
        *,
        panel_number: int = 1,
        chart_type: Optional[str] = None,
        bounds_getter: Optional[Callable[[], QRectF]] = None,
        on_changed: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(rect.normalized())
        self.panel_number = panel_number
        self.chart_type = chart_type
        self._bounds_getter = bounds_getter
        self._on_changed = on_changed
        self._active_handle: str = _HANDLE_NONE
        self._drag_origin: Optional[QPointF] = None
        self._orig_rect: Optional[QRectF] = None

        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        self.setZValue(10.0)

    def _scene_handle_radius(self) -> float:
        """Keep resize handles visually ~7px regardless of view zoom."""
        scene = self.scene()
        if scene and scene.views():
            scale = max(0.05, scene.views()[0].transform().m11())
            return 7.0 / scale
        return 7.0

    def _handle_centers(self) -> Dict[str, QPointF]:
        r = self.rect()
        cx, cy = r.center().x(), r.center().y()
        return {
            "nw": r.topLeft(),
            "n": QPointF(cx, r.top()),
            "ne": r.topRight(),
            "e": QPointF(r.right(), cy),
            "se": r.bottomRight(),
            "s": QPointF(cx, r.bottom()),
            "sw": r.bottomLeft(),
            "w": QPointF(r.left(), cy),
        }

    def _hit_test_handle(self, pos: QPointF) -> str:
        tol = self._scene_handle_radius() * 1.4
        for name, pt in self._handle_centers().items():
            if abs(pos.x() - pt.x()) <= tol and abs(pos.y() - pt.y()) <= tol:
                return name
        return _HANDLE_NONE

    def hoverMoveEvent(self, event) -> None:
        handle = self._hit_test_handle(event.pos())
        if handle:
            self.setCursor(_HANDLE_CURSORS[handle])
        else:
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        super().hoverMoveEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self.unsetCursor()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            handle = self._hit_test_handle(event.pos())
            if handle:
                self._active_handle = handle
                self._drag_origin = event.pos()
                self._orig_rect = QRectF(self.rect())
                self.setSelected(True)
                event.accept()
                return
        self._active_handle = _HANDLE_NONE
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._active_handle and self._orig_rect is not None:
            pos = event.pos()
            bounds = self._bounds_getter() if self._bounds_getter else QRectF(0, 0, 1e6, 1e6)
            r = QRectF(self._orig_rect)
            px = max(bounds.left() - self.pos().x(), min(bounds.right() - self.pos().x(), pos.x()))
            py = max(bounds.top() - self.pos().y(), min(bounds.bottom() - self.pos().y(), pos.y()))

            if "w" in self._active_handle:
                r.setLeft(min(px, r.right() - self.MIN_SIZE))
            if "e" in self._active_handle:
                r.setRight(max(px, r.left() + self.MIN_SIZE))
            if "n" in self._active_handle:
                r.setTop(min(py, r.bottom() - self.MIN_SIZE))
            if "s" in self._active_handle:
                r.setBottom(max(py, r.top() + self.MIN_SIZE))

            self.prepareGeometryChange()
            self.setRect(r.normalized())
            if self._on_changed:
                self._on_changed()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._active_handle:
            self._active_handle = _HANDLE_NONE
            self._orig_rect = None
            self._drag_origin = None
            if self._on_changed:
                self._on_changed()
            event.accept()
            return
        super().mouseReleaseEvent(event)
        # Bake item position offset back into rect coordinates and clamp to image bounds
        self._bake_and_clamp()

    def _bake_and_clamp(self) -> None:
        scene_r = self.mapRectToScene(self.rect()).normalized()
        if self._bounds_getter:
            b = self._bounds_getter()
            w = min(scene_r.width(), b.width())
            h = min(scene_r.height(), b.height())
            x = max(b.left(), min(b.right() - w, scene_r.left()))
            y = max(b.top(), min(b.bottom() - h, scene_r.top()))
            scene_r = QRectF(x, y, w, h)
        self.prepareGeometryChange()
        self.setPos(0.0, 0.0)
        self.setRect(scene_r)
        if self._on_changed:
            self._on_changed()

    def scene_xyxy(self) -> Tuple[int, int, int, int]:
        r = self.mapRectToScene(self.rect()).normalized()
        return (
            int(round(r.left())),
            int(round(r.top())),
            int(round(r.right())),
            int(round(r.bottom())),
        )

    def boundingRect(self) -> QRectF:
        pad = self._scene_handle_radius() * 2.0
        return self.rect().adjusted(-pad, -pad - 24.0, pad, pad)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        r = self.rect()
        selected = self.isSelected()
        border_col = QColor("#FF9800") if selected else QColor("#4da3ff")
        fill_col = QColor(255, 152, 0, 42) if selected else QColor(77, 163, 255, 28)

        painter.save()
        painter.fillRect(r, QBrush(fill_col))

        pen = QPen(border_col, 2.2 if selected else 1.8)
        pen.setCosmetic(True)
        if not selected:
            pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawRect(r)

        # Draw resize handles when selected (or subtle corners otherwise)
        hr = self._scene_handle_radius()
        handle_fill = QBrush(QColor("#ffffff"))
        handle_pen = QPen(border_col, 1.5)
        handle_pen.setCosmetic(True)
        painter.setBrush(handle_fill)
        painter.setPen(handle_pen)
        handles_to_draw = self._handle_centers().values() if selected else [
            r.topLeft(), r.topRight(), r.bottomLeft(), r.bottomRight()
        ]
        for pt in handles_to_draw:
            painter.drawRect(QRectF(pt.x() - hr * 0.65, pt.y() - hr * 0.65, hr * 1.3, hr * 1.3))

        # Draw corner label pill in device-independent visual size
        label_text = f"Panel {self.panel_number}"
        if self.chart_type and self.chart_type != "chart":
            label_text = f"{label_text} ({self.chart_type})"

        inv_scale = 1.0
        scene = self.scene()
        if scene and scene.views():
            inv_scale = 1.0 / max(0.05, scene.views()[0].transform().m11())

        painter.translate(r.left(), r.top())
        painter.scale(inv_scale, inv_scale)
        font = QFont()
        font.setPointSize(9)
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(label_text) + 12
        th = fm.height() + 4
        pill_rect = QRectF(0, 0, tw, th)
        painter.fillRect(pill_rect, QBrush(border_col))
        painter.setPen(QColor("#111111") if selected else QColor("#ffffff"))
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, label_text)
        painter.restore()


class _PanelCanvasView(QGraphicsView):
    """QGraphicsView supporting drag-to-draw panel boxes and mouse-wheel zooming."""

    box_drawn = pyqtSignal(object)  # QRectF
    delete_requested = pyqtSignal()

    def __init__(self, scene: QGraphicsScene, bounds_getter: Callable[[], QRectF], parent=None) -> None:
        super().__init__(scene, parent)
        self._bounds_getter = bounds_getter
        self._drawing = False
        self._draw_start: Optional[QPointF] = None
        self._rubber_item: Optional[QGraphicsRectItem] = None

        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(QBrush(QColor("#1a1a1a")))
        self.setDragMode(QGraphicsView.DragMode.NoDrag)

    def _clamp_to_bounds(self, pt: QPointF) -> QPointF:
        b = self._bounds_getter()
        return QPointF(
            max(b.left(), min(b.right(), pt.x())),
            max(b.top(), min(b.bottom(), pt.y())),
        )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            super().mousePressEvent(event)
            return

        if event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.position().toPoint())
            # Check if clicking on an existing PanelBoxItem
            clicked_items = self.items(event.position().toPoint())
            hit_box = any(isinstance(it, PanelBoxItem) for it in clicked_items)
            if not hit_box:
                b = self._bounds_getter()
                if b.contains(scene_pos):
                    self.scene().clearSelection()
                    self._drawing = True
                    self._draw_start = self._clamp_to_bounds(scene_pos)
                    pen = QPen(QColor("#4da3ff"), 2.0, Qt.PenStyle.DashLine)
                    pen.setCosmetic(True)
                    self._rubber_item = self.scene().addRect(
                        QRectF(self._draw_start, self._draw_start),
                        pen,
                        QBrush(QColor(77, 163, 255, 36)),
                    )
                    self._rubber_item.setZValue(50.0)
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drawing and self._draw_start is not None and self._rubber_item is not None:
            curr = self._clamp_to_bounds(self.mapToScene(event.position().toPoint()))
            self._rubber_item.setRect(QRectF(self._draw_start, curr).normalized())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            super().mouseReleaseEvent(event)
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            return

        if self._drawing and event.button() == Qt.MouseButton.LeftButton:
            self._drawing = False
            rect = QRectF()
            if self._rubber_item is not None:
                rect = self._rubber_item.rect().normalized()
                self.scene().removeItem(self._rubber_item)
                self._rubber_item = None
            self._draw_start = None
            if rect.width() >= PanelBoxItem.MIN_SIZE and rect.height() >= PanelBoxItem.MIN_SIZE:
                self.box_drawn.emit(rect)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.pixelDelta().y()
        if delta > 0:
            self.scale(1.15, 1.15)
        elif delta < 0:
            self.scale(1.0 / 1.15, 1.0 / 1.15)
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class PanelSplitterDialog(QDialog):
    """Interactive dialog for cropping multi-panel figures and rotating images."""

    def __init__(
        self,
        image_path: Union[str, Path],
        *,
        initial_proposals: Optional[Sequence[Dict[str, Any]]] = None,
        model_manager: Optional[Any] = None,
        is_pdf_backed: bool = False,
        allow_exclude_parent: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.image_path = Path(str(image_path))
        self._model_manager = model_manager
        self._is_pdf_backed = bool(is_pdf_backed)
        self._allow_exclude_parent = bool(allow_exclude_parent)

        raw_bgr = read_image_bgr(self.image_path)
        if raw_bgr is None or raw_bgr.size == 0:
            raise ValueError(f"Could not open image for panel splitting: {self.image_path}")
        self._orig_bgr = raw_bgr
        self._view_rotation_deg: int = 0
        self._current_bgr = self._orig_bgr.copy()

        self._box_items: List[PanelBoxItem] = []
        self._pixmap_item: Optional[QGraphicsPixmapItem] = None

        self.setWindowTitle(f"Split / Rotate Panels — {self.image_path.name}")
        self.resize(960, 720)
        self._setup_ui()
        self._refresh_pixmap(fit=True)

        if initial_proposals:
            for prop in initial_proposals:
                xyxy = prop.get("xyxy") if isinstance(prop, dict) else None
                if xyxy and len(xyxy) == 4:
                    self.add_panel_box(
                        xyxy,
                        chart_type=prop.get("chart_type") if isinstance(prop, dict) else None,
                    )
        self._update_status_and_buttons()

    @property
    def view_rotation_deg(self) -> int:
        return self._view_rotation_deg

    @property
    def exclude_parent(self) -> bool:
        return bool(self._chk_exclude_parent.isChecked())

    @property
    def analyze_immediately(self) -> bool:
        return bool(self._chk_analyze_now.isChecked())

    def _image_bounds(self) -> QRectF:
        h, w = self._current_bgr.shape[:2]
        return QRectF(0.0, 0.0, float(w), float(h))

    def _setup_ui(self) -> None:
        self.setStyleSheet(
            "QDialog { background-color: #1e1e1e; color: #e0e0e0; } "
            "QPushButton { background-color: #2d2d30; color: #e0e0e0; border: 1px solid #454545; "
            "border-radius: 4px; padding: 5px 10px; font-size: 11px; } "
            "QPushButton:hover { background-color: #3e3e42; border-color: #007acc; } "
            "QPushButton:disabled { background-color: #252526; color: #666666; border-color: #333333; } "
            "QCheckBox { color: #d4d4d4; font-size: 11px; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 10)
        root.setSpacing(8)

        # ── Toolbar row ──
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)

        self._btn_rot_ccw = QPushButton("Rotate 90° CCW")
        self._btn_rot_ccw.setIcon(_load_dialog_icon("arrow-rotate-left-solid-full.svg"))
        self._btn_rot_ccw.setToolTip("Rotate image 90° counter-clockwise")
        self._btn_rot_ccw.clicked.connect(lambda: self.rotate_view(270))
        toolbar.addWidget(self._btn_rot_ccw)

        self._btn_rot_cw = QPushButton("Rotate 90° CW")
        self._btn_rot_cw.setIcon(_load_dialog_icon("arrow-rotate-right-solid-full.svg"))
        self._btn_rot_cw.setToolTip("Rotate image 90° clockwise")
        self._btn_rot_cw.clicked.connect(lambda: self.rotate_view(90))
        toolbar.addWidget(self._btn_rot_cw)

        sep1 = QFrame()
        sep1.setFrameShape(QFrame.Shape.VLine)
        sep1.setStyleSheet("color: #444;")
        toolbar.addWidget(sep1)

        self._btn_auto = QPushButton("Auto-Detect Panels")
        self._btn_auto.setIcon(_load_dialog_icon("bullseye-solid-full.svg"))
        self._btn_auto.setToolTip("Detect chart panels using type_detect model")
        self._btn_auto.setEnabled(self._model_manager is not None)
        self._btn_auto.clicked.connect(self.auto_detect_panels)
        toolbar.addWidget(self._btn_auto)

        self._btn_full = QPushButton("Add Full Image")
        self._btn_full.setToolTip("Add a box covering the entire image (useful for quick cropping or rotation)")
        self._btn_full.clicked.connect(self.add_full_image_box)
        toolbar.addWidget(self._btn_full)

        self._btn_delete = QPushButton("Delete Selected")
        self._btn_delete.setIcon(_load_dialog_icon("trash-can-solid-full.svg"))
        self._btn_delete.setToolTip("Delete selected panel box (Del / Backspace)")
        self._btn_delete.clicked.connect(self.remove_selected_boxes)
        toolbar.addWidget(self._btn_delete)

        self._btn_clear = QPushButton("Clear All")
        self._btn_clear.clicked.connect(self.clear_boxes)
        toolbar.addWidget(self._btn_clear)

        toolbar.addStretch()

        self._btn_fit = QPushButton("Zoom Fit")
        self._btn_fit.clicked.connect(self._fit_view)
        toolbar.addWidget(self._btn_fit)

        root.addLayout(toolbar)

        # ── Tip / PDF quality banner ──
        tip_bar = QFrame()
        tip_bar.setStyleSheet(
            "QFrame { background-color: #252526; border: 1px solid #3c3c3c; border-radius: 4px; }"
        )
        tip_layout = QHBoxLayout(tip_bar)
        tip_layout.setContentsMargins(8, 5, 8, 5)
        tip_lbl = QLabel(
            "Drag on the image to draw a box around each chart panel. "
            "Include axis numbers, tick labels, and legend inside each box."
        )
        tip_lbl.setStyleSheet("color: #cfcfcf; font-size: 11px; border: none;")
        tip_lbl.setWordWrap(True)
        tip_layout.addWidget(tip_lbl, 1)

        if self._is_pdf_backed:
            pdf_badge = QLabel("PDF vector source · 350 DPI re-render")
            pdf_badge.setStyleSheet(
                "QLabel { background-color: #1f3a52; color: #9cdcfe; border: 1px solid #3a6ea5; "
                "border-radius: 3px; padding: 2px 6px; font-size: 10px; font-weight: bold; }"
            )
            tip_layout.addWidget(pdf_badge)

        root.addWidget(tip_bar)

        # ── Interactive Canvas ──
        self._scene = QGraphicsScene(self)
        self._scene.selectionChanged.connect(self._update_status_and_buttons)
        self._view = _PanelCanvasView(self._scene, self._image_bounds, self)
        self._view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._view.box_drawn.connect(self._on_box_drawn)
        self._view.delete_requested.connect(self.remove_selected_boxes)
        root.addWidget(self._view, 1)

        # ── Footer: status, options, action buttons ──
        footer = QHBoxLayout()
        footer.setSpacing(10)

        self._status_label = QLabel("")
        self._status_label.setStyleSheet("color: #bdbdbd; font-size: 11px; font-weight: bold;")
        footer.addWidget(self._status_label)

        footer.addStretch()

        self._chk_exclude_parent = QCheckBox("Exclude original image from table & export")
        self._chk_exclude_parent.setChecked(self._allow_exclude_parent)
        self._chk_exclude_parent.setVisible(self._allow_exclude_parent)
        footer.addWidget(self._chk_exclude_parent)

        self._chk_analyze_now = QCheckBox("Analyze first panel now")
        self._chk_analyze_now.setChecked(True)
        footer.addWidget(self._chk_analyze_now)

        self._btn_cancel = QPushButton("Cancel")
        self._btn_cancel.clicked.connect(self.reject)
        footer.addWidget(self._btn_cancel)

        self._btn_extract = QPushButton("Extract Panels")
        self._btn_extract.setIcon(_load_dialog_icon("check-solid-full.svg"))
        self._btn_extract.setStyleSheet(
            "QPushButton { background-color: #2d5a27; color: white; border: 1px solid #3a7a32; "
            "border-radius: 4px; padding: 6px 14px; font-weight: bold; } "
            "QPushButton:hover { background-color: #3a7a32; } "
            "QPushButton:disabled { background-color: #333; color: #777; border-color: #444; }"
        )
        self._btn_extract.clicked.connect(self.accept)
        footer.addWidget(self._btn_extract)

        root.addLayout(footer)

    def _refresh_pixmap(self, *, fit: bool = False) -> None:
        pixmap = _bgr_to_qpixmap(self._current_bgr)
        if self._pixmap_item is None:
            self._pixmap_item = self._scene.addPixmap(pixmap)
            self._pixmap_item.setZValue(0.0)
        else:
            self._pixmap_item.setPixmap(pixmap)
        bounds = self._image_bounds()
        self._scene.setSceneRect(bounds)
        if fit:
            self._fit_view()

    def _fit_view(self) -> None:
        bounds = self._image_bounds()
        if not bounds.isEmpty():
            self._view.fitInView(bounds, Qt.AspectRatioMode.KeepAspectRatio)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._fit_view()

    def _renumber_boxes(self) -> None:
        for idx, item in enumerate(self._box_items, start=1):
            item.panel_number = idx
            item.update()

    def add_panel_box(
        self,
        xyxy: Sequence[float],
        *,
        chart_type: Optional[str] = None,
    ) -> Optional[PanelBoxItem]:
        """Add a panel crop rectangle in current (rotated) view pixel coordinates."""
        b = self._image_bounds()
        x1, y1, x2, y2 = [float(v) for v in xyxy[:4]]
        x1, x2 = max(0.0, min(x1, x2)), min(b.width(), max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(b.height(), max(y1, y2))
        if (x2 - x1) < PanelBoxItem.MIN_SIZE or (y2 - y1) < PanelBoxItem.MIN_SIZE:
            return None

        item = PanelBoxItem(
            QRectF(x1, y1, x2 - x1, y2 - y1),
            panel_number=len(self._box_items) + 1,
            chart_type=chart_type,
            bounds_getter=self._image_bounds,
            on_changed=self._update_status_and_buttons,
        )
        self._scene.addItem(item)
        self._box_items.append(item)
        self._renumber_boxes()
        self._update_status_and_buttons()
        return item

    def _on_box_drawn(self, rect: QRectF) -> None:
        item = self.add_panel_box((rect.left(), rect.top(), rect.right(), rect.bottom()))
        if item is not None:
            self._scene.clearSelection()
            item.setSelected(True)

    def add_full_image_box(self) -> None:
        b = self._image_bounds()
        item = self.add_panel_box((0.0, 0.0, b.width(), b.height()))
        if item is not None:
            self._scene.clearSelection()
            item.setSelected(True)

    def remove_selected_boxes(self) -> int:
        selected = [it for it in self._box_items if it.isSelected()]
        if not selected:
            return 0
        for it in selected:
            self._scene.removeItem(it)
            self._box_items.remove(it)
        self._renumber_boxes()
        self._update_status_and_buttons()
        return len(selected)

    def clear_boxes(self) -> None:
        for it in list(self._box_items):
            self._scene.removeItem(it)
        self._box_items.clear()
        self._update_status_and_buttons()

    def rotate_view(self, delta_deg: int) -> None:
        """Rotate the canvas image and all drawn panel boxes clockwise by ``delta_deg``."""
        step = normalize_rotation_deg(delta_deg)
        if step == 0:
            return
        old_h, old_w = self._current_bgr.shape[:2]
        saved_boxes = [(it.scene_xyxy(), it.chart_type) for it in self._box_items]

        self._view_rotation_deg = normalize_rotation_deg(self._view_rotation_deg + step)
        self._current_bgr = rotate_image_90(self._orig_bgr, self._view_rotation_deg)
        self._refresh_pixmap(fit=True)

        self.clear_boxes()
        for xyxy, ctype in saved_boxes:
            new_xyxy = rotate_bbox_90(xyxy, old_w, old_h, step)
            self.add_panel_box(new_xyxy, chart_type=ctype)
        self._update_status_and_buttons()

    def auto_detect_panels(self) -> int:
        """Run ``type_detect`` on the currently oriented image and populate panel boxes."""
        if self._model_manager is None:
            return 0
        proposals = detect_panels_in_image(self._current_bgr, self._model_manager)
        if not proposals:
            self._status_label.setText("Auto-detect found 0 panels — draw boxes manually.")
            return 0
        self.clear_boxes()
        for prop in proposals:
            self.add_panel_box(prop["xyxy"], chart_type=prop.get("chart_type"))
        self._update_status_and_buttons()
        return len(self._box_items)

    def get_crop_specs(self) -> List[PanelCropSpec]:
        """Return PanelCropSpec list in the current rotated-view coordinate space.

        If no boxes were drawn but the image was rotated, returns a single full-image spec
        so the user can apply a pure 90/180/270° rotation in one click.
        """
        if not self._box_items:
            if self._view_rotation_deg != 0:
                h, w = self._current_bgr.shape[:2]
                return [PanelCropSpec(xyxy=(0, 0, w, h), rotation_deg=0)]
            return []

        specs: List[PanelCropSpec] = []
        for idx, item in enumerate(self._box_items, start=1):
            specs.append(
                PanelCropSpec(
                    xyxy=item.scene_xyxy(),
                    rotation_deg=0,
                    label=f"Panel {idx}",
                    chart_type=item.chart_type,
                )
            )
        return specs

    def _update_status_and_buttons(self) -> None:
        n = len(self._box_items)
        n_sel = sum(1 for it in self._box_items if it.isSelected())
        rot_str = f" · Rotation: {self._view_rotation_deg}° CW" if self._view_rotation_deg else ""
        h, w = self._current_bgr.shape[:2]
        self._status_label.setText(f"{n} panel(s) selected ({w}×{h} px){rot_str}")

        self._btn_delete.setEnabled(n_sel > 0)
        self._btn_clear.setEnabled(n > 0)

        if n > 0:
            self._btn_extract.setEnabled(True)
            self._btn_extract.setText(f"Extract {n} Panel{'s' if n != 1 else ''}")
        elif self._view_rotation_deg != 0:
            self._btn_extract.setEnabled(True)
            self._btn_extract.setText("Apply Rotation (Full Image)")
        else:
            self._btn_extract.setEnabled(False)
            self._btn_extract.setText("Extract Panels")
