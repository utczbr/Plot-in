import os
import sys

# macOS: Apple vecLib/Accelerate can hit "Bus error: 10" when multithreaded BLAS
# runs inside Qt worker threads. Must be set before numpy is first imported.
if sys.platform == "darwin":
    for _var in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_var, "1")

# ---------------------------------------------------------------------------
# Pre-import onnxruntime early to bind cleanly to system C++ runtime DLLs.
try:
    import onnxruntime as _ort  # noqa: F401
except (ImportError, OSError):
    _ort = None  # type: ignore[assignment]

# If onnxruntime itself is missing or broken, we silently skip here and let
# the lazy import in model_manager.py surface the error later in the GUI.
# ---------------------------------------------------------------------------
try:
    import onnxruntime as _ort_preload  # noqa: F401  — imported for DLL side-effect only
except (ImportError, OSError):
    pass  # Will be handled with a GUI dialog by model_manager._ensure_ort()

import sys
from pathlib import Path
project_root = Path(__file__).resolve().parents[1]
src_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root / 'scripts'))
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
# Guarantee this file's own directory (src/) is importable so top-level
# packages that live there (core, ocr, calibration, pipelines, visual, ...)
# can always be imported as e.g. `from core.protocol_row_builder import ...`.
# Normally Python auto-adds the launched script's directory to sys.path[0],
# but that's not guaranteed in every invocation context (symlinked launchers,
# -m invocation, frozen builds, or worker/thread contexts that re-resolve
# sys.path), which previously caused intermittent
# "ModuleNotFoundError: No module named 'core.protocol_row_builder'" crashes.
if str(src_root) not in sys.path:
    sys.path.insert(0, str(src_root))
from shared.state_root import ensure_state_dirs, resolve_state_root

def _is_pyqt_missing_error(exc: ModuleNotFoundError) -> bool:
    missing_name = getattr(exc, "name", "") or ""
    return missing_name.startswith("PyQt6") or "PyQt6" in str(exc)


def _print_pyqt_missing_guidance() -> None:
    sys.stderr.write(
        "ERROR: PyQt6 is required to run the GUI.\n"
        "Install it in the active environment with:\n"
        "  python3 -m pip install PyQt6==6.6.1\n"
        "Then retry: python3 src/main_modern.py\n"
    )


try:
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
        QPushButton, QFileDialog, QMessageBox, QScrollArea, QFrame, QSlider, QTabWidget,
        QCheckBox, QSplitter, QProgressBar, QProgressDialog, QGridLayout, QGroupBox,
        QDialog, QSizePolicy, QComboBox, QTableWidget, QTableWidgetItem, QListView
    )
    from PyQt6.QtCore import (
        Qt, QEvent, QThread, QThreadPool, pyqtSignal, QTimer, PYQT_VERSION_STR, QSize,
        QModelIndex, QItemSelectionModel
    )
    from PyQt6.QtGui import (
        QPixmap,
        QImage,
        QKeyEvent,
        QKeySequence,
        QCloseEvent,
        QFont,
        QGuiApplication,
        QPixmapCache,
        QIcon,
        QPainter,
        QColor,
        QUndoStack,
        QUndoCommand,
    )
except ModuleNotFoundError as exc:
    if _is_pyqt_missing_error(exc) and __name__ == "__main__":
        _print_pyqt_missing_guidance()
        raise SystemExit(2)
    raise

import multiprocessing
import threading
import os
from PIL import Image
import numpy as np
import json
from pathlib import Path
import gc
import logging
from typing import Optional, Any, Dict, Iterable, List, Tuple
from core.app_context import ApplicationContext
from services.service_container import create_service_container

# Import from new modular structure
from core.install_profile import (
    apply_profile_environment,
    load_install_profile,
    merge_dicts,
)
from utils import sanitize_for_json

from visual.settings_dialog import SettingsDialog, save_settings_to_file, load_settings_from_file
from visual.data_tab_schema import build_data_tab_model, apply_data_tab_edits
from visual.qt_utils import safe_combo_populate

from core.export_manager import ExportManager, atomic_write_json
from core.label_overrides import (
    collect_label_overrides, mark_user_edit, match_by_overlap, sync_edit_to_copies,
    sync_edit_to_protocol_rows, sync_heatmap_axis_label,
)

PROTOCOL_COLUMNS = ExportManager.PROTOCOL_COLUMNS
READONLY_COLUMNS = frozenset({'source_file', 'page_index', 'chart_type', 'confidence'})

from visual.table_widget import MultiSelectTableWidget, TableEditCommand
from visual.result_normalizer import (
    _extract_calibration_r2,
    _normalize_result_payload_for_gui,
    _resolve_baseline_coord,
    partition_assets_by_confidence,
)
from visual.workers import (
    BatchAnalysisThread,
    ModernAnalysisThread,
    ResolveWorker,
    safely_stop_thread,
)
from visual.canvas_editor_controller import CanvasEditorMixin
from visual.file_list_controller import FileListCacheMixin
from visual.file_list_model import (
    FileListDelegate,
    FileListFilterProxyModel,
    FileListModel,
    FileListRoles,
    FileStateLoader,
)
from visual.navigation_bar import NavigationBar
from visual.review_session import ReviewSession, ProcessingState


class ModernChartAnalysisApp(CanvasEditorMixin, FileListCacheMixin, QMainWindow):
    _safely_stop_thread = staticmethod(safely_stop_thread)
    _det_scene: Optional[Any] = None
    _det_canvas_view: Optional[Any] = None
    _editor_state: Optional[Any] = None
    _editor_toolbar: Optional[Any] = None

    @property
    def current_analysis_result(self) -> Optional[Dict[str, Any]]:
        session = getattr(self, "session", None)
        if session is not None:
            return session.current_analysis_result
        return getattr(self, "_current_analysis_result", None)

    @current_analysis_result.setter
    def current_analysis_result(self, value: Optional[Dict[str, Any]]) -> None:
        session = getattr(self, "session", None)
        if session is not None:
            context = None
            if hasattr(self, "context") and getattr(self.context, "data_manager", None):
                try:
                    context = self.context.data_manager.get_context()
                except Exception:
                    context = None
            session.set_result(value, context=context)
        else:
            self._current_analysis_result = value

    @property
    def is_processing(self) -> bool:
        session = getattr(self, "session", None)
        if session is not None:
            return session.is_processing
        return getattr(self, "_is_processing", False)

    @is_processing.setter
    def is_processing(self, value: bool) -> None:
        session = getattr(self, "session", None)
        if session is not None:
            session.is_processing = bool(value)
        else:
            self._is_processing = bool(value)

    def __init__(self, context: Optional[ApplicationContext] = None):
        super().__init__()
        self.context = context or ApplicationContext.get_instance()
        self.session = ReviewSession(self)
        self.session.filters_changed.connect(self._apply_protocol_filters)
        self.session.dirty_changed.connect(self._on_session_dirty_changed)
        self.session.protocol_rows_changed.connect(lambda _rows: self._schedule_draft_autosave())
        self.session.processing_changed.connect(lambda _state: self._sync_navigation_bar())
        self.session.register_navigation_guard(self._check_unsaved_changes_guard)
        self._is_macos = sys.platform == "darwin"
        self._orphaned_threads = []
        
        self.extraction_thread = None
        self.base_path = Path(__file__).parent.resolve()
        self.project_root = self.base_path.parent
        self._state_root = resolve_state_root()
        self.install_profile = load_install_profile()
        apply_profile_environment(self.install_profile)
        self.profile_runtime = (
            self.install_profile.get("runtime", {})
            if isinstance(self.install_profile, dict)
            else {}
        )
        self.icons_path = self.base_path / "ui" / "rendering" / "icons"
        self._icon_cache: Dict[Tuple[str, str, int], QIcon] = {}

        self.advanced_settings = None
        self.advanced_settings_file = self._state_root / "config" / "advanced_settings.json"
        self.easyocr_reader = None  # Initialize as None, will be set during processing

        stylesheet = self._get_stylesheet()
        self.setStyleSheet(stylesheet)

        self.setWindowTitle("Plot-in")
        screen = QGuiApplication.primaryScreen()
        screen_size = screen.size()
        window_width = min(1400, int(screen_size.width() * 0.8))
        window_height = min(900, int(screen_size.height() * 0.8))
        self.resize(window_width, window_height)
        self.setMinimumSize(1000, 600)

        self.image_files = []
        self._resolved_assets = []
        self._pdf_render_temp_dir = None
        self._resolve_worker = None
        self.current_image_index = -1
        self.current_image_path = None
        self.original_pil_image = None
        self.current_analysis_result = None
        self.analysis_results_widgets = {}
        self.data_tab_bindings: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.data_row_overlay_map: Dict[int, Dict[str, Any]] = {}
        self.protocol_row_overlay_map: Dict[int, Dict[str, Any]] = {}
        self.data_tab_page_state: Dict[str, int] = {}
        self.data_tab_sort_state: Dict[str, Tuple[int, Qt.SortOrder]] = {}
        self.visibility_checks = {}
        self.zoom_level = 1.0
        self.highlighted_bbox = None

        # ── Canvas and Editor ──
        self._det_scene: Optional[Any] = None
        self._det_canvas_view: Optional[Any] = None
        self._editor_state: Optional[Any] = None
        self._editor_toolbar: Optional[Any] = None
        self.hover_widgets: Dict[str, Any] = {}
        self.base_image_with_detections: Optional[Any] = None
        self.analysis_thread: Optional[Any] = None
        self.batch_thread: Optional[Any] = None
        self.is_processing = False
        
        self.ocr_section_widgets = {}
        self.view_checkboxes_pool = {}

        self.ocr_loader_thread = None
        self.ocr_ready = False

        self.highlight_cache = {}
        self.current_pixmap = None
        self._benchmark_result_cache: Dict[str, str] = {}
        self._file_list_buttons: Dict[int, QPushButton] = {}
        self.file_list_model: Optional[FileListModel] = None
        self.file_list_proxy: Optional[FileListFilterProxyModel] = None
        self.file_list_view: Optional[QListView] = None
        self.file_list_delegate: Optional[FileListDelegate] = None
        self.queue_filter_combo: Optional[QComboBox] = None
        self._file_state_loader: Optional[FileStateLoader] = None
        
        self.colors = {
            "bar":         {"normal": (0, 120, 255),   "highlight": (30, 144, 255)},
            "slice":       {"normal": (255, 90, 90),   "highlight": (46, 204, 113)},
            "line":        {"normal": (255, 0, 0),     "highlight": (255, 99, 71)},
            "scatter":     {"normal": (0, 128, 0),     "highlight": (50, 205, 50)},
            "box":         {"normal": (128, 0, 128),   "highlight": (147, 112, 219)},
            "data_point":  {"normal": (255, 165, 60),   "highlight": (255, 195, 60)},
            "axis_title":  {"normal": (255, 165, 0), "highlight":   (255, 165, 0)},
            "chart_title": {"normal": (50, 50, 220),   "highlight": (100, 100, 255)},
            "legend":      {"normal": (210, 105, 30),  "highlight": (210, 180, 140)},
            "color_bar":   {"normal": (0, 160, 160),   "highlight": (0, 220, 220)},
            "color_bar_label": {"normal": (0, 200, 200), "highlight": (0, 255, 255)},
            "color_bar_title": {"normal": (200, 50, 200), "highlight": (255, 100, 255)},
            "cell":        {"normal": (100, 149, 237), "highlight": (135, 206, 250)},
            "axis_labels": {"normal": (255, 0, 255),   "highlight": (255, 105, 180)},
            "data_label":       {"normal": (200, 200, 80),  "highlight": (230, 230, 100)},
            "color_bar_region": {"normal": (0, 180, 180),  "highlight": (0, 240, 240)},
            "scale_label": {"normal": (255, 117, 24),  "highlight": (255, 140, 0)},
            "tick_label":  {"normal": (0, 255, 255),   "highlight": (0, 206, 209)},
            "other":       {"normal": (128, 128, 128), "highlight": (192, 192, 192)},
            "baseline":    {"normal": (240, 240, 240), "highlight": (240, 240, 240)},
        }

        self.highlight_timer = QTimer()
        self.highlight_timer.setSingleShot(True)
        self.highlight_timer.timeout.connect(self._apply_highlight)
        self.hover_clear_timer = QTimer()
        self.hover_clear_timer.setSingleShot(True)
        self.hover_clear_timer.timeout.connect(self._clear_hover_highlight)

        self._pending_highlight_bbox = None
        self._pending_highlight_class = None
        self._highlight_lock = threading.Lock()  # Lock for highlight state management
        # OLD locks removed - now using self.thread_safety

        self.sidebar_collapsed = False
        self._sidebar_saved_width = 280

        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.update_displayed_image)
        self.update_timer.setSingleShot(True)

        self._draft_timer = QTimer(self)
        self._draft_timer.setSingleShot(True)
        self._draft_timer.timeout.connect(self._perform_draft_autosave)

        self.file_list_frame = None
        self.nav_frame = None
        self.results_tab_widget = None
        self.status_bar = None
        self.progress_bar = None
        self.settings_btn = None
        self.settings_indicator = None

        self._is_cold_startup = True
        self._auto_select_first_image = False

        self._setup_ui()
        self.load_advanced_settings()
        try:
            self.load_config()
        finally:
            self._is_cold_startup = False

        # Configure OCR readiness state (PaddleOCR ONNX).
        self._configure_ocr_startup_state(self.advanced_settings)
        # self.load_heavy_models()

        if PYQT_VERSION_STR:
            parts = PYQT_VERSION_STR.split('.')
            if len(parts) >= 2:
                major, minor = int(parts[0]), int(parts[1])
                if major < 6 or (major == 6 and minor < 5):
                    QMessageBox.warning(self, "Old PyQt6 Version", 
                                        f"Your PyQt6 version is {PYQT_VERSION_STR}. Versions older than 6.5 may have memory leaks or bugs related to image display. Please consider upgrading.")

        self.setFocus()

    def get_icon(self, filename: str, color: str = "#d4d4d4", size: int = 16) -> QIcon:
        """Load and tint SVG icon from src/ui/rendering/icons."""
        cache_key = (filename, color, size)
        cached = self._icon_cache.get(cache_key)
        if cached is not None:
            return cached

        icon_path = self.icons_path / filename
        if not icon_path.exists():
            logging.warning("Icon file not found: %s", icon_path)
            return QIcon()

        base_icon = QIcon(str(icon_path))
        if not color:
            self._icon_cache[cache_key] = base_icon
            return base_icon

        # Render at device pixel ratio for sharp/correct icon placement on HiDPI displays.
        screen = self.screen() or QGuiApplication.primaryScreen()
        dpr = float(screen.devicePixelRatio()) if screen is not None else 1.0
        dpr = max(1.0, dpr)
        requested_size = max(1, int(round(size)))
        render_size = max(1, int(round(requested_size * dpr)))

        base_pixmap = base_icon.pixmap(QSize(render_size, render_size))
        if not base_pixmap.isNull():
            base_pixmap.setDevicePixelRatio(dpr)
        if base_pixmap.isNull():
            base_pixmap = QPixmap(str(icon_path))
        if base_pixmap.isNull():
            self._icon_cache[cache_key] = base_icon
            return base_icon

        tinted = QPixmap(base_pixmap.size())
        tinted.fill(Qt.GlobalColor.transparent)

        painter = QPainter(tinted)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawPixmap(0, 0, base_pixmap)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        painter.fillRect(tinted.rect(), QColor(color))
        painter.end()

        icon = QIcon(tinted)
        self._icon_cache[cache_key] = icon
        return icon

    def _scaled_ui_px(self, px: int) -> int:
        """Slightly upscale compact controls on macOS for visual parity."""
        if self._is_macos:
            return max(1, int(round(px * 1.15)))
        return max(1, int(round(px)))

    def _scaled_icon_px(self, px: int) -> int:
        """Scale glyphs a bit more than controls on macOS where they appear optically smaller."""
        if self._is_macos:
            return max(1, int(round(px * 1.35)))
        return max(1, int(round(px)))

    def _create_icon_button(
        self,
        icon_filename: str,
        tooltip: str,
        *,
        icon_color: str = "#d4d4d4",
        button_size: int = 26,
        icon_size: int = 14,
        accent: bool = False,
    ) -> QPushButton:
        button_px = self._scaled_ui_px(button_size)
        icon_px = self._scaled_icon_px(icon_size)

        button = QPushButton("")
        button.setToolTip(tooltip)
        button.setFixedSize(button_px, button_px)
        button.setIcon(self.get_icon(icon_filename, color=icon_color, size=icon_px))
        button.setIconSize(QSize(icon_px, icon_px))
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setProperty("iconOnly", True)
        if accent:
            button.setProperty("accent", True)
        return button

    def _create_path_row(
        self,
        label_text: str,
        line_edit: QLineEdit,
        browse_callback,
    ) -> QWidget:
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(4)

        label = QLabel(label_text.upper())
        label.setProperty("sectionHeader", True)
        container_layout.addWidget(label)

        row_layout = QHBoxLayout()
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(6)
        row_layout.addWidget(line_edit, 1)

        browse_btn = self._create_icon_button(
            "folder-open-solid-full.svg",
            f"Browse {label_text.lower()}",
            icon_color="#c5c5c5",
            button_size=26,
            icon_size=14,
        )
        browse_btn.clicked.connect(browse_callback)
        row_layout.addWidget(browse_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        container_layout.addLayout(row_layout)
        return container

    def _get_stylesheet(self):
        base_font_size = "11px" if self._is_macos else "10px"
        tab_padding = "8px 14px" if self._is_macos else "6px 10px"
        
        return (
            "QMainWindow { background-color: #1e1e1e; color: #d4d4d4; }"
            f"QWidget {{ background-color: #1e1e1e; color: #d4d4d4; font-family: 'Inter', 'SF Pro Text', 'Segoe UI', 'Helvetica Neue', sans-serif; font-size: {base_font_size}; }}"
            "QLabel { color: #d4d4d4; padding: 0px; }"
            f"QLabel[sectionHeader=\"true\"] {{ color: #9da1a6; font-size: {base_font_size}; font-weight: 700; letter-spacing: 0.8px; text-transform: uppercase; }}"
            "QPushButton { background-color: #2d2d2d; border: 1px solid #454545; border-radius: 3px; color: #d4d4d4; padding: 5px 10px; min-height: 22px; }"
            "QPushButton:hover { border-color: #5a5a5a; background-color: #343434; }"
            "QPushButton:pressed { background-color: #252526; }"
            "QPushButton:disabled { color: #6b6b6b; border-color: #3a3a3a; background-color: #252526; }"
            "QPushButton[iconOnly=\"true\"] { padding: 0px; background-color: #252526; border: 1px solid #3f3f3f; }"
            "QPushButton[iconOnly=\"true\"]:hover { border-color: #007acc; background-color: #2c2c2c; }"
            "QPushButton[iconOnly=\"true\"][accent=\"true\"] { background-color: #007acc; border-color: #007acc; }"
            "QPushButton[iconOnly=\"true\"][accent=\"true\"]:hover { background-color: #1685d1; border-color: #1685d1; }"
            "QLineEdit { background-color: #3c3c3c; border: 1px solid #3c3c3c; border-radius: 2px; color: #ffffff; padding: 5px 8px; }"
            "QLineEdit:focus { border: 1px solid #007acc; background-color: #333333; }"
            "QScrollArea { background-color: #252526; border: 1px solid #454545; }"
            "QScrollBar:vertical { background: #252526; width: 10px; margin: 0px; }"
            "QScrollBar::handle:vertical { background: #3c3c3c; min-height: 24px; border-radius: 4px; }"
            "QScrollBar::handle:vertical:hover { background: #4a4a4a; }"
            "QScrollBar:horizontal { background: #252526; height: 10px; margin: 0px; }"
            "QScrollBar::handle:horizontal { background: #3c3c3c; min-width: 24px; border-radius: 4px; }"
            "QScrollBar::add-line, QScrollBar::sub-line { width: 0px; height: 0px; }"
            "QTabWidget::pane { border: 1px solid #454545; background-color: #252526; top: -1px; }"
            f"QTabBar::tab {{ background-color: #2a2a2a; border: 1px solid #454545; padding: {tab_padding}; margin-right: 2px; color: #bfbfbf; }}"
            "QTabBar::tab:selected { color: #ffffff; border-color: #007acc; background-color: #1f1f1f; }"
            f"QCheckBox {{ color: #cfcfcf; spacing: 6px; font-size: {base_font_size}; }}"
            "QCheckBox::indicator { width: 13px; height: 13px; border: 1px solid #555555; border-radius: 2px; background-color: #2d2d2d; }"
            "QCheckBox::indicator:checked { background-color: #007acc; border-color: #007acc; }"
            "QSlider::groove:horizontal { border: 0px; height: 4px; background: #3c3c3c; border-radius: 2px; }"
            "QSlider::handle:horizontal { background: #007acc; border: 0px; width: 12px; margin: -4px 0; border-radius: 6px; }"
            "QProgressBar { border: 1px solid #454545; border-radius: 2px; background-color: #252526; text-align: center; color: #d4d4d4; }"
            "QProgressBar::chunk { background-color: #007acc; }"
            "QGroupBox { border: 1px solid #454545; margin-top: 10px; padding-top: 8px; color: #c5c5c5; font-weight: 600; background-color: #252526; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }"
            "QFrame#sidebarPanel { background-color: #252526; border-right: 1px solid #454545; }"
            "QSplitter::handle { background-color: #303030; }"
            "QSplitter::handle:horizontal { width: 2px; }"
            "QSplitter::handle:vertical { height: 2px; }"
        )

    def _create_title_bar(self):
        """Create a compact title bar with action icon."""
        titlebar = QFrame()
        titlebar.setObjectName("titleBar")
        titlebar_style = """
            QFrame#titleBar {
                background-color: #1e1e1e;
                border-bottom: 1px solid #454545;
            }
        """
        titlebar.setStyleSheet(titlebar_style)
        titlebar.setFixedHeight(35)

        title_layout = QHBoxLayout(titlebar)
        title_layout.setContentsMargins(10, 4, 10, 4)
        title_layout.setSpacing(8)

        app_title = QLabel("PLOT-IN")
        app_title.setProperty("sectionHeader", True)
        app_title.setStyleSheet(
            "QLabel { color: #e6e6e6; font-size: 11px; font-weight: 700; letter-spacing: 1.0px; }"
        )
        title_layout.addWidget(app_title)

        title_layout.addStretch()

        self.settings_indicator = QLabel("●")
        self.settings_indicator.setFixedSize(10, 10)
        self.settings_indicator.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.settings_indicator.setStyleSheet("QLabel { color: #6b6b6b; font-size: 9px; }")
        title_layout.addWidget(self.settings_indicator)

        self.settings_btn = self._create_icon_button(
            "gear-solid-full.svg",
            "Advanced settings",
            icon_color="#ffffff",
            button_size=24,
            icon_size=14,
            accent=False,
        )
        self.settings_btn.clicked.connect(self.open_settings_dialog)
        title_layout.addWidget(self.settings_btn)

        # Update indicators
        self.update_settings_indicator()
        self.update_settings_tooltip()

        return titlebar

    def load_advanced_settings(self):
        loaded_settings = load_settings_from_file(self.advanced_settings_file)
        if loaded_settings:
            if loaded_settings.get("ocr_engine") not in ("Paddle", "Paddle_docs"):
                loaded_settings["ocr_engine"] = "Paddle"
            profile_settings = {}
            if isinstance(self.install_profile, dict):
                profile_settings = self.install_profile.get("advanced_settings", {})
            if isinstance(profile_settings, dict) and profile_settings:
                loaded_settings = merge_dicts(loaded_settings, profile_settings)

            runtime_cfg = self.profile_runtime if isinstance(self.profile_runtime, dict) else {}
            ocr_backend = runtime_cfg.get("ocr_backend")
            if isinstance(ocr_backend, str) and ocr_backend.strip():
                loaded_settings["ocr_engine"] = ocr_backend.strip()
            runtime_languages = runtime_cfg.get("ocr_languages")
            if isinstance(runtime_languages, list) and runtime_languages:
                ocr_settings = loaded_settings.setdefault("ocr_settings", {})
                ocr_settings["languages"] = [str(lang).strip() for lang in runtime_languages if str(lang).strip()]

            self.advanced_settings = loaded_settings
            self.update_status("✅ Advanced settings loaded")
        else:
            dialog = SettingsDialog()
            default_settings = dialog.get_settings()
            profile_settings = {}
            if isinstance(self.install_profile, dict):
                profile_settings = self.install_profile.get("advanced_settings", {})
            if isinstance(profile_settings, dict) and profile_settings:
                default_settings = merge_dicts(default_settings, profile_settings)
            self.advanced_settings = default_settings
    
    def save_advanced_settings(self):
        if self.advanced_settings:
            if save_settings_to_file(self.advanced_settings, self.advanced_settings_file):
                self.update_status("✅ Advanced settings saved")
                return True
        return False

    def open_settings_dialog(self):
        dialog = SettingsDialog(self, self.advanced_settings)
        dialog.settings_changed.connect(self.on_settings_changed)
        if hasattr(dialog, "clear_cache_requested"):
            dialog.clear_cache_requested.connect(self._on_clear_cache_requested_from_settings)
        
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.advanced_settings = dialog.get_settings()
            self.save_advanced_settings()
            self.update_settings_tooltip()
            self.update_settings_indicator()
            self.apply_advanced_settings()

    def _on_clear_cache_requested_from_settings(self):
        if self.clear_cache():
            if hasattr(self, "status_bar") and self.status_bar is not None:
                self.status_bar.showMessage("Cache cleared")
    
    def on_settings_changed(self, new_settings):
        default_ocr = 'Paddle'
        old_ocr_engine = self.advanced_settings.get('ocr_engine', default_ocr) if self.advanced_settings else default_ocr
        new_ocr_engine = new_settings.get('ocr_engine', default_ocr)
        
        if old_ocr_engine != new_ocr_engine:
            self._configure_ocr_startup_state(new_settings)

        self.advanced_settings = new_settings
        self.update_settings_tooltip()
        self.update_settings_indicator()
        self.update_status("Settings updated. Some changes may require reprocessing an image.")

    def _configure_ocr_startup_state(self, settings):
        """Set OCR readiness state for PaddleOCR."""
        self.ocr_ready = True
        self.run_batch_btn.setEnabled(True)
        self.update_status("✅ OCR engine configured (Paddle mode).")

    def apply_advanced_settings(self):
        if not self.advanced_settings:
            return

        try:
            detection_thresh = self.advanced_settings.get('detection_thresholds', {}).get('bar_detection', 0.4)
            self.conf_slider.setValue(int(detection_thresh * 10))

            thresh_pct = self._get_low_confidence_threshold_percent() if hasattr(self, "_get_low_confidence_threshold_percent") else 60
            if hasattr(self, "low_conf_header_btn") and self.low_conf_header_btn is not None:
                arrow = "▾" if (hasattr(self, "low_conf_scroll") and self.low_conf_scroll.isVisible()) else "▸"
                count = getattr(self, '_low_conf_count', 0)
                self.low_conf_header_btn.setText(f"LOW CONFIDENCE (<{thresh_pct}%) [{count}] {arrow}")

            output_str = self.output_path_edit.text().strip() if hasattr(self, "output_path_edit") and self.output_path_edit else ""
            if hasattr(self, "_start_file_state_loader") and output_str:
                self._start_file_state_loader(output_str)

            self.update_status("Advanced settings applied.")
        except Exception as e:
            self.update_status(f"Error applying settings: {e}")

    def update_settings_tooltip(self, button=None):
        if button is None:
            button = self.settings_btn

        if button is None or not self.advanced_settings:
            return

        default_ocr = 'Paddle'
        ocr_engine = self.advanced_settings.get('ocr_engine', default_ocr)
        gpu_enabled = self.advanced_settings.get('ocr_settings', {}).get('use_gpu', False)
        doclayout_enabled = self.advanced_settings.get('use_doclayout_text', True)

        thresholds = self.advanced_settings.get('detection_thresholds', {})
        det_keys = [k for k in thresholds if k.endswith('_detection') and k != 'doclayout_detection']
        det_values = [thresholds[k] for k in det_keys]
        det_range = f"{min(det_values):.2f}\u2013{max(det_values):.2f}" if det_values else "0.40"
        doclayout_conf = thresholds.get('doclayout_detection', 0.3)

        tooltip = f"""Advanced Settings

OCR Engine: {ocr_engine.upper()}
GPU Enabled: {'Yes' if gpu_enabled else 'No'}
Detection Thresholds: {det_range}
DocLayout Text Detection: {'Enabled' if doclayout_enabled else 'Disabled'} (conf: {doclayout_conf:.2f})

Click to configure advanced options."""
        button.setToolTip(tooltip)

    def update_settings_indicator(self):
        if not hasattr(self, 'settings_indicator') or self.settings_indicator is None:
            return
        
        default_settings = SettingsDialog.get_default_settings()
        
        if self.advanced_settings and self.advanced_settings != default_settings:
            self.settings_indicator.setText("●")
            self.settings_indicator.setToolTip("Custom settings are active.")
            self.settings_indicator.setStyleSheet("QLabel { color: #4CAF50; }")
        else:
            self.settings_indicator.setText("●")
            self.settings_indicator.setToolTip("Default settings are active.")
            self.settings_indicator.setStyleSheet("QLabel { color: #888888; }")



    def _setup_ui(self):
        """Set up UI with proper spacing to prevent overlap."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Create title bar
        titlebar = self._create_title_bar()
        
        # Main layout
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Add title bar
        main_layout.addWidget(titlebar)
        
        # Content layout holds the collapsed-sidebar expand bar on the left edge
        # and the main horizontal splitter.
        content_layout = QHBoxLayout()
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)

        # Expand sidebar button: small vertical bar at the middle of the left edge
        restore_w = self._scaled_ui_px(16)
        restore_h = self._scaled_ui_px(56)
        restore_icon_px = self._scaled_icon_px(12)
        self.sidebar_restore_btn = QPushButton("")
        self.sidebar_restore_btn.setToolTip("Expand sidebar")
        self.sidebar_restore_btn.setFixedSize(restore_w, restore_h)
        restore_icon = self.get_icon(
            "circle-chevron-right-solid-full.svg",
            color="#d4d4d4",
            size=restore_icon_px,
        )
        if not restore_icon.isNull():
            self.sidebar_restore_btn.setIcon(restore_icon)
            self.sidebar_restore_btn.setIconSize(QSize(restore_icon_px, restore_icon_px))
        else:
            self.sidebar_restore_btn.setText("▸")
        self.sidebar_restore_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sidebar_restore_btn.setStyleSheet(
            "QPushButton {"
            "    background-color: #252526;"
            "    border: 1px solid #454545;"
            "    border-left: none;"
            "    border-top-left-radius: 0px;"
            "    border-bottom-left-radius: 0px;"
            "    border-top-right-radius: 6px;"
            "    border-bottom-right-radius: 6px;"
            "    padding: 0px;"
            "    color: #d4d4d4;"
            "}"
            "QPushButton:hover {"
            "    background-color: #343434;"
            "    border-color: #007acc;"
            "}"
            "QPushButton:pressed {"
            "    background-color: #1e1e1e;"
            "}"
        )
        self.sidebar_restore_btn.clicked.connect(self.toggle_sidebar)
        self.sidebar_restore_btn.setVisible(False)
        content_layout.addWidget(
            self.sidebar_restore_btn,
            0,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
        )

        # Main splitter
        self.main_splitter_widget = QSplitter(Qt.Orientation.Horizontal)
        content_layout.addWidget(self.main_splitter_widget, 1)
        main_layout.addLayout(content_layout, 1)
        
        central_widget.setLayout(main_layout)
        
        # === LEFT PANEL ===
        self.left_panel = QFrame()
        self.left_panel.setObjectName("sidebarPanel")
        # Use size policy instead of fixed width for better DPI scaling
        self.left_panel.setSizePolicy(
            QSizePolicy.Policy.Preferred,  # Horizontal - Preferred to allow expansion/contraction
            QSizePolicy.Policy.Expanding   # Vertical - Expand to fill available space
        )
        # Set minimum and maximum widths to maintain reasonable proportions
        self.left_panel.setMinimumWidth(240)
        self.left_panel.setMaximumWidth(320)
        
        left_layout = QVBoxLayout(self.left_panel)
        left_layout.setContentsMargins(10, 12, 10, 10)
        left_layout.setSpacing(10)

        sidebar_header_layout = QHBoxLayout()
        sidebar_header_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_header_layout.setSpacing(6)
        config_label = QLabel("SIDEBAR")
        config_label.setProperty("sectionHeader", True)
        sidebar_header_layout.addWidget(config_label)
        sidebar_header_layout.addStretch()
        self.sidebar_toggle_btn = self._create_icon_button(
            "circle-chevron-left-solid-full.svg",
            "Collapse sidebar",
            icon_color="#c5c5c5",
            button_size=22,
            icon_size=12,
        )
        self.sidebar_toggle_btn.clicked.connect(self.toggle_sidebar)
        sidebar_header_layout.addWidget(self.sidebar_toggle_btn)
        left_layout.addLayout(sidebar_header_layout)
        
        # Configuration scroll area
        self.config_scroll = QScrollArea()
        self.config_scroll.setWidgetResizable(True)
        self.config_scroll.setFixedHeight(285)
        self.config_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.config_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        # Setup config frame
        self._setup_config_frame()
        self.config_scroll.setWidget(self.config_frame)
        left_layout.addWidget(self.config_scroll)
        
        # File list label (duplicate collapse button removed)
        files_header_layout = QHBoxLayout()
        files_header_layout.setContentsMargins(0, 0, 0, 0)
        files_header_layout.setSpacing(6)
        file_list_label = QLabel("IMAGE FILES")
        file_list_label.setProperty("sectionHeader", True)
        files_header_layout.addWidget(file_list_label)
        files_header_layout.addStretch()
        left_layout.addLayout(files_header_layout)
        
        # Review queue selector (ADR-014 T-014.3, ADR-017 T-017.5)
        self.queue_filter_combo = QComboBox()
        self.queue_filter_combo.addItems(["All", "Needs Review", "Reviewed"])
        self.queue_filter_combo.setToolTip("Filter review queue: All, Needs Review, or Reviewed")
        self.queue_filter_combo.setStyleSheet(
            "QComboBox {"
            "    background-color: #252526;"
            "    color: #cccccc;"
            "    border: 1px solid #3c3c3c;"
            "    border-radius: 3px;"
            "    padding: 3px 6px;"
            "    font-size: 11px;"
            "}"
            "QComboBox::drop-down {"
            "    border: none;"
            "}"
            "QComboBox QAbstractItemView {"
            "    background-color: #1e1e1e;"
            "    color: #cccccc;"
            "    selection-background-color: #264f78;"
            "    selection-color: #ffffff;"
            "}"
        )
        left_layout.addWidget(self.queue_filter_combo)

        # Model/View File List (ADR-017 T-017.5b)
        self.file_list_model = FileListModel(self)
        self.file_list_proxy = FileListFilterProxyModel(self)
        self.file_list_proxy.setSourceModel(self.file_list_model)
        self.file_list_view = QListView()
        self.file_list_view.setModel(self.file_list_proxy)
        self.file_list_delegate = FileListDelegate(self.file_list_view, icon_getter=self.get_icon)
        self.file_list_view.setItemDelegate(self.file_list_delegate)
        self.file_list_view.setUniformItemSizes(True)
        self.file_list_view.setLayoutMode(QListView.LayoutMode.Batched)
        self.file_list_view.setBatchSize(100)
        self.file_list_view.setStyleSheet(
            "QListView {"
            "    background-color: #1e1e1e;"
            "    border: 1px solid #333333;"
            "    border-radius: 3px;"
            "    outline: none;"
            "}"
            "QListView::item {"
            "    padding: 2px;"
            "}"
        )

        self.queue_filter_combo.currentTextChanged.connect(self.file_list_proxy.set_filter_mode)
        self.file_list_view.selectionModel().currentChanged.connect(self._on_file_list_current_changed)
        left_layout.addWidget(self.file_list_view, stretch=1)

        # Legacy file list and low confidence widgets (kept instantiated for backwards compatibility)
        self.file_list_scroll = QScrollArea()
        self.file_list_scroll.setWidgetResizable(True)
        self.file_list_scroll.setVisible(False)
        self.file_list_frame = QWidget()
        self.file_list_layout = QVBoxLayout(self.file_list_frame)
        self.file_list_layout.setSpacing(1)
        self.file_list_scroll.setWidget(self.file_list_frame)

        self.low_conf_container = QWidget()
        self.low_conf_container.setVisible(False)
        low_conf_container_layout = QVBoxLayout(self.low_conf_container)
        low_conf_container_layout.setContentsMargins(0, 4, 0, 0)
        low_conf_container_layout.setSpacing(4)

        thresh_pct = self._get_low_confidence_threshold_percent() if hasattr(self, "_get_low_confidence_threshold_percent") else 60
        self.low_conf_header_btn = QPushButton(f"LOW CONFIDENCE (<{thresh_pct}%) [0] ▸")
        self.low_conf_header_btn.setProperty("sectionHeader", True)
        self.low_conf_header_btn.setFlat(True)
        self.low_conf_header_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.low_conf_header_btn.setStyleSheet(
            "QPushButton {"
            "    text-align: left;"
            "    padding: 6px 8px;"
            "    border: 1px solid #3c3c3c;"
            "    border-radius: 4px;"
            "    background-color: #252526;"
            "    font-weight: bold;"
            "    font-size: 9px;"
            "    color: #e5c07b;"
            "}"
            "QPushButton:hover {"
            "    background-color: #2d2d30;"
            "    border-color: #007acc;"
            "}"
        )
        self.low_conf_header_btn.clicked.connect(self.toggle_low_confidence_tab)
        low_conf_container_layout.addWidget(self.low_conf_header_btn)

        self.low_conf_scroll = QScrollArea()
        self.low_conf_scroll.setWidgetResizable(True)
        self.low_conf_scroll.setMaximumHeight(180)
        self.low_conf_scroll.setVisible(False)
        self.low_conf_frame = QWidget()
        self.low_conf_layout = QVBoxLayout(self.low_conf_frame)
        self.low_conf_layout.setSpacing(1)
        self.low_conf_layout.setContentsMargins(2, 2, 2, 2)
        self.low_conf_scroll.setWidget(self.low_conf_frame)
        low_conf_container_layout.addWidget(self.low_conf_scroll)

        self.main_splitter_widget.addWidget(self.left_panel)
        
        # === RIGHT PANEL ===
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 4, 4, 4)
        right_layout.setSpacing(4)

        right_header_layout = QHBoxLayout()
        right_header_layout.setContentsMargins(0, 0, 0, 0)
        right_header_layout.setSpacing(6)
        right_header_label = QLabel("CANVAS")
        right_header_label.setProperty("sectionHeader", True)
        right_header_layout.addWidget(right_header_label)
        right_header_layout.addStretch()

        self.split_panels_btn = QPushButton("Split / Rotate Panels")
        split_icon_px = self._scaled_icon_px(13)
        self.split_panels_btn.setIcon(
            self.get_icon("draw-polygon-solid-full.svg", color="#d4d4d4", size=split_icon_px)
        )
        self.split_panels_btn.setIconSize(QSize(split_icon_px, split_icon_px))
        self.split_panels_btn.setToolTip(
            "Crop multi-panel figures into separate charts or rotate a sideways image 90°"
        )
        self.split_panels_btn.setEnabled(False)
        self.split_panels_btn.setStyleSheet(
            "QPushButton { background-color: #2d2d30; color: #e0e0e0; border: 1px solid #454545; "
            "border-radius: 4px; padding: 3px 9px; font-size: 11px; } "
            "QPushButton:hover { background-color: #3e3e42; border-color: #007acc; } "
            "QPushButton:disabled { background-color: #252526; color: #666666; border-color: #333333; }"
        )
        self.split_panels_btn.clicked.connect(self.open_panel_splitter)
        right_header_layout.addWidget(self.split_panels_btn)
        right_layout.addLayout(right_header_layout)

        # Non-blocking multi-panel detection banner (shown when >1 chart panel is detected)
        self._dismissed_multipanel_paths = set()
        self.multipanel_banner = QFrame()
        self.multipanel_banner.setVisible(False)
        self.multipanel_banner.setStyleSheet(
            "QFrame { background-color: #33270f; border: 1px solid #FF9800; border-radius: 4px; }"
        )
        mp_layout = QHBoxLayout(self.multipanel_banner)
        mp_layout.setContentsMargins(8, 4, 8, 4)
        mp_layout.setSpacing(8)
        self.multipanel_banner_label = QLabel("Multiple charts detected — Split into separate panels?")
        self.multipanel_banner_label.setStyleSheet(
            "QLabel { color: #ffd68a; font-size: 11px; font-weight: bold; border: none; }"
        )
        mp_layout.addWidget(self.multipanel_banner_label, 1)

        self.multipanel_split_btn = QPushButton("Split / Rotate Panels")
        self.multipanel_split_btn.setStyleSheet(
            "QPushButton { background-color: #FF9800; color: #1e1e1e; border: none; "
            "border-radius: 3px; padding: 3px 10px; font-size: 11px; font-weight: bold; } "
            "QPushButton:hover { background-color: #FFB74D; }"
        )
        self.multipanel_split_btn.clicked.connect(self.open_panel_splitter)
        mp_layout.addWidget(self.multipanel_split_btn)

        self.multipanel_dismiss_btn = QPushButton("Dismiss")
        self.multipanel_dismiss_btn.setStyleSheet(
            "QPushButton { background-color: transparent; color: #d4d4d4; border: 1px solid #665230; "
            "border-radius: 3px; padding: 3px 8px; font-size: 10px; } "
            "QPushButton:hover { background-color: #4a3a18; }"
        )
        self.multipanel_dismiss_btn.clicked.connect(self._dismiss_multipanel_banner)
        mp_layout.addWidget(self.multipanel_dismiss_btn)
        right_layout.addWidget(self.multipanel_banner)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedHeight(20)  # Use fixed height to ensure readability on high-DPI displays
        right_layout.addWidget(self.progress_bar)

        self.vertical_splitter = QSplitter(Qt.Orientation.Vertical)
        right_layout.addWidget(self.vertical_splitter)

        # ── Canvas (QGraphicsView + DetectionScene) ──
        from visual.detection_scene import DetectionScene, DetectionCanvasView
        self._det_scene = DetectionScene()
        self._det_canvas_view = DetectionCanvasView(self._det_scene, self)
        self._det_canvas_view.setMinimumSize(200, 200)
        self._det_canvas_view.bbox_clicked.connect(self._on_scene_bbox_clicked)
        self._det_scene.item_edited.connect(self._on_scene_item_edited)
        self._det_scene.item_deleted.connect(self._on_scene_item_deleted)
        self._det_scene.item_class_changed.connect(self._on_scene_item_class_changed)
        self._det_scene.item_created.connect(self._on_scene_item_created)
        self._det_scene.keypoint_moved.connect(self._on_scene_keypoint_moved)
        self._det_scene.keypoint_created.connect(self._on_scene_keypoint_created)
        self._det_scene.keypoint_deleted.connect(self._on_scene_keypoint_deleted)
        self._det_scene.slice_created.connect(self._on_scene_slice_created)
        self._det_scene.box_selected.connect(self._on_scene_box_selected)
        self._det_canvas_view.status_message.connect(self._on_canvas_status_message)
        self._det_canvas_view.mode_exit_requested.connect(self._on_canvas_mode_exit)
        
        self.display_frame = self._det_canvas_view
        self.image_label = None
        self.vertical_splitter.addWidget(self._det_canvas_view)

        self.bottom_container = QWidget()
        self.bottom_container.setMinimumHeight(200)
        self.bottom_container_layout = QVBoxLayout(self.bottom_container)
        self.bottom_container_layout.setContentsMargins(0, 0, 0, 0)
        self.vertical_splitter.addWidget(self.bottom_container)

        self._setup_results_ui_once()
        self.results_tab_widget.setVisible(False)

        self.nav_frame = NavigationBar(
            self,
            icon_loader=self.get_icon,
            scale_fn=self._scaled_icon_px,
        )
        self.nav_bar = self.nav_frame
        self.nav_frame.prev_requested.connect(self.prev_image)
        self.nav_frame.next_requested.connect(self.next_image)
        self.nav_frame.save_requested.connect(self._save_analysis_results)
        self.nav_frame.save_and_next_requested.connect(self.save_and_next)
        self.bottom_container_layout.addWidget(self.nav_frame)
        self._sync_navigation_bar()

        # Calculate initial sizes based on available space for dynamic layout
        available_height = right_panel.height() - 40  # Account for margins
        if available_height > 0:
            top_height = int(available_height * 0.6)  # 60% for top
            bottom_height = available_height - top_height
            self.vertical_splitter.setSizes([top_height, bottom_height])
        else:
            self.vertical_splitter.setSizes([400, 300])  # Fallback to original values
            
        self.vertical_splitter.setCollapsible(0, False)
        self.vertical_splitter.setCollapsible(1, False)

        self.main_splitter_widget.addWidget(right_panel)
        # Calculate main splitter sizes based on actual available width
        available_width = central_widget.width() - 40  # Account for margins
        if available_width > 0:
            left_width = min(350, int(available_width * 0.25))  # Max 350px, usually 25%
            right_width = available_width - left_width
            self.main_splitter_widget.setSizes([left_width, right_width])
        else:
            self.main_splitter_widget.setSizes([320, 1080])  # Fallback to original values

        self.status_bar = self.statusBar()
        self.status_bar.showMessage("Ready")

    def toggle_sidebar(self):
        self._set_sidebar_collapsed(not self.sidebar_collapsed)

    def _set_sidebar_collapsed(self, collapsed: bool):
        if not hasattr(self, "main_splitter_widget") or self.main_splitter_widget is None:
            return
        if collapsed == self.sidebar_collapsed:
            return

        sizes = self.main_splitter_widget.sizes()
        total_width = sum(sizes) if sizes else max(self.width(), 1)

        if collapsed:
            current_width = self.left_panel.width()
            if current_width > 32:
                self._sidebar_saved_width = current_width
            self.left_panel.setVisible(False)
            self.sidebar_collapsed = True
            if hasattr(self, "sidebar_toggle_btn"):
                self.sidebar_toggle_btn.setIcon(
                    self.get_icon("circle-chevron-right-solid-full.svg", "#c5c5c5", self._scaled_icon_px(12))
                )
            if hasattr(self, "sidebar_restore_btn"):
                self.sidebar_restore_btn.setVisible(True)
            self.main_splitter_widget.setSizes([0, max(total_width, 1)])
        else:
            self.left_panel.setVisible(True)
            restore_width = int(np.clip(self._sidebar_saved_width, 220, 380))
            right_width = max(total_width - restore_width, 1)
            self.main_splitter_widget.setSizes([restore_width, right_width])
            self.sidebar_collapsed = False
            if hasattr(self, "sidebar_toggle_btn"):
                self.sidebar_toggle_btn.setIcon(
                    self.get_icon("circle-chevron-left-solid-full.svg", "#c5c5c5", self._scaled_icon_px(12))
                )
            if hasattr(self, "sidebar_restore_btn"):
                self.sidebar_restore_btn.setVisible(False)

    def _setup_config_frame(self):
        """Build a compact sidebar-style configuration panel."""
        self.config_frame = QWidget()
        config_layout = QVBoxLayout(self.config_frame)
        config_layout.setSpacing(10)
        config_layout.setContentsMargins(8, 8, 8, 8)

        self.input_path_edit = QLineEdit("")
        self.input_path_edit.setPlaceholderText("Input folder or file")
        input_row = self._create_path_row(
            "Input",
            self.input_path_edit,
            lambda: self.browse_input(self.input_path_edit, self.handle_input_path_change),
        )
        config_layout.addWidget(input_row)

        self.output_path_edit = QLineEdit("")
        self.output_path_edit.setPlaceholderText("Output folder")
        output_row = self._create_path_row(
            "Output",
            self.output_path_edit,
            lambda: self.browse_directory(self.output_path_edit),
        )
        config_layout.addWidget(output_row)

        default_models_dir = self._default_models_dir()
        self.models_dir_edit = QLineEdit(default_models_dir)
        self.models_dir_edit.setPlaceholderText("Models directory")
        models_row = self._create_path_row(
            "Models",
            self.models_dir_edit,
            lambda: self.browse_directory(self.models_dir_edit),
        )
        config_layout.addWidget(models_row)

        self.conf_label = QLabel("CONFIDENCE: 0.40")
        self.conf_label.setProperty("sectionHeader", True)
        config_layout.addWidget(self.conf_label)
        
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setMinimum(1)
        self.conf_slider.setMaximum(9)
        self.conf_slider.setValue(4)
        self.conf_slider.valueChanged.connect(self.update_slider_label)
        self.conf_slider.setVisible(False)
        self.conf_label.setVisible(False)

        self.chart_type_label = QLabel("CHART TYPE")
        self.chart_type_label.setProperty("sectionHeader", True)
        config_layout.addWidget(self.chart_type_label)

        self.chart_type_combo = QComboBox()
        self.chart_type_combo.addItems([
            "Auto (Classifier)", "bar", "line", "scatter", "box", "pie", "heatmap", "area", "histogram"
        ])
        config_layout.addWidget(self.chart_type_combo)

        self.run_batch_btn = QPushButton("Run Batch Analysis")
        run_batch_icon_px = self._scaled_icon_px(14)
        self.run_batch_btn.setIcon(self.get_icon("bullseye-solid-full.svg", color="#ffffff", size=run_batch_icon_px))
        self.run_batch_btn.setIconSize(QSize(run_batch_icon_px, run_batch_icon_px))
        self.run_batch_btn.clicked.connect(self.start_batch_analysis_thread)
        run_batch_style = (
            "QPushButton {"
            "    background-color: #007acc;"
            "    border: 1px solid #007acc;"
            "    color: #ffffff;"
            "    font-size: 10px;"
            "    font-weight: 600;"
            "    padding: 6px 10px;"
            "    border-radius: 4px;"
            "}"
            "QPushButton:hover {"
            "    background-color: #0098ff;"
            "    border-color: #0098ff;"
            "}"
            "QPushButton:disabled {"
            "    background-color: #3a3d41;"
            "    border-color: #3a3d41;"
            "    color: #858585;"
            "}"
        )
        self.run_batch_btn.setStyleSheet(run_batch_style)
        config_layout.addWidget(self.run_batch_btn)
        config_layout.addStretch()

    def _setup_results_ui_once(self):
        self.results_tab_widget = QTabWidget()
        self.results_tab_widget.setTabPosition(QTabWidget.TabPosition.North)
        self.results_tab_widget.setMinimumHeight(200)
        self.bottom_container_layout.addWidget(self.results_tab_widget)

        # OCR sections are merged into the Data tab (no separate OCR tab)
        self._create_data_tab()
        self._create_view_tab()
        self._create_protocol_tab()

    def _create_ocr_section(self, title, section_key):
        group = QGroupBox(title)
        layout = QVBoxLayout(group)
        layout.setSpacing(4)
        layout.setContentsMargins(8, 12, 8, 8)
        
        self.ocr_section_widgets[section_key] = {
            'group': group,
            'layout': layout,
            'widgets': []
        }
        
        return group

    def _create_data_tab(self):
        data_tab = QWidget()
        data_layout = QVBoxLayout(data_tab)
        data_layout.setContentsMargins(4, 4, 4, 4)

        data_scroll = QScrollArea()
        data_scroll.setWidgetResizable(True)
        # Alias for backward-compat with _on_scene_bbox_clicked scroll targeting
        self.ocr_scroll_area = data_scroll

        self.data_content_widget = QWidget()
        self.data_content_layout = QVBoxLayout(self.data_content_widget)
        self.data_content_layout.setSpacing(8)
        self.data_content_layout.setContentsMargins(8, 8, 8, 8)

        # === OCR Sections (merged from former OCR tab) ===
        self.ocr_sections = {}
        section_order = [
            ("chart_title", "Chart Title"),
            ("axis_title", "Axis Titles"),
            # Cartesian charts: axis labels are split into tick / scale labels.
            # "scale_label_2" only appears for 3-axis (dual value axis) charts.
            ("tick_label", "Tick Labels"),
            ("scale_label", "Scale Labels"),
            ("scale_label_2", "Scale Labels (Axis 2)"),
            # Heatmaps: row labels (beside the grid) and column labels (above/below it).
            ("row_label", "Row Labels"),
            ("col_label", "Column Labels"),
            # Non-Cartesian charts (pie, heatmap, ...) keep the merged section.
            ("axis_labels", "Axis Labels"),
            ("legend", "Legend"),
            ("data_label", "Data Labels"),
            ("color_bar_label", "Color Bar Labels"),
            ("color_bar_title", "Color Bar Titles"),
            ("other", "Other Text"),
            ("layout_text", "Layout Text (DocLayout)")
        ]

        for section_key, section_title in section_order:
            section_group = self._create_ocr_section(section_title, section_key)
            self.ocr_sections[section_key] = section_group
            self.data_content_layout.addWidget(section_group)
            section_group.setVisible(False)

        # === Scale & Actions ===
        scale_group = QGroupBox("Scale & Actions")
        scale_layout = QVBoxLayout(scale_group)

        self.scale_info_frame = QFrame()
        scale_info_layout = QHBoxLayout(self.scale_info_frame)
        scale_info_layout.setContentsMargins(4, 4, 4, 4)

        self.scale_r2_label = QLabel("R²: N/A")
        self.scale_r2_label.setStyleSheet("QLabel { font-weight: bold; font-size: 11px; }")
        scale_info_layout.addWidget(self.scale_r2_label)

        self.recal_btn = QPushButton("Recalibrate")
        recal_icon_px = self._scaled_icon_px(14)
        self.recal_btn.setIcon(self.get_icon("repeat-solid-full.svg", color="#c5c5c5", size=recal_icon_px))
        self.recal_btn.setIconSize(QSize(recal_icon_px, recal_icon_px))
        self.recal_btn.clicked.connect(self.recalibrate_scale)
        self.recal_btn.setMaximumWidth(140)
        self.recal_btn.setStyleSheet(
            "QPushButton { background-color: #FF9800; color: #1e1e1e; font-size: 10px; padding: 4px 8px; max-height: 28px; } "
            "QPushButton:hover { background-color: #FFB74D; color: #1e1e1e; } "
            "QPushButton:disabled { background-color: #5a5a5a; color: #9a9a9a; }"
        )
        scale_info_layout.addWidget(self.recal_btn)
        scale_info_layout.addStretch()
        scale_layout.addWidget(self.scale_info_frame)

        self.data_summary_label = QLabel("Chart: - | Rows: 0")
        self.data_summary_label.setStyleSheet("QLabel { color: #bdbdbd; font-size: 10px; }")
        scale_layout.addWidget(self.data_summary_label)
        self.data_content_layout.addWidget(scale_group)

        self.data_pagination_frame = QFrame()
        data_pagination_layout = QHBoxLayout(self.data_pagination_frame)
        data_pagination_layout.setContentsMargins(4, 2, 4, 2)
        data_pagination_layout.setSpacing(6)
        self.data_prev_btn = QPushButton("Previous")
        self.data_prev_btn.setMaximumWidth(90)
        self.data_prev_btn.clicked.connect(self._go_to_prev_data_page)
        self.data_next_btn = QPushButton("Next")
        self.data_next_btn.setMaximumWidth(90)
        self.data_next_btn.clicked.connect(self._go_to_next_data_page)
        self.data_page_label = QLabel("Page 1 / 1")
        self.data_page_label.setStyleSheet("QLabel { color: #bdbdbd; font-size: 10px; }")
        data_pagination_layout.addWidget(self.data_prev_btn)
        data_pagination_layout.addWidget(self.data_next_btn)
        data_pagination_layout.addWidget(self.data_page_label)
        data_pagination_layout.addStretch()
        self.data_pagination_frame.setVisible(False)
        self.data_content_layout.addWidget(self.data_pagination_frame)

        self.data_group = QGroupBox("Detected Data")
        data_group_layout = QVBoxLayout(self.data_group)
        data_group_layout.setContentsMargins(4, 8, 4, 6)
        data_group_layout.setSpacing(4)

        self.data_table = MultiSelectTableWidget()
        self.data_table.setAlternatingRowColors(False)
        self.data_table.setMouseTracking(True)
        # Ensure at least ~10 rows are visible without needing to resize
        self.data_table.setMinimumHeight(260)
        self.data_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.data_table.cellEntered.connect(self._on_data_table_cell_entered)
        self.data_table.cellChanged.connect(self._on_data_cell_changed)
        self.data_table.viewport().installEventFilter(self)
        header = self.data_table.horizontalHeader()
        if header is not None:
            header.setSortIndicatorShown(True)
            header.setStretchLastSection(True)
            header.sortIndicatorChanged.connect(self._on_data_sort_changed)
        data_group_layout.addWidget(self.data_table)
        self.data_content_layout.addWidget(self.data_group)

        self.data_content_layout.addStretch()
        data_scroll.setWidget(self.data_content_widget)
        data_layout.addWidget(data_scroll)

        self.results_tab_widget.addTab(data_tab, "Data")

    def _create_view_tab(self):
        view_tab = QWidget()
        view_layout = QVBoxLayout(view_tab)
        view_layout.setContentsMargins(4, 4, 4, 4)

        # ── Editor toolbar (Phase 2) ──
        from visual.editor_toolbar import EditorToolbar
        from visual.detection_editor_state import EditorStateManager

        self._editor_state = EditorStateManager(self)
        if hasattr(self._editor_state, "_undo_stack"):
            self._editor_state._undo_stack.cleanChanged.connect(
                lambda is_clean: (
                    self.session.set_source_dirty("boxes", not is_clean),
                    self._schedule_draft_autosave() if not is_clean else None,
                )
                if getattr(self, "session", None) else None
            )
        self._editor_toolbar = EditorToolbar(self, scale_fn=self._scaled_ui_px)
        view_layout.addWidget(self._editor_toolbar)

        # Connect toolbar → canvas mode
        self._editor_toolbar.mode_changed.connect(self._on_editor_mode_changed)
        self._editor_toolbar.undo_requested.connect(self._on_editor_undo)
        self._editor_toolbar.redo_requested.connect(self._on_editor_redo)
        self._editor_toolbar.apply_requested.connect(self._on_editor_apply)
        self._editor_toolbar.reset_requested.connect(self._on_editor_reset)
        self._editor_toolbar.create_class_changed.connect(self._on_editor_class_dropdown_changed)
        self._editor_toolbar.chart_type_changed.connect(self._on_toolbar_chart_type_changed)

        # Connect editor state → toolbar status
        self._editor_state.edit_count_changed.connect(self._on_editor_count_changed)

        view_scroll = QScrollArea()
        view_scroll.setWidgetResizable(True)
        
        self.view_content_widget = QWidget()
        self.view_content_layout = QGridLayout(self.view_content_widget)
        self.view_content_layout.setSpacing(6)
        self.view_content_layout.setContentsMargins(8, 8, 8, 8)

        view_scroll.setWidget(self.view_content_widget)
        view_layout.addWidget(view_scroll)

        self.results_tab_widget.addTab(view_tab, "Edit")

    def _create_protocol_tab(self):
        proto_tab = QWidget()
        proto_layout = QVBoxLayout(proto_tab)
        proto_layout.setContentsMargins(4, 4, 4, 4)

        # --- filter bar ---
        filter_frame = QFrame()
        filter_layout = QHBoxLayout(filter_frame)
        filter_layout.setContentsMargins(4, 2, 4, 2)

        filter_layout.addWidget(QLabel("Legend:"))
        self.proto_outcome_combo = QComboBox()
        safe_combo_populate(self.proto_outcome_combo, ["All"])
        self.proto_outcome_combo.currentIndexChanged.connect(self._on_proto_outcome_filter_changed)
        filter_layout.addWidget(self.proto_outcome_combo)

        filter_layout.addWidget(QLabel("Tick label:"))
        self.proto_group_combo = QComboBox()
        safe_combo_populate(self.proto_group_combo, ["All"])
        self.proto_group_combo.currentIndexChanged.connect(self._on_proto_group_filter_changed)
        filter_layout.addWidget(self.proto_group_combo)

        filter_layout.addWidget(QLabel("Status:"))
        self.proto_status_combo = QComboBox()
        safe_combo_populate(self.proto_status_combo, ["All", "auto", "corrected", "reviewed"])
        self.proto_status_combo.currentIndexChanged.connect(self._on_proto_status_filter_changed)
        filter_layout.addWidget(self.proto_status_combo)

        self.proto_load_ctx_btn = QPushButton("Load Context...")
        self.proto_load_ctx_btn.clicked.connect(self._load_context_file)
        filter_layout.addWidget(self.proto_load_ctx_btn)

        filter_layout.addStretch()
        proto_layout.addWidget(filter_frame)

        # --- table ---
        self.protocol_table = MultiSelectTableWidget()
        self.protocol_table.setWordWrap(False)
        self.protocol_table.setColumnCount(len(PROTOCOL_COLUMNS))
        self.protocol_table.setHorizontalHeaderLabels(PROTOCOL_COLUMNS)
        self.protocol_table.setAlternatingRowColors(False)
        self.protocol_table.setMouseTracking(True)
        self.protocol_table.cellEntered.connect(self._on_protocol_table_cell_entered)
        self.protocol_table.viewport().installEventFilter(self)
        self.protocol_table.horizontalHeader().setStretchLastSection(True)
        self.protocol_table.cellChanged.connect(self._on_protocol_cell_changed)
        if getattr(self, "session", None) is not None:
            self.protocol_table.set_undo_stack(self.session.undo_stack, external_batch_handler=True)
        self.protocol_table.batch_changes_requested.connect(self._on_protocol_batch_changes_requested)
        if hasattr(self.protocol_table, "paste_completed"):
            self.protocol_table.paste_completed.connect(self._on_protocol_paste_completed)
        proto_layout.addWidget(self.protocol_table)

        # --- two-button export & accumulated table action bar ---
        action_frame = QFrame()
        action_layout = QHBoxLayout(action_frame)
        action_layout.setContentsMargins(0, 2, 0, 2)
        action_layout.setSpacing(6)

        self.add_to_table_btn = QPushButton("Add to table")
        self.add_to_table_btn.setToolTip("Add or update this image's rows in accumulated_protocol.csv")
        self.add_to_table_btn.clicked.connect(self._add_or_update_in_accumulated_table)
        action_layout.addWidget(self.add_to_table_btn)

        self.review_and_add_btn = QPushButton("Mark Reviewed && Add")
        self.review_and_add_btn.setToolTip("Mark image as reviewed, add/update in accumulated table, and advance to next")
        self.review_and_add_btn.clicked.connect(self._mark_reviewed_and_add_to_table)
        action_layout.addWidget(self.review_and_add_btn)

        self.add_all_reviewed_btn = QPushButton("Add All Reviewed")
        self.add_all_reviewed_btn.setToolTip("Batch-add all reviewed images in the output directory to accumulated_protocol.csv")
        self.add_all_reviewed_btn.clicked.connect(self._add_all_reviewed_to_table)
        action_layout.addWidget(self.add_all_reviewed_btn)

        action_layout.addStretch()

        self.export_image_csv_btn = QPushButton("Export this image")
        self.export_image_csv_btn.setToolTip("Export only this image's Results table to a standalone CSV file")
        self.export_image_csv_btn.clicked.connect(self._export_protocol_csv)
        action_layout.addWidget(self.export_image_csv_btn)

        proto_layout.addWidget(action_frame)

        self.results_tab_widget.addTab(proto_tab, "Results")

    def _on_proto_outcome_filter_changed(self):
        text = self.proto_outcome_combo.currentText() if hasattr(self, 'proto_outcome_combo') else "All"
        session = getattr(self, 'session', None)
        if session is not None:
            session.set_filter("outcome", text)
        else:
            self._apply_protocol_filters()

    def _on_proto_group_filter_changed(self):
        text = self.proto_group_combo.currentText() if hasattr(self, 'proto_group_combo') else "All"
        session = getattr(self, 'session', None)
        if session is not None:
            session.set_filter("group", text)
        else:
            self._apply_protocol_filters()

    def _on_proto_status_filter_changed(self):
        text = self.proto_status_combo.currentText() if hasattr(self, 'proto_status_combo') else "All"
        session = getattr(self, 'session', None)
        if session is not None:
            session.set_filter("status", text)
        else:
            self._apply_protocol_filters()

    def _on_session_dirty_changed(self, is_dirty: bool) -> None:
        if is_dirty:
            self._schedule_draft_autosave()
        else:
            if hasattr(self, "_draft_timer") and self._draft_timer is not None:
                self._draft_timer.stop()

    def _get_autosave_config(self) -> Tuple[bool, int]:
        """Return (enabled, interval_ms) from advanced_settings."""
        settings = getattr(self, "advanced_settings", None)
        if isinstance(settings, dict):
            rev = settings.get("review_settings", {})
            if isinstance(rev, dict):
                enabled = bool(rev.get("autosave_draft", True))
                interval = int(rev.get("autosave_interval_ms", 2000))
                return enabled, max(50, interval)
        return True, 2000

    def _schedule_draft_autosave(self) -> None:
        """Start or restart the debounced draft autosave timer if dirty."""
        session = getattr(self, "session", None)
        if session is None or not getattr(session, "is_dirty", False):
            return
        enabled, interval_ms = self._get_autosave_config()
        if not enabled:
            return
        timer = getattr(self, "_draft_timer", None)
        if timer is not None:
            timer.start(interval_ms)

    def _perform_draft_autosave(self) -> bool:
        """Timer callback: flush widgets without UI refresh and write compact draft."""
        session = getattr(self, "session", None)
        if session is None or not getattr(session, "is_dirty", False):
            return False
        if not self.current_analysis_result or not getattr(self, "current_image_path", None):
            return False

        output_dir = (
            self.output_path_edit.text().strip()
            if hasattr(self, "output_path_edit") and self.output_path_edit is not None
            else ""
        )
        if not output_dir:
            return False

        try:
            from datetime import datetime, timezone
            from visual.draft_store import get_draft_path, write_draft

            self._flush_widgets_to_result(refresh_ui=False)

            stem = getattr(self, "_unique_stems", {}).get(
                self.current_image_path, Path(self.current_image_path).stem
            )
            draft_path = get_draft_path(output_dir, stem)

            lightweight_result = {
                k: v for k, v in self.current_analysis_result.items() if k != "detections"
            }

            editor_detections: List[Dict[str, Any]] = []
            if getattr(self, "_det_scene", None) is not None and hasattr(
                self._det_scene, "export_detections"
            ):
                try:
                    exported = self._det_scene.export_detections()
                    if isinstance(exported, dict):
                        for cls_name, items in exported.items():
                            if isinstance(items, list):
                                for item in items:
                                    if isinstance(item, dict):
                                        entry = dict(item)
                                        entry.setdefault("class_name", cls_name)
                                        entry.pop("mask", None)
                                        editor_detections.append(entry)
                    elif isinstance(exported, list):
                        for item in exported:
                            if isinstance(item, dict):
                                entry = dict(item)
                                entry.pop("mask", None)
                                editor_detections.append(entry)
                except Exception as ex:
                    logging.debug("Failed to export scene detections for draft: %s", ex)

            payload = {
                "schema_version": "1.0",
                "image_file": os.path.basename(str(self.current_image_path)),
                "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "result": sanitize_for_json(lightweight_result),
                "editor_detections": sanitize_for_json(editor_detections),
            }
            return write_draft(draft_path, payload)
        except Exception as exc:
            logging.warning("Draft autosave failed: %s", exc)
            return False

    def _load_result_dict(
        self,
        result_dict: Dict[str, Any],
        editor_detections: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Load a normalized or restored result dictionary into the session and UI."""
        if isinstance(result_dict, dict) and isinstance(result_dict.get("protocol_rows"), list):
            from core.protocol_row_builder import ensure_row_uids
            ensure_row_uids(result_dict["protocol_rows"])

        self.current_analysis_result = self._normalize_result_for_gui(result_dict)
        if isinstance(result_dict.get("protocol_rows"), list):
            session = getattr(self, "session", None)
            if session is not None:
                session.set_protocol_rows(result_dict["protocol_rows"])
            else:
                self.current_analysis_result["protocol_rows"] = result_dict["protocol_rows"]

        self._update_ui_with_results()
        self.update_displayed_image()

        if editor_detections and getattr(self, "_det_scene", None) is not None:
            grouped: Dict[str, List[Dict[str, Any]]] = {}
            for det in editor_detections:
                if isinstance(det, dict):
                    cls_name = str(det.get("class_name") or det.get("label") or "bar")
                    grouped.setdefault(cls_name, []).append(det)
            if grouped and hasattr(self._det_scene, "set_detections"):
                colors = getattr(self, "colors", None)
                self._det_scene.set_detections(grouped, colors)

    def _maybe_restore_draft(
        self,
        image_path: str,
        json_path: Optional[str] = None,
        base_result: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Check for a newer draft on image load and prompt Restore / Discard.

        Returns:
            bool: True if draft was restored into UI, False otherwise.
        """
        output_dir = (
            self.output_path_edit.text().strip()
            if hasattr(self, "output_path_edit") and self.output_path_edit is not None
            else ""
        )
        if not output_dir or not image_path:
            return False

        from visual.draft_store import delete_draft, get_draft_path, is_draft_newer, read_draft

        stem = getattr(self, "_unique_stems", {}).get(image_path, Path(image_path).stem)
        draft_path = get_draft_path(output_dir, stem)
        candidate_json = Path(json_path) if json_path else (Path(output_dir) / f"{stem}_analysis.json")

        if not is_draft_newer(draft_path, candidate_json):
            return False

        draft_payload = read_draft(draft_path)
        if not draft_payload:
            delete_draft(draft_path)
            return False

        saved_at = draft_payload.get("saved_at", "an earlier session")
        reply = QMessageBox.question(
            self,
            "Restore Unsaved Changes",
            f"Restore unsaved changes from {saved_at}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            delete_draft(draft_path)
            return False

        draft_result = dict(draft_payload.get("result") or {})
        detections = None
        if isinstance(base_result, dict) and "detections" in base_result:
            detections = base_result["detections"]
        elif candidate_json.is_file():
            try:
                with open(candidate_json, "r", encoding="utf-8") as f:
                    disk_data = json.load(f)
                if isinstance(disk_data, dict):
                    detections = disk_data.get("detections")
            except Exception as exc:
                logging.warning("Could not read detections from %s: %s", candidate_json, exc)

        draft_result["detections"] = detections if isinstance(detections, dict) else {}
        editor_detections = draft_payload.get("editor_detections", [])

        self._load_result_dict(draft_result, editor_detections=editor_detections)
        self._setup_navigation_controls()
        if self._editor_toolbar:
            self._editor_toolbar.setEnabled(True)

        session = getattr(self, "session", None)
        if session is not None:
            session.set_source_dirty("results_table", True)
            if editor_detections:
                session.set_source_dirty("boxes", True)
        self.update_status(f"♻️ Restored draft from {saved_at}")
        return True

    def _on_protocol_value_rejected(self, row: int, col: int, text_or_msg: str, reason: str = "") -> None:
        msg = reason or text_or_msg
        if hasattr(self, "protocol_table") and self.protocol_table is not None:
            item = self.protocol_table.item(row, col)
            if item is not None:
                item.setToolTip(msg)
        if hasattr(self, "statusBar") and self.statusBar():
            self.statusBar().showMessage(f"Invalid input: {msg}", 4000)

    def _on_protocol_paste_completed(self, success_count: int, rejected_count: int, details: list) -> None:
        if not (hasattr(self, "statusBar") and self.statusBar()):
            return
        total = success_count + rejected_count
        if rejected_count > 0 and details:
            r, c, _bad_text, _err = details[0]
            header_item = self.protocol_table.horizontalHeaderItem(c) if hasattr(self, "protocol_table") else None
            col_label = header_item.text() if header_item else str(c)
            self.statusBar().showMessage(
                f"Pasted {success_count} of {total} cells; {rejected_count} rejected (row {r + 1}, '{col_label}')",
                4000,
            )
        elif success_count > 0:
            self.statusBar().showMessage(f"Pasted {success_count} cells", 3000)

    def update_status(self, msg):
        self.status_bar.showMessage(msg)

    def _set_image_placeholder(self, message: str):
        if self._det_scene:
            self._det_scene.clear()

    # ── New canvas: scene ↔ table click sync ──
    def _on_scene_bbox_clicked(self, class_name: str, xyxy: list):
        """Handle click-to-highlight from the DetectionScene."""
        self.highlighted_bbox = xyxy
        self._pending_highlight_class = class_name
        
        # 1. Sync with OCR text widgets
        if hasattr(self, 'analysis_results_widgets'):
            for widget_info in self.analysis_results_widgets.values():
                item = widget_info.get("original_item", {})
                if tuple(item.get("xyxy", [])) == tuple(xyxy):
                    entry = widget_info.get("entry")
                    if entry:
                        entry.setFocus()
                        entry.selectAll()
                        # Ensure visibility by letting the scroll area know
                        parent_widget = entry.parentWidget()
                        if parent_widget:
                            self.ocr_scroll_area.ensureWidgetVisible(parent_widget)
                        break

        def _is_bbox_match(b1, b2, tol=1.5):
            if not b1 or not b2 or len(b1) != 4 or len(b2) != 4:
                return False
            try:
                return all(abs(float(x) - float(y)) <= tol for x, y in zip(b1, b2))
            except (ValueError, TypeError):
                return False

        # 2. Sync with Data table
        if hasattr(self, 'data_row_overlay_map') and hasattr(self, 'data_table'):
            for row, overlay in self.data_row_overlay_map.items():
                if isinstance(overlay, dict) and _is_bbox_match(overlay.get("bbox"), xyxy):
                    self.data_table.selectRow(row)
                    item = self.data_table.item(row, 0)
                    if item:
                        self.data_table.scrollToItem(item)
                    break

        # 3. Sync with Protocol (Results) table
        if hasattr(self, 'protocol_row_overlay_map') and hasattr(self, 'protocol_table'):
            for row, overlay in self.protocol_row_overlay_map.items():
                if isinstance(overlay, dict) and _is_bbox_match(overlay.get("bbox"), xyxy):
                    self.protocol_table.selectRow(row)
                    item = self.protocol_table.item(row, 0)
                    if item:
                        self.protocol_table.scrollToItem(item)
                    break

    def _update_scene_display(self, highlight_bbox=None, highlight_class=None):
        """
        Update the new DetectionScene canvas with the current analysis result.

        This replaces the entire create_image_with_highlight + PIL resize +
        numpy conversion pipeline for the new canvas. Items are placed at
        original-pixel coordinates — zero scaling math.
        """
        if not self._det_scene:
            return

        # 1. Load the base image if we have one
        if self.original_pil_image is not None:
            # Convert PIL Image → QPixmap via numpy → QImage
            import numpy as np
            from PyQt6.QtGui import QImage, QPixmap
            # IMPORTANT: QImage's raw-buffer constructor does NOT copy or take
            # ownership of the pixel data — it just wraps the pointer. Passing
            # a throwaway `np_array.copy().data` (nothing keeps that temporary
            # array alive) leaves QImage holding a dangling pointer once the
            # temporary gets garbage-collected, which crashes the process
            # (observed as random hard crashes/aborts when loading some
            # images, notably certain JPEGs, because timing made the GC race
            # more likely to lose). Keep a named reference to the buffer and
            # force Qt to deep-copy the pixel data via .copy() before that
            # local reference can be dropped.
            np_array = np.ascontiguousarray(np.array(self.original_pil_image))
            h, w = np_array.shape[:2]
            if np_array.ndim == 2:
                q_image = QImage(np_array.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
            else:
                bytes_per_line = 3 * w
                q_image = QImage(np_array.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
            pixmap = QPixmap.fromImage(q_image)
            self._det_scene.load_image(pixmap)
        elif hasattr(self, 'current_image_path') and self.current_image_path:
            self._det_scene.load_image_from_path(str(self.current_image_path))
        else:
            return

        # 2. Populate detection items
        if self.current_analysis_result and 'detections' in self.current_analysis_result:
            detections = self.current_analysis_result['detections']

            # Pass in the color palette from self.colors if available
            colors = None
            if hasattr(self, 'colors') and self.colors:
                colors = self.colors

            self._det_scene.set_detections(detections, colors)
            
            # Draw grid lines for heatmaps if grid centers exist in metadata
            metadata = self.current_analysis_result.get('metadata', {})
            row_centers = metadata.get('row_centers')
            col_centers = metadata.get('col_centers')
            cell_detections = detections.get('cell', [])
            if hasattr(self._det_scene, 'set_grid_lines'):
                self._det_scene.set_grid_lines(row_centers, col_centers, cell_detections)

            # Pass calibration down to detection scene
            if 'calibration' in self.current_analysis_result:
                if hasattr(self._det_scene, 'set_calibration'):
                    self._det_scene.set_calibration(self.current_analysis_result['calibration'])

            # 3. Apply current visibility state from checkboxes
            for class_name, checkbox in self.visibility_checks.items():
                visible = checkbox.isChecked() if hasattr(checkbox, 'isChecked') else True
                self._det_scene.set_class_visible(class_name, visible)

        # 4. Baselines — read the scalar already resolved by normalization.
        # current_analysis_result['baselines'] is a list from the pipeline;
        # _normalize_result_payload_for_gui converts it to 'baseline_coord' (float).
        # The old isinstance(…, dict) check was always False for normal pipeline output.
        if self.current_analysis_result:
            baseline_coord = self.current_analysis_result.get('baseline_coord')
            if baseline_coord is None:
                # Legacy fallback: scale_info may carry the coordinate
                baseline_coord = self.current_analysis_result.get(
                    'scale_info', {}
                ).get('baseline_y_coord')
            if isinstance(baseline_coord, (int, float)):
                orientation_str = str(
                    self.current_analysis_result.get('orientation', 'vertical')
                ).lower()
                # A vertical chart has a horizontal baseline line (y-axis zero)
                scene_orientation = (
                    'horizontal' if orientation_str == 'vertical' else 'vertical'
                )
                self._det_scene.set_baseline(float(baseline_coord), scene_orientation)

        # 5. Highlight
        if highlight_bbox:
            self._det_scene.highlight_item_by_bbox(highlight_bbox, highlight_class)
        else:
            self._det_scene.clear_highlight()

        # 6. Fit to view on first display
        if self._det_canvas_view and not hasattr(self, '_scene_first_fit_done'):
            self._det_canvas_view.fit_to_view()
            self._scene_first_fit_done = True

    def _compute_fit_zoom(self, image_size: Tuple[int, int]) -> float:
        width, height = image_size
        if width <= 0 or height <= 0:
            return 1.0
        viewport = self.display_frame.viewport()
        if viewport.width() < 50 or viewport.height() < 50:
            return 1.0
        avail_w = max(1, viewport.width() - 24)
        avail_h = max(1, viewport.height() - 24)
        fit_zoom = min(avail_w / width, avail_h / height)
        return float(np.clip(fit_zoom, 0.1, 1.0))

    def cleanup_resources(self):
        if hasattr(self, "highlight_timer"):
            self.highlight_timer.stop()
        if hasattr(self, "hover_clear_timer"):
            self.hover_clear_timer.stop()
        if hasattr(self, "update_timer"):
            self.update_timer.stop()
        if hasattr(self, "_draft_timer") and self._draft_timer is not None:
            self._draft_timer.stop()

        if self.analysis_thread:
            safely_stop_thread(self.analysis_thread, timeout_ms=3000, force_terminate=True)
            self.analysis_thread = None
            
        if self.batch_thread:
            safely_stop_thread(self.batch_thread, timeout_ms=3000, force_terminate=True)
            self.batch_thread = None

        resolve_worker = getattr(self, "_resolve_worker", None)
        if resolve_worker:
            safely_stop_thread(resolve_worker, timeout_ms=3000, force_terminate=True)
            self._resolve_worker = None

        recal_worker = getattr(self, "_recalibration_thread", None)
        if recal_worker:
            safely_stop_thread(recal_worker, timeout_ms=3000, force_terminate=True)
            self._recalibration_thread = None

        for thread in getattr(self, '_orphaned_threads', []):
            safely_stop_thread(thread, timeout_ms=1000, force_terminate=True)
        if hasattr(self, '_orphaned_threads'):
            self._orphaned_threads.clear()

        loaders = list(getattr(self, "_active_loaders", ()))
        current_loader = getattr(self, "_file_state_loader", None)
        if current_loader is not None and current_loader not in loaders:
            loaders.append(current_loader)
        for loader in loaders:
            try:
                loader.cancel()
            except Exception:
                pass
            signals = getattr(loader, "signals", None)
            if signals is not None:
                for sig_name in ("state_ready", "finished"):
                    sig = getattr(signals, sig_name, None)
                    if sig is not None:
                        try:
                            sig.disconnect()
                        except (TypeError, RuntimeError, AttributeError):
                            pass
        self._file_state_loader = None
        if hasattr(self, "_active_loaders"):
            self._active_loaders.clear()
        try:
            QThreadPool.globalInstance().waitForDone(2000)
        except Exception:
            pass

        if self.original_pil_image:
            self._close_pil_image_safely(self.original_pil_image)
            self.original_pil_image = None
            
        if self.base_image_with_detections:
            self._close_pil_image_safely(self.base_image_with_detections)
            self.base_image_with_detections = None
            
        if hasattr(self, 'image_label') and self.image_label:
            self.image_label.clear()
            
        self.current_analysis_result = None
        self.analysis_results_widgets.clear()

        # Clear all caches
        QPixmapCache.clear()
        
        # Clear the highlight cache
        for img in self.highlight_cache.values():
            if img:
                self._close_pil_image_safely(img)
        self.highlight_cache.clear()
        
        gc.collect()

    def _discard_current_draft(self) -> None:
        """Safely delete any autosaved draft for the current image."""
        try:
            if hasattr(self, "_draft_timer") and self._draft_timer is not None:
                self._draft_timer.stop()
            from visual.draft_store import delete_draft, get_draft_path
            output_dir = self.output_path_edit.text().strip() if hasattr(self, "output_path_edit") else ""
            if output_dir and getattr(self, "current_image_path", None):
                stem = getattr(self, "_unique_stems", {}).get(
                    self.current_image_path, Path(self.current_image_path).stem
                )
                draft_path = get_draft_path(output_dir, stem)
                delete_draft(draft_path)
        except Exception as exc:
            logging.warning("Error deleting draft: %s", exc)

    def _check_unsaved_changes_guard(self, target_index: Optional[int] = None) -> bool:
        """Prompt user if there are unsaved edits before destructive transitions.

        Returns:
            bool: True if safe to proceed (clean, or user saved/discarded),
                  False if aborted (user cancelled or save failed).
        """
        session = getattr(self, "session", None)
        if session is None or not getattr(session, "is_dirty", False):
            return True

        if target_index is not None and target_index == getattr(self, "current_image_index", None):
            return True

        dirty_sources = getattr(session, "dirty_sources", set())

        # Case A: Box edits are dirty (unapplied bboxes require Apply to re-extract)
        if "boxes" in dirty_sources:
            reply = QMessageBox.question(
                self,
                "Unsaved Box Edits",
                "You have unapplied box edits. To save them, click Cancel and press Apply (re-extract) on the canvas editor. Discard box edits and continue?",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if reply == QMessageBox.StandardButton.Discard:
                if self._editor_state:
                    self._editor_state.clear()
                self._discard_current_draft()
                session.mark_clean()
                return True
            return False

        # Case B: Table / OCR text edits only
        reply = QMessageBox.question(
            self,
            "Unsaved Changes",
            "You have unsaved changes. Save before continuing?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if reply == QMessageBox.StandardButton.Save:
            if not self._save_analysis_results():
                return False  # Save failed: keep user on current image
            self._discard_current_draft()
            session.mark_clean()
            return True
        elif reply == QMessageBox.StandardButton.Discard:
            self._discard_current_draft()
            session.mark_clean()
            return True
        return False

    def closeEvent(self, event: QCloseEvent):
        session = getattr(self, "session", None)
        can_proceed = (
            session.request_navigation(None)
            if session is not None
            else self._check_unsaved_changes_guard()
        )
        if not can_proceed:
            event.ignore()
            return
        self.cleanup_resources()
        self.save_config()
        self.save_advanced_settings()
        # Clean up temp PDF render directory
        if self._pdf_render_temp_dir and Path(self._pdf_render_temp_dir).exists():
            import shutil
            shutil.rmtree(self._pdf_render_temp_dir, ignore_errors=True)
        super().closeEvent(event)

    def browse_input(self, line_edit_widget, on_path_set=None):
        session = getattr(self, "session", None)
        can_proceed = (
            session.request_navigation(None)
            if session is not None
            else self._check_unsaved_changes_guard()
        )
        if not can_proceed:
            return
        super().browse_input(line_edit_widget, on_path_set)

    def start_batch_analysis_thread(self):
        session = getattr(self, "session", None)
        can_proceed = (
            session.request_navigation(None)
            if session is not None
            else self._check_unsaved_changes_guard()
        )
        if not can_proceed:
            return
        super().start_batch_analysis_thread()

    @staticmethod
    def _is_error_result(result: Any) -> bool:
        return isinstance(result, dict) and isinstance(result.get("error"), str)

    @staticmethod
    def _format_analysis_error_message(message: str) -> str:
        lower_msg = message.lower()
        if "unsupported model ir version" in lower_msg:
            return (
                "Model compatibility error:\n"
                f"{message}\n\n"
                "Your ONNX models require a newer onnxruntime build.\n"
                "Update dependencies and restart the application."
            )
        if "model loading failed" in lower_msg:
            return (
                "Model loading failed:\n"
                f"{message}\n\n"
                "Check model files and onnxruntime compatibility."
            )
        return message

    @staticmethod
    def _close_pil_image_safely(image_obj):
        """
        Close only file-backed PIL images.
        In-memory images created by copy()/resize() do not hold file handles and should
        not be explicitly closed to avoid PIL debug noise.
        """
        if image_obj is None:
            return
        if getattr(image_obj, "fp", None) is not None:
            try:
                image_obj.close()
            except Exception:
                logging.debug("Failed to close file-backed PIL image", exc_info=True)

    def _normalize_result_for_gui(self, result: Dict[str, Any]) -> Dict[str, Any]:
        image_size = self.original_pil_image.size if self.original_pil_image is not None else None
        return _normalize_result_payload_for_gui(result, image_size=image_size)

    def load_image_by_index(self, index):
        """Load image with proper concurrency control."""
        if index == getattr(self, "current_image_index", None):
            return

        batch_thread = getattr(self, "batch_thread", None)
        is_batch_running = (
            bool(batch_thread.isRunning())
            if isinstance(batch_thread, QThread)
            else False
        )
        if (getattr(self, "is_processing", False) is True) or is_batch_running:
            QMessageBox.information(self, "Processing", "Please wait for current analysis to complete.")
            return

        session = getattr(self, "session", None)
        can_proceed = (
            session.request_navigation(index)
            if session is not None
            else self._check_unsaved_changes_guard(index)
        )
        if not can_proceed:
            if hasattr(self, "current_image_index") and self.current_image_index >= 0:
                self.highlight_selected_file(self.current_image_index)
            return
        
        # Cancel any running threads
        if self.analysis_thread:
            if getattr(self.analysis_thread, 'isRunning', lambda: False)():
                safely_stop_thread(self.analysis_thread, timeout_ms=3000, force_terminate=True)
            self.analysis_thread = None
        
        # Stop all timers
        if hasattr(self, 'highlight_timer'):
            self.highlight_timer.stop()
        if hasattr(self, 'hover_clear_timer'):
            self.hover_clear_timer.stop()
        if hasattr(self, 'update_timer'):
            self.update_timer.stop()
        if hasattr(self, '_draft_timer') and self._draft_timer is not None:
            self._draft_timer.stop()
        
        # Clear image label FIRST to release pixmap reference
        if hasattr(self, 'image_label'):
            self._set_image_placeholder("Loading image...")
        
        # Force Qt event processing (skipped under pytest to avoid C++ event loop teardown aborts)
        import os
        if "PYTEST_CURRENT_TEST" not in os.environ:
            from PyQt6.QtWidgets import QApplication
            app = QApplication.instance()
            if app is not None:
                try:
                    app.processEvents()
                except Exception:
                    pass
        
        # NOW safe to cleanup resources
        self.cleanup_image_resources()
        
        # Update index and load
        self.current_image_index = index
        if getattr(self, "session", None) is not None:
            self.session.image_index = index
            self.session.image_path = self.image_files[index]
        self._sync_navigation_bar()
        self.update_status(f"📷 Loading {os.path.basename(self.image_files[index])}...")
        self.highlight_selected_file(index)

        # Short-circuit: if a cached JSON result exists, load it directly.
        image_path = self.image_files[index]
        if hasattr(self, "split_panels_btn") and self.split_panels_btn is not None:
            self.split_panels_btn.setEnabled(bool(image_path))
        if hasattr(self, "multipanel_banner") and self.multipanel_banner is not None:
            self.multipanel_banner.setVisible(False)
        cached_json = self._benchmark_result_cache.get(image_path)
        if not cached_json and hasattr(self, "output_path_edit") and self.output_path_edit:
            out_dir = self.output_path_edit.text().strip()
            if out_dir:
                stem = self._get_unique_stem(image_path)
                candidate = Path(out_dir) / f"{stem}_analysis.json"
                if candidate.is_file():
                    cached_json = str(candidate)
                    self._benchmark_result_cache[image_path] = cached_json
        if cached_json and Path(cached_json).exists():
            self._load_result_from_cache(image_path, cached_json)
        else:
            self.load_image_for_assisted_analysis()

    def cleanup_image_resources(self):
        # Close all cached PIL images
        if hasattr(self, 'highlight_cache'):
            for img in list(self.highlight_cache.values()):
                if img and img != self.base_image_with_detections:
                    try:
                        self._close_pil_image_safely(img)
                    except:
                        pass
            self.highlight_cache.clear()

        # Clear pixmap cache and force Qt cleanup
        if hasattr(self, 'pixmap_cache'):
            try:
                # NEW: SmartPixmapCache handles cleanup automatically
                self.pixmap_cache.clear()
            except Exception as e:
                print(f"Error clearing pixmap cache: {e}")
        
        # Clear current pixmap reference
        if hasattr(self, 'current_pixmap'):
            self.current_pixmap = None
        
        # Clear the image label to release any displayed pixmap
        if hasattr(self, 'image_label') and self.image_label:
            self.image_label.clear()
            self.image_label.setPixmap(QPixmap())  # Set empty pixmap
            self.image_label.setMinimumSize(200, 200)
            self.image_label.setMaximumSize(16777215, 16777215)
            self.image_label.resize(200, 200)
        
        if self.original_pil_image:
            self._close_pil_image_safely(self.original_pil_image)
            self.original_pil_image = None
            
        if self.base_image_with_detections:
            self._close_pil_image_safely(self.base_image_with_detections)
            self.base_image_with_detections = None
            
        # Force Qt event processing (skipped under pytest to avoid C++ event loop teardown aborts)
        import os
        if "PYTEST_CURRENT_TEST" not in os.environ:
            from PyQt6.QtWidgets import QApplication
            app = QApplication.instance()
            if app is not None:
                try:
                    app.processEvents()
                except Exception:
                    pass
        
        gc.collect()

    def has_icon(self, filename: str) -> bool:
        """Check whether an SVG icon exists in src/ui/rendering/icons (ADR-014 T-014.7)."""
        icon_path = Path(__file__).parent / "ui" / "rendering" / "icons" / filename
        return icon_path.is_file()

    def _on_file_list_current_changed(self, current: QModelIndex, previous: QModelIndex) -> None:
        """Handle selection change in the model/view file list (ADR-017 T-017.5)."""
        if not current.isValid():
            return
        if not hasattr(self, "file_list_proxy") or self.file_list_proxy is None:
            return
        source_index = self.file_list_proxy.mapToSource(current)
        if not source_index.isValid():
            return
        target_row = source_index.row()
        if target_row == getattr(self, "current_image_index", None):
            return
        self.load_image_by_index(target_row)

    def highlight_selected_file(self, selected_index: int) -> None:
        # Legacy button styling (for backwards compatibility with tests)
        if hasattr(self, "_file_list_buttons") and isinstance(self._file_list_buttons, dict) and self._file_list_buttons:
            prev = getattr(self, "_previous_selected_index", None)
            to_update = {selected_index} if prev is None or prev not in self._file_list_buttons else {prev, selected_index}
            self._previous_selected_index = selected_index
            for i in to_update:
                btn = self._file_list_buttons.get(i)
                if not isinstance(btn, QPushButton):
                    continue
                is_sel = (i == selected_index)
                is_low = getattr(btn, "_is_low_conf", False)
                bg = ("#5a4520" if is_low else "#264f78") if is_sel else ("#1e1910" if is_low else "transparent")
                color = "white" if is_sel else ("#e5c07b" if is_low else "#d4d4d4")
                border = f"2px solid {color}" if is_sel else f"1px solid {'#5a4520' if is_low else '#454545'}"
                btn.setStyleSheet(
                    f"QPushButton {{ text-align: left; padding: 4px 8px; border: {border}; "
                    f"border-radius: 3px; margin: 1px; font-size: 9px; color: {color}; "
                    f"background-color: {bg}; font-weight: {'bold' if is_sel else 'normal'}; }}"
                )
        else:
            self._previous_selected_index = selected_index

        # Sync QListView selection
        if (
            hasattr(self, "file_list_view")
            and self.file_list_view is not None
            and hasattr(self, "file_list_model")
            and self.file_list_model is not None
            and hasattr(self, "file_list_proxy")
            and self.file_list_proxy is not None
        ):
            src_index = self.file_list_model.index(selected_index, 0)
            if src_index.isValid():
                proxy_index = self.file_list_proxy.mapFromSource(src_index)
                sel_model = self.file_list_view.selectionModel()
                if sel_model is not None:
                    if proxy_index.isValid():
                        if sel_model.currentIndex() != proxy_index:
                            from PyQt6.QtCore import QItemSelectionModel
                            sel_model.blockSignals(True)
                            sel_model.setCurrentIndex(
                                proxy_index,
                                QItemSelectionModel.SelectionFlag.ClearAndSelect,
                            )
                            sel_model.blockSignals(False)
                            self.file_list_view.scrollTo(proxy_index)
                    else:
                        sel_model.blockSignals(True)
                        sel_model.clearSelection()
                        sel_model.blockSignals(False)

    def _clear_display(self):
        self.cleanup_image_resources()
        self._set_image_placeholder("Image will be displayed here")
        self.hover_widgets.clear()
        self.highlighted_bbox = None
        self.zoom_level = 1.0
        self.display_frame.horizontalScrollBar().setValue(0)
        self.display_frame.verticalScrollBar().setValue(0)

        # Belt-and-suspenders: clear the undo stack immediately so stale
        # C++ item references in old undo commands can never be invoked.
        if self._editor_state:
            self._editor_state.clear()
        if self._editor_toolbar:
            self._editor_toolbar.update_undo_state(
                can_undo=False, can_redo=False, is_dirty=False)

        session = getattr(self, 'session', None)
        if session is not None:
            session.mark_clean()

        if hasattr(self, 'results_tab_widget'):
            self.results_tab_widget.setVisible(False)
        if hasattr(self, 'multipanel_banner') and self.multipanel_banner is not None:
            self.multipanel_banner.setVisible(False)


    def load_image_for_assisted_analysis(self):
        self._clear_display()
        if not self.validate_paths():
            self.update_status("❌ Cannot load image. Check paths")
            return

        self.current_image_path = self.image_files[self.current_image_index]
        
        try:
            with Image.open(self.current_image_path) as source_image:
                if source_image.mode != 'RGB':
                    self.original_pil_image = source_image.convert('RGB')
                else:
                    self.original_pil_image = source_image.copy()
            self.zoom_level = self._compute_fit_zoom(self.original_pil_image.size)
        except Exception as e:
            self.update_status(f"❌ Error loading image: {str(e)}")
            QMessageBox.critical(self, "Image Error", f"Failed to load image:\n{str(e)}")
            return

        self.is_processing = True
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Processing: %p%")
        self.update_status(f"🔄 Processing {os.path.basename(self.current_image_path)}...")
        
        if self.analysis_thread:
            if getattr(self.analysis_thread, 'isRunning', lambda: False)():
                safely_stop_thread(self.analysis_thread, timeout_ms=3000, force_terminate=True)
            self.analysis_thread = None
        
        try:
            # Resolve provenance from current asset if available
            _provenance = None
            if self._resolved_assets and self.current_image_index < len(self._resolved_assets):
                from core.input_resolver import asset_provenance_dict
                _provenance = asset_provenance_dict(self._resolved_assets[self.current_image_index])

            chart_type_override = None
            if hasattr(self, 'chart_type_combo') and self.chart_type_combo:
                sel_text = self.chart_type_combo.currentText()
                if sel_text and not sel_text.startswith("Auto"):
                    chart_type_override = sel_text.lower()

            output_stem = getattr(self, "_unique_stems", {}).get(self.current_image_path)
            self.analysis_thread = ModernAnalysisThread(
                self.current_image_path,
                self.conf_slider.value() / 10.0,
                self.output_path_edit.text(),
                self.advanced_settings,
                self.models_dir_edit.text(),
                self.context,
                provenance=_provenance,
                output_stem=output_stem,
                chart_type=chart_type_override,
                parent=None
            )
            self.analysis_thread.status_updated.connect(self.update_status)
            self.analysis_thread.progress_updated.connect(self.progress_bar.setValue)
            self.analysis_thread.analysis_complete.connect(self._on_analysis_complete)
            self.analysis_thread.start()
        except Exception as e:
            self.update_status(f"Thread start error: {e}")
            self.is_processing = False
            self.progress_bar.setVisible(False)

    def _on_analysis_complete(self, result):
        self.is_processing = False
        self.progress_bar.setVisible(False)

        if result is None or self._is_error_result(result):
            error_message = result.get("error") if isinstance(result, dict) else "Analysis failed."
            if getattr(self, "current_image_path", None) and hasattr(self, "output_path_edit"):
                out_txt = self.output_path_edit.text().strip()
                if out_txt:
                    try:
                        from core.review_summary import write_failure_marker
                        stem = getattr(self, "_unique_stems", {}).get(
                            self.current_image_path, Path(self.current_image_path).stem
                        )
                        write_failure_marker(out_txt, stem, str(error_message))
                    except Exception as marker_exc:
                        logging.warning("Failed to write single-image failure marker: %s", marker_exc)
            self.current_analysis_result = None
            user_message = self._format_analysis_error_message(str(error_message))
            self.update_status(f"❌ {str(error_message)}")
            self._clear_display()
            self.results_tab_widget.setVisible(False)
            if hasattr(self, "_sync_navigation_bar"):
                self._sync_navigation_bar()
            QMessageBox.critical(self, "Analysis Error", user_message)
        else:
            logging.debug(
                "_on_analysis_complete: result type=%s, keys=%s",
                type(result).__name__,
                list(result.keys()) if isinstance(result, dict) else "N/A",
            )
            try:
                normalized_res = self._normalize_result_for_gui(result)
                stem = getattr(self, "_unique_stems", {}).get(
                    self.current_image_path,
                    Path(self.current_image_path).stem if self.current_image_path else "",
                )
                output_dir = Path(self.output_path_edit.text()) if hasattr(self, "output_path_edit") else Path()
                json_candidate = output_dir / f"{stem}_analysis.json" if stem else None
                if hasattr(self, "_maybe_restore_draft") and self._maybe_restore_draft(
                    self.current_image_path,
                    str(json_candidate) if json_candidate and json_candidate.exists() else None,
                    base_result=normalized_res,
                ):
                    if self._editor_toolbar:
                        self._editor_toolbar.setEnabled(True)
                    return
                self.current_analysis_result = normalized_res
            except Exception as norm_exc:
                logging.exception("_normalize_result_for_gui raised an exception: %s", norm_exc)
                self._clear_display()
                self.results_tab_widget.setVisible(False)
                if hasattr(self, "_sync_navigation_bar"):
                    self._sync_navigation_bar()
                QMessageBox.critical(self, "Display Error",
                                     f"Analysis succeeded but the result could not be displayed:\n{norm_exc}")
                return
            self.update_status("✅ Processing complete")
            self._update_ui_with_results()
            self.update_displayed_image()
            self._setup_navigation_controls()

            # Register the freshly-written JSON in the cache so clicking the
            # same image a second time skips re-analysis.
            if self.current_image_path:
                stem = getattr(self, "_unique_stems", {}).get(
                    self.current_image_path, Path(self.current_image_path).stem
                )
                output_dir = Path(self.output_path_edit.text())
                try:
                    from core.review_summary import clear_failure_marker
                    clear_failure_marker(output_dir, stem)
                except Exception:
                    pass
                json_candidate = output_dir / f"{stem}_analysis.json"
                if json_candidate.exists():
                    self._benchmark_result_cache[self.current_image_path] = str(json_candidate)
                    self._update_file_list_button_cached_state(
                        self.current_image_index, cached=True
                    )
                    self.refresh_low_confidence_tab()
            
        if self._editor_toolbar:
            self._editor_toolbar.setEnabled(True)

    def _clear_all_results(self):
        for section_key, section_info in self.ocr_section_widgets.items():
            section_info['group'].setVisible(False)
            section_layout = section_info.get('layout')
            while section_layout and section_layout.count():
                child = section_layout.takeAt(0)
                if child.widget():
                    child.widget().deleteLater()
            section_info['widgets'].clear()

        if hasattr(self, 'data_table'):
            self.data_table.blockSignals(True)
            self.data_table.clearContents()
            self.data_table.setRowCount(0)
            self.data_table.setColumnCount(0)
            self.data_table.blockSignals(False)
        if hasattr(self, 'data_summary_label'):
            self.data_summary_label.setText("Chart: - | Rows: 0")
        if hasattr(self, 'data_pagination_frame'):
            self.data_pagination_frame.setVisible(False)
        self.data_tab_bindings.clear()
        self.data_row_overlay_map.clear()
        
        for checkbox in self.view_checkboxes_pool.values():
            checkbox.setVisible(False)
        
        self.analysis_results_widgets.clear()
        self.visibility_checks.clear()

        self.protocol_row_overlay_map.clear()
        if hasattr(self, 'protocol_table'):
            self.protocol_table.blockSignals(True)
            self.protocol_table.setRowCount(0)
            self.protocol_table.blockSignals(False)

        if hasattr(self, 'proto_outcome_combo'):
            safe_combo_populate(self.proto_outcome_combo, ["All"])
            
        if hasattr(self, 'proto_group_combo'):
            safe_combo_populate(self.proto_group_combo, ["All"])
            
        if hasattr(self, 'proto_status_combo'):
            self.proto_status_combo.blockSignals(True)
            self.proto_status_combo.setCurrentIndex(0)
            self.proto_status_combo.blockSignals(False)

        session = getattr(self, 'session', None)
        if session is not None:
            session.reset_filters()

    def _update_ui_with_results(self):
        logging.debug("_update_ui_with_results called")
        logging.debug(
            "Result keys: %s",
            list(self.current_analysis_result.keys()) if self.current_analysis_result else 'None'
        )
        
        self._clear_all_results()

        # Upstream Defense (Layer 2): Check if any elements were extracted
        if self.current_analysis_result:
            elements = self.current_analysis_result.get('elements', [])
            bars = self.current_analysis_result.get('bars', [])
            if not elements and not bars and not self.current_analysis_result.get('error'):
                self.update_status("⚠️ No data extracted - calibration or detection failed")
                self.current_analysis_result['data_tab_model'] = {'rows': []}

        self._populate_ocr_tab()
        logging.debug("OCR widgets created: %s", len(self.analysis_results_widgets))
        
        self._populate_data_tab()
        data_rows = 0
        if self.current_analysis_result:
            data_model = self.current_analysis_result.get('data_tab_model', {})
            if isinstance(data_model, dict):
                data_rows = len(data_model.get('rows', []))
        logging.debug("Data tab populated with %s rows", data_rows)
        
        self._populate_view_tab()
        _chart_type = str(
            self.current_analysis_result.get('chart_type', '')
            if self.current_analysis_result else ''
        ).lower()
        self._show_editor_toolbar(True, chart_type=_chart_type)
        self._populate_protocol_tab()
        self._update_multipanel_banner()

        self.results_tab_widget.setVisible(True)
        logging.debug("Results tab widget made visible")

    def _dismiss_multipanel_banner(self) -> None:
        if getattr(self, "current_image_path", None):
            dismissed = getattr(self, "_dismissed_multipanel_paths", None)
            if isinstance(dismissed, set):
                dismissed.add(str(self.current_image_path))
        if hasattr(self, "multipanel_banner") and self.multipanel_banner is not None:
            self.multipanel_banner.setVisible(False)

    def _update_multipanel_banner(self) -> None:
        """Show a non-blocking banner when >1 chart panel was detected in the current image."""
        banner = getattr(self, "multipanel_banner", None)
        if banner is None:
            return
        res = getattr(self, "current_analysis_result", None)
        img_path = getattr(self, "current_image_path", None)
        if hasattr(self, "split_panels_btn") and self.split_panels_btn is not None:
            self.split_panels_btn.setEnabled(bool(img_path))

        if not isinstance(res, dict) or not img_path:
            banner.setVisible(False)
            return

        if res.get("excluded_from_export") or res.get("split_into_panels"):
            banner.setVisible(False)
            return

        dismissed = getattr(self, "_dismissed_multipanel_paths", set())
        if str(img_path) in dismissed:
            banner.setVisible(False)
            return

        metadata = res.get("metadata") if isinstance(res.get("metadata"), dict) else {}
        detected_panels = metadata.get("detected_panels") if isinstance(metadata, dict) else None
        if isinstance(detected_panels, list) and len(detected_panels) >= 2:
            if hasattr(self, "multipanel_banner_label") and self.multipanel_banner_label is not None:
                self.multipanel_banner_label.setText(
                    f"Multiple charts detected ({len(detected_panels)} panels) — Split into separate panels?"
                )
            banner.setVisible(True)
        else:
            banner.setVisible(False)

    def _resolve_current_asset_provenance(self, image_path: str) -> Optional[dict]:
        """Gather PDF and panel provenance for ``image_path`` from resolved assets and analysis result."""
        prov: dict = {}
        res = getattr(self, "current_analysis_result", None)
        if isinstance(res, dict) and isinstance(res.get("_provenance"), dict):
            prov.update(res["_provenance"])

        target_norm = os.path.normcase(os.path.normpath(str(image_path)))
        assets = getattr(self, "_resolved_assets", None) or []
        for asset in assets:
            if os.path.normcase(os.path.normpath(str(asset.image_path))) == target_norm:
                from core.input_resolver import asset_provenance_dict
                asset_prov = asset_provenance_dict(asset)
                if isinstance(asset_prov, dict):
                    for k, v in asset_prov.items():
                        prov.setdefault(k, v)
                break
        return prov or None

    def open_panel_splitter(self) -> None:
        """Open the interactive Crop & Rotate Panels dialog for the currently selected image."""
        image_path = getattr(self, "current_image_path", None)
        if not image_path and getattr(self, "image_files", None):
            idx = getattr(self, "current_image_index", -1)
            if 0 <= idx < len(self.image_files):
                image_path = self.image_files[idx]

        if not image_path or not Path(str(image_path)).is_file():
            QMessageBox.information(self, "No Image", "Select an image first to split or rotate panels.")
            return

        res = getattr(self, "current_analysis_result", None)
        proposals = []
        if isinstance(res, dict):
            meta = res.get("metadata") if isinstance(res.get("metadata"), dict) else {}
            raw_props = meta.get("detected_panels")
            if isinstance(raw_props, list):
                proposals = raw_props

        parent_prov = self._resolve_current_asset_provenance(str(image_path))
        is_pdf_backed = bool(
            isinstance(parent_prov, dict)
            and parent_prov.get("source_document")
            and str(parent_prov.get("source_document")).lower().endswith(".pdf")
            and parent_prov.get("page_index") is not None
            and isinstance(parent_prov.get("pdf_rect"), (list, tuple))
            and len(parent_prov.get("pdf_rect")) == 4
        )

        model_manager = getattr(getattr(self, "context", None), "model_manager", None)

        from visual.panel_splitter_dialog import PanelSplitterDialog
        try:
            dialog = PanelSplitterDialog(
                image_path=image_path,
                initial_proposals=proposals,
                model_manager=model_manager,
                is_pdf_backed=is_pdf_backed,
                allow_exclude_parent=True,
                parent=self,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Panel Splitter Error", f"Could not open image:\n{exc}")
            return

        if dialog.exec() != dialog.DialogCode.Accepted:
            return

        specs = dialog.get_crop_specs()
        if not specs:
            return

        try:
            self._apply_panel_split(
                str(image_path),
                specs,
                view_rotation_deg=dialog.view_rotation_deg,
                exclude_parent=dialog.exclude_parent,
                analyze_immediately=dialog.analyze_immediately,
            )
        except Exception as exc:
            logging.exception("Panel split failed: %s", exc)
            QMessageBox.critical(self, "Panel Split Error", f"Failed to extract panel crops:\n{exc}")

    def _apply_panel_split(
        self,
        parent_image_path: str,
        specs,
        *,
        view_rotation_deg: int = 0,
        exclude_parent: bool = True,
        analyze_immediately: bool = True,
    ):
        """Materialize panel crops, insert child assets beneath the parent, and exclude parent if requested."""
        from core.accumulated_table import remove_image_from_accumulated_table
        from core.export_manager import atomic_write_json
        from core.input_resolver import ResolvedAsset
        from core.panel_splitter import materialize_panel_crops
        from visual.file_list_controller import compute_unique_image_stem

        out_dir_str = (
            self.output_path_edit.text().strip()
            if hasattr(self, "output_path_edit") and self.output_path_edit
            else ""
        )
        output_dir = Path(out_dir_str) if out_dir_str else (Path(parent_image_path).parent / "output")
        output_dir.mkdir(parents=True, exist_ok=True)

        parent_prov = self._resolve_current_asset_provenance(parent_image_path)
        outputs = materialize_panel_crops(
            parent_image_path=parent_image_path,
            specs=specs,
            output_dir=output_dir,
            view_rotation_deg=view_rotation_deg,
            parent_provenance=parent_prov,
        )
        if not outputs:
            self.update_status("⚠️ No valid panel crops were created")
            return []

        # Insert child assets right below parent in _resolved_assets, image_files, _unique_stems, and FileListModel
        if not hasattr(self, "image_files") or self.image_files is None:
            self.image_files = []
        if not hasattr(self, "_resolved_assets") or self._resolved_assets is None:
            self._resolved_assets = []
        if not hasattr(self, "_unique_stems") or self._unique_stems is None:
            self._unique_stems = {}

        parent_norm = os.path.normcase(os.path.normpath(str(parent_image_path)))
        parent_idx = -1
        for i_f, f_path in enumerate(self.image_files):
            if f_path == parent_image_path or os.path.normcase(os.path.normpath(str(f_path))) == parent_norm:
                parent_idx = i_f
                break
        insert_pos = (parent_idx + 1) if parent_idx >= 0 else len(self.image_files)

        child_paths: list = []
        child_assets: list = []
        for out in outputs:
            cpath_str = str(out.image_path)
            child_paths.append(cpath_str)
            self._unique_stems[cpath_str] = compute_unique_image_stem(out.image_path)
            raw_rect = out.provenance.get("pdf_rect")
            rect_tuple = tuple(float(v) for v in raw_rect[:4]) if isinstance(raw_rect, (list, tuple)) and len(raw_rect) == 4 else None
            child_assets.append(
                ResolvedAsset(
                    image_path=out.image_path,
                    source_document=out.provenance.get("source_document"),
                    page_index=out.provenance.get("page_index"),
                    figure_id=out.provenance.get("figure_id"),
                    pdf_rect=rect_tuple,
                    extra_provenance=out.provenance,
                )
            )

        self.image_files[insert_pos:insert_pos] = child_paths
        if len(self._resolved_assets) >= insert_pos:
            self._resolved_assets[insert_pos:insert_pos] = child_assets
        else:
            self._resolved_assets.extend(child_assets)

        if hasattr(self, "file_list_model") and self.file_list_model is not None:
            self.file_list_model.insert_files_after(parent_image_path, child_paths, self._unique_stems)

        if exclude_parent:
            if hasattr(self, "file_list_model") and self.file_list_model is not None:
                self.file_list_model.mark_file_split(
                    parent_image_path, panel_count=len(outputs), excluded=True
                )

            parent_stem = self._get_unique_stem(parent_image_path) if hasattr(self, "_get_unique_stem") else Path(parent_image_path).stem
            try:
                remove_image_from_accumulated_table(output_dir, parent_stem, stem=parent_stem)
            except Exception as exc:
                logging.warning("Could not remove split parent from accumulated table: %s", exc)

            # Mark cached parent analysis JSON (and live dict) so batch export skips it
            parent_json = output_dir / f"{parent_stem}_analysis.json"
            if parent_json.is_file():
                try:
                    cached_parent = json.loads(parent_json.read_text(encoding="utf-8"))
                    if isinstance(cached_parent, dict):
                        cached_parent["excluded_from_export"] = True
                        cached_parent["split_into_panels"] = list(child_paths)
                        atomic_write_json(parent_json, cached_parent, compact=False, indent=2)
                except Exception as exc:
                    logging.warning("Could not mark parent analysis JSON as split: %s", exc)

            if (
                isinstance(getattr(self, "current_analysis_result", None), dict)
                and getattr(self, "current_image_path", None) == parent_image_path
            ):
                self.current_analysis_result["excluded_from_export"] = True
                self.current_analysis_result["split_into_panels"] = list(child_paths)

        if hasattr(self, "multipanel_banner") and self.multipanel_banner is not None:
            self.multipanel_banner.setVisible(False)
        if hasattr(self, "_sync_navigation_bar"):
            self._sync_navigation_bar()
        if hasattr(self, "_sync_accumulated_table_ui"):
            self._sync_accumulated_table_ui()

        pdf_hi = sum(1 for o in outputs if o.rendered_from_pdf)
        hi_note = f" ({pdf_hi} re-rendered from PDF at 350 DPI)" if pdf_hi else ""
        self.update_status(f"✂️ Extracted {len(outputs)} panel(s){hi_note}")

        if analyze_immediately and child_paths:
            self.load_image_by_index(insert_pos)
        elif child_paths:
            self.current_image_index = insert_pos
            self.current_image_path = child_paths[0]
            if hasattr(self, "highlight_selected_file"):
                self.highlight_selected_file(insert_pos)
            if hasattr(self, "_sync_navigation_bar"):
                self._sync_navigation_bar()

        return outputs

    def _populate_ocr_tab(self):
        self.data_content_widget.setUpdatesEnabled(False)
        try:
            if not self.current_analysis_result:
                return
            
            detections = self.current_analysis_result.get('detections', {})
            metadata = self.current_analysis_result.get('metadata', {})
            chart_type = str(self.current_analysis_result.get('chart_type', '')).lower()
            
            assigned_bar_labels = self.current_analysis_result.get('_assigned_bar_labels', {})
            bar_label_texts = set(assigned_bar_labels.get('texts', []))
            bar_label_bboxes = set(tuple(bbox) for bbox in assigned_bar_labels.get('bboxes', []))

            from visual.ocr_tab_builder import categorize_ocr_sections
            section_records, layout_info = categorize_ocr_sections(self.current_analysis_result)

            widgets_created = 0
            # Section titles come from the builder (they depend on how this chart's labels
            # were split). Defaults reset any title changed by a previous chart.
            axis_titles = {
                "tick_label": "Tick Labels",
                "scale_label": "Scale Labels",
                "scale_label_2": "Scale Labels (2nd Axis)",
                "row_label": "Row Labels",
                "col_label": "Column Labels",
                "axis_labels": "Axis Labels",
            }
            axis_titles.update(layout_info.get("titles", {}))
            for section_key in (
                "chart_title", "axis_title", "tick_label", "scale_label", "scale_label_2",
                "row_label", "col_label", "axis_labels", "legend", "data_label",
                "color_bar_label", "color_bar_title", "other", "layout_text",
            ):
                section_info = self.ocr_section_widgets.get(section_key)
                if not section_info:
                    continue
                if section_key in axis_titles:
                    section_info["group"].setTitle(axis_titles[section_key])

                section_group = section_info["group"]
                section_layout = section_info["layout"]
                seen_items = set()
                filtered_records = []

                for item, source_class in section_records[section_key]:
                    text = str(item.get("text", "")).strip()
                    bbox_tuple = tuple(item.get("xyxy", []))
                    # The pipeline writes "cleanedvalue"; "cleaned_value" is the older spelling.
                    cleaned_value = item.get("cleanedvalue")
                    if cleaned_value is None:
                        cleaned_value = item.get("cleaned_value")

                    if text in bar_label_texts or bbox_tuple in bar_label_bboxes:
                        continue

                    dedupe_key = (text, bbox_tuple)
                    if dedupe_key in seen_items:
                        continue
                    seen_items.add(dedupe_key)

                    filtered_records.append((item, source_class, text, bbox_tuple, cleaned_value))

                if not filtered_records:
                    continue

                section_group.setVisible(True)
                for idx, (item, source_class, text, bbox_tuple, cleaned_value) in enumerate(filtered_records):
                    item_frame = QFrame()
                    item_layout = QHBoxLayout(item_frame)
                    item_layout.setContentsMargins(2, 2, 2, 2)
                    item_layout.setSpacing(6)

                    # Never show the literal "None" for a label without text: flushing it later
                    # would store that string as a (locked) user correction.
                    entry_text = text if text else ("" if cleaned_value is None else str(cleaned_value))
                    entry = QLineEdit(entry_text)
                    entry.textEdited.connect(self._on_ocr_text_edited)
                    entry.setMinimumWidth(140)
                    entry.setMaximumHeight(30)
                    entry.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                    entry_style = (
                        "QLineEdit { "
                        "    font-size: 10px; "
                        "    padding: 2px 6px; "
                        "    margin: 1px; "
                        "    background-color: #454545;"
                        "}"
                    )
                    entry.setStyleSheet(entry_style)

                    if bbox_tuple:
                        bbox = list(bbox_tuple)
                        entry.enterEvent = lambda e, b=bbox, c=source_class: self.on_widget_hover_enter(b, c, e)
                        entry.leaveEvent = lambda e: self.on_widget_hover_leave(e)

                    item_layout.addWidget(entry)

                    if cleaned_value is not None and text:
                        try:
                            from core.numeric_format import format_display
                            cleaned_repr = format_display(cleaned_value) or str(cleaned_value)
                        except (TypeError, ValueError):
                            cleaned_repr = str(cleaned_value)
                        # Only worth showing where the parse differs from what is displayed
                        # ("1O0" -> 100, "45%" -> 45), not as "50 -> 50" on every label.
                        if cleaned_repr.strip() != text.strip():
                            cleaned_label = QLabel(f"→ {cleaned_repr}")
                            cleaned_label.setStyleSheet("QLabel { color: #4CAF50; font-weight: bold; font-size: 9px; }")
                            item_layout.addWidget(cleaned_label)

                    item_layout.addStretch()
                    section_layout.addWidget(item_frame)

                    widget_id = f"{section_key}_{idx}_{widgets_created}"
                    widgets_created += 1
                    section_info["widgets"].append(
                        {
                            "widget": item_frame,
                            "entry": entry,
                            "item": item,
                            "id": widget_id,
                        }
                    )

                    self.analysis_results_widgets[widget_id] = {
                        "entry": entry,
                        "original_item": item,
                        "section": section_key,
                        # What the entry was populated with. A flush only counts as a user
                        # edit when the entry differs from this, not from the stored text
                        # (which can differ by whitespace or be empty).
                        "shown_text": entry_text,
                    }

            if widgets_created == 0:
                self.update_status("ℹ️ No OCR text was extracted for this image.")
        finally:
            self.data_content_widget.setUpdatesEnabled(True)
            self.data_content_widget.update()

    def _on_ocr_text_edited(self):
        session = getattr(self, "session", None)
        if session is not None:
            is_dirty = False
            for w in self.analysis_results_widgets.values():
                entry = w.get("entry")
                orig_item = w.get("original_item")
                if entry is not None and isinstance(orig_item, dict):
                    if "shown_text" in w:
                        orig_str = w["shown_text"]
                    else:
                        orig_val = orig_item.get("bar_label") if w.get("type") == "bar_label" else orig_item.get("text")
                        orig_str = str(orig_val) if orig_val is not None else ""
                    if entry.text() != orig_str:
                        is_dirty = True
                        break
            session.set_source_dirty("ocr_text", is_dirty)
            if is_dirty:
                self._schedule_draft_autosave()

    def _go_to_prev_data_page(self):
        if not self.current_analysis_result:
            return
        data_model = self.current_analysis_result.get("data_tab_model", {})
        if not isinstance(data_model, dict):
            return
        chart_type = str(data_model.get("summary", {}).get("chart_type", "")).lower()
        current_page = self.data_tab_page_state.get(chart_type, 0)
        if current_page <= 0:
            return
        self.data_tab_page_state[chart_type] = current_page - 1
        self._populate_data_tab()

    def _go_to_next_data_page(self):
        if not self.current_analysis_result:
            return
        data_model = self.current_analysis_result.get("data_tab_model", {})
        if not isinstance(data_model, dict):
            return
        summary = data_model.get("summary", {})
        chart_type = str(summary.get("chart_type", "")).lower()
        pagination = data_model.get("pagination", {})
        total_pages = max(1, int(pagination.get("total_pages", 1)))
        current_page = self.data_tab_page_state.get(chart_type, 0)
        if current_page >= total_pages - 1:
            return
        self.data_tab_page_state[chart_type] = current_page + 1
        self._populate_data_tab()

    def _on_data_sort_changed(self, column: int, order: Qt.SortOrder):
        if not self.current_analysis_result:
            return
        data_model = self.current_analysis_result.get("data_tab_model", {})
        if not isinstance(data_model, dict):
            return
        chart_type = str(data_model.get("summary", {}).get("chart_type", "")).lower()
        if chart_type:
            self.data_tab_sort_state[chart_type] = (int(column), order)

    def _rebuild_data_bindings_from_table(self):
        self.data_tab_bindings.clear()
        self.data_row_overlay_map.clear()
        if not hasattr(self, "data_table"):
            return
        for row in range(self.data_table.rowCount()):
            overlay = None
            for col in range(self.data_table.columnCount()):
                item = self.data_table.item(row, col)
                if item is None:
                    continue
                binding = item.data(Qt.ItemDataRole.UserRole)
                if isinstance(binding, dict):
                    self.data_tab_bindings[(row, col)] = dict(binding)
                if overlay is None:
                    candidate = item.data(Qt.ItemDataRole.UserRole + 1)
                    if isinstance(candidate, dict):
                        overlay = candidate
            if overlay:
                self.data_row_overlay_map[row] = overlay

    def _on_data_table_cell_entered(self, row: int, _col: int):
        overlay = self.data_row_overlay_map.get(row, {})
        bbox = overlay.get("bbox") if isinstance(overlay, dict) else None
        class_name = overlay.get("class_name") if isinstance(overlay, dict) else None
        if bbox:
            self.on_widget_hover_enter(bbox, class_name or "other")
        else:
            self.on_widget_hover_leave()

    def _on_protocol_table_cell_entered(self, row: int, col: int):
        overlay = self.protocol_row_overlay_map.get(row)
        if not overlay and hasattr(self, "protocol_table"):
            item = self.protocol_table.item(row, col) or self.protocol_table.item(row, 0)
            if item:
                candidate = item.data(Qt.ItemDataRole.UserRole + 1)
                if isinstance(candidate, dict):
                    overlay = candidate
        bbox = overlay.get("bbox") if isinstance(overlay, dict) else None
        class_name = overlay.get("class_name") if isinstance(overlay, dict) else None
        if bbox:
            self.on_widget_hover_enter(bbox, class_name or "other")
        else:
            self.on_widget_hover_leave()

    def _on_data_cell_changed(self, row: int, col: int):
        """Handle user edit in Data tab — flush to result and mark protocol row corrected."""
        binding = self.data_tab_bindings.get((row, col))
        if not binding or not isinstance(binding, dict):
            return
        item = self.data_table.item(row, col)
        if item is None:
            return
        if not self.current_analysis_result:
            return
        edit = dict(binding)
        edit["value"] = item.text()
        apply_data_tab_edits(self.current_analysis_result, [edit])
        self._refresh_protocol_rows_from_result()
        session = getattr(self, "session", None)
        if session is not None:
            session.set_source_dirty("data_table", True)
            self._schedule_draft_autosave()

    def eventFilter(self, watched, event):
        if (
            hasattr(self, "data_table")
            and watched == self.data_table.viewport()
            and event.type() == QEvent.Type.Leave
        ):
            self.on_widget_hover_leave()
        elif (
            hasattr(self, "protocol_table")
            and watched == self.protocol_table.viewport()
            and event.type() == QEvent.Type.Leave
        ):
            self.on_widget_hover_leave()
        return super().eventFilter(watched, event)

    def _populate_data_tab(self):
        if not self.current_analysis_result:
            logging.debug("_populate_data_tab: no analysis result")
            return

        data_model = self.current_analysis_result.get("data_tab_model")
        if not isinstance(data_model, dict):
            data_model = build_data_tab_model(self.current_analysis_result)
            self.current_analysis_result["data_tab_model"] = data_model

        columns = data_model.get("columns", [])
        rows = data_model.get("rows", [])
        summary = data_model.get("summary", {})
        pagination = data_model.get("pagination", {})
        empty_message = str(data_model.get("empty_message", "No editable data found."))
        chart_type = str(summary.get("chart_type", self.current_analysis_result.get("chart_type", ""))).lower()

        if not isinstance(columns, list):
            columns = []
        if not isinstance(rows, list):
            rows = []

        if chart_type == "heatmap":
            diagnostics = self.current_analysis_result.get("diagnostics", {})
            grid_rows = diagnostics.get("grid_rows", "-")
            grid_cols = diagnostics.get("grid_cols", "-")
            cb_type = diagnostics.get("color_bar_type", "unknown")
            self.scale_r2_label.setText(f"Grid: {grid_rows}x{grid_cols} | Colorbar: {cb_type}")
            self.scale_r2_label.setStyleSheet("QLabel { color: #4CAF50; font-weight: bold; font-size: 11px; }")
        else:
            scale_info = self.current_analysis_result.get("scale_info", {})
            logging.debug("Scale info: %s", scale_info)
            r_squared = scale_info.get("r_squared")
            if r_squared is not None:
                confidence_color = "#4CAF50" if r_squared > 0.9 else "#FF9800" if r_squared > 0.7 else "#F44336"
                self.scale_r2_label.setText(f"R²: {r_squared:.4f}")
                self.scale_r2_label.setStyleSheet(
                    f"QLabel {{ color: {confidence_color}; font-weight: bold; font-size: 11px; }}"
                )
            else:
                self.scale_r2_label.setText("R²: N/A")
                self.scale_r2_label.setStyleSheet("QLabel { color: #888888; font-size: 11px; }")

        self.data_group.setTitle(f"{chart_type.title() if chart_type else 'Chart'} Data")
        row_count = int(summary.get("row_count", len(rows)))
        editable_count = int(summary.get("editable_count", 0))
        self.data_summary_label.setText(
            f"Chart: {chart_type or '-'} | Rows: {row_count} | Editable rows: {editable_count}"
        )

        cartesian_types = {"bar", "histogram", "line", "scatter", "box", "area"}
        if chart_type in cartesian_types:
            self.recal_btn.setEnabled(True)
            self.recal_btn.setToolTip("Re-run processing to refresh calibration and numeric values.")
        elif chart_type in {"pie", "heatmap"}:
            self.recal_btn.setEnabled(False)
            self.recal_btn.setToolTip(f"Recalibration is disabled for {chart_type} charts.")
        else:
            self.recal_btn.setEnabled(False)
            self.recal_btn.setToolTip("Recalibration is unavailable for this chart type.")

        page_size = max(1, int(pagination.get("page_size", len(rows) or 1)))
        total_rows = len(rows)
        total_pages = max(1, int(pagination.get("total_pages", 1)))
        pagination_enabled = bool(pagination.get("enabled", False)) and total_rows > page_size

        if pagination_enabled:
            current_page = self.data_tab_page_state.get(chart_type, int(pagination.get("page", 0)))
            current_page = max(0, min(current_page, total_pages - 1))
            self.data_tab_page_state[chart_type] = current_page
            start = current_page * page_size
            end = min(total_rows, start + page_size)
            active_rows = rows[start:end]
            self.data_pagination_frame.setVisible(True)
            self.data_page_label.setText(f"Page {current_page + 1} / {total_pages}")
            self.data_prev_btn.setEnabled(current_page > 0)
            self.data_next_btn.setEnabled(current_page < total_pages - 1)
        else:
            active_rows = rows
            self.data_pagination_frame.setVisible(False)
            self.data_page_label.setText("Page 1 / 1")

        self.data_table.blockSignals(True)
        try:
            self.data_table.setSortingEnabled(False)
            self.data_table.clear()

            if not active_rows:
                self.data_table.setRowCount(1)
                self.data_table.setColumnCount(1)
                self.data_table.setHorizontalHeaderLabels(["Info"])
                msg_item = QTableWidgetItem(empty_message)
                msg_item.setFlags(msg_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.data_table.setItem(0, 0, msg_item)
                self.data_tab_bindings.clear()
                self.data_row_overlay_map.clear()
                return

            column_specs = []
            header_titles = []
            for column in columns:
                if not isinstance(column, dict):
                    continue
                column_specs.append(column)
                header_titles.append(str(column.get("title", column.get("id", ""))))

            self.data_table.setRowCount(len(active_rows))
            self.data_table.setColumnCount(len(column_specs))
            self.data_table.setHorizontalHeaderLabels(header_titles)

            for row_idx, row in enumerate(active_rows):
                if not isinstance(row, dict):
                    continue
                values = row.get("values", {})
                if not isinstance(values, dict):
                    values = {}
                editable_fields = set(row.get("editable_fields", []))
                source = str(row.get("source", "elements"))
                element_index = int(row.get("element_index", -1))
                overlay_data = {
                    "bbox": row.get("overlay_bbox"),
                    "class_name": row.get("overlay_class"),
                }

                for col_idx, column in enumerate(column_specs):
                    column_id = str(column.get("id", ""))
                    value = values.get(column_id)
                    if value is None:
                        display_value = ""
                    elif isinstance(value, float):
                        display_value = f"{value:.6g}"
                    else:
                        display_value = str(value)

                    item = QTableWidgetItem(display_value)
                    item.setData(Qt.ItemDataRole.UserRole + 1, overlay_data)
                    # Data tab is a 100% read-only extraction inspector (edits belong in OCR / Results).
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self.data_table.setItem(row_idx, col_idx, item)

            self.data_table.setSortingEnabled(True)

            sort_state = self.data_tab_sort_state.get(chart_type)
            if sort_state and sort_state[0] < self.data_table.columnCount():
                self.data_table.sortItems(sort_state[0], sort_state[1])

            self._rebuild_data_bindings_from_table()
        finally:
            self.data_table.blockSignals(False)

    def _populate_view_tab(self):
        """Populate visibility options including baseline."""
        if not self.current_analysis_result:
            return

        # Remove previously rendered labels/checklist rows from the grid.
        while self.view_content_layout.count():
            child = self.view_content_layout.takeAt(0)
            widget = child.widget()
            if widget is None:
                continue
            if isinstance(widget, QCheckBox):
                widget.setVisible(False)
                widget.setParent(None)
            else:
                widget.deleteLater()
        
        detections = self.current_analysis_result.get('detections', {})
        
        row = 0
        col = 0
        
        # ===== SECTION 1: General Elements =====
        general_label = QLabel("General Elements")
        general_label.setFont(QFont("system-ui", 11, QFont.Weight.Bold))
        general_label.setStyleSheet("QLabel { color: #4a90e2; margin-top: 8px; margin-bottom: 4px; }")
        self.view_content_layout.addWidget(general_label, row, 0, 1, 2)
        row += 1
        
        general_classes = ["chart_title", "axis_title", "legend", "axis_labels", "other"]
        
        for class_name in general_classes:
            if class_name in detections and detections[class_name]:
                self._add_view_checkbox(class_name, detections[class_name], row, col)
                col += 1
                if col >= 2:
                    col = 0
                    row += 1
        
        # Move to next row if we ended mid-row
        if col != 0:
            row += 1
            col = 0
        
        # ===== SECTION 2: Chart-Specific Elements =====
        chart_label = QLabel("Chart Elements")
        chart_label.setFont(QFont("system-ui", 11, QFont.Weight.Bold))
        chart_label.setStyleSheet("QLabel { color: #4a90e2; margin-top: 12px; margin-bottom: 4px; }")
        self.view_content_layout.addWidget(chart_label, row, 0, 1, 2)
        row += 1
        
        preferred_chart_order = [
            "bar",
            "slice",
            "line",
            "scatter",
            "box",
            "data_point",
            "cell",
            "color_bar",
            "range_indicator",
            "outlier",
        ]
        general_set = {"chart_title", "axis_title", "legend", "axis_labels", "other"}
        chart_classes = []
        for class_name, items in detections.items():
            if class_name in general_set or class_name == "unknown":
                continue
            if isinstance(items, list) and items:
                chart_classes.append(class_name)

        def _sort_key(name: str):
            if name in preferred_chart_order:
                return (0, preferred_chart_order.index(name), name)
            return (1, 999, name)

        chart_classes.sort(key=_sort_key)

        for class_name in chart_classes:
            if class_name in detections and detections[class_name]:
                self._add_view_checkbox(class_name, detections[class_name], row, col)
                col += 1
                if col >= 2:
                    col = 0
                    row += 1
        
        # Move to next row if we ended mid-row
        if col != 0:
            row += 1
            col = 0
        
        # ===== SECTION 3: Special Overlays =====
        special_label = QLabel("Overlays")
        special_label.setFont(QFont("system-ui", 11, QFont.Weight.Bold))
        special_label.setStyleSheet("QLabel { color: #FFB74D; margin-top: 12px; margin-bottom: 4px; }")
        self.view_content_layout.addWidget(special_label, row, 0, 1, 2)
        row += 1
        
        # CRITICAL: Add baseline checkbox
        scale_info = self.current_analysis_result.get('scale_info', {})
        baseline_visible = (
            scale_info.get('baseline_y_coord') is not None
            or self.current_analysis_result.get('baseline_coord') is not None
        )
        
        if baseline_visible:
            # Create or reuse baseline checkbox
            if 'baseline' in self.view_checkboxes_pool:
                baseline_checkbox = self.view_checkboxes_pool['baseline']
                previous_state = baseline_checkbox.isChecked()
            else:
                baseline_checkbox = QCheckBox()
                baseline_checkbox.stateChanged.connect(self.schedule_image_update)
                self.view_checkboxes_pool['baseline'] = baseline_checkbox
                previous_state = True  # Default to checked
            
            baseline_checkbox.setText("⎯ Baseline")
            baseline_checkbox.setToolTip("Show/hide the baseline reference line")
            baseline_checkbox.setChecked(previous_state)
            baseline_checkbox.setVisible(True)
            
            # Style the checkbox
            baseline_style = """
                QCheckBox {
                    color: #FFD700;
                    font-weight: bold;
                    font-size: 10px;
                }
                QCheckBox::indicator {
                    width: 16px;
                    height: 16px;
                }
            """
            baseline_checkbox.setStyleSheet(baseline_style)
            
            self.view_content_layout.addWidget(baseline_checkbox, row, 0, 1, 2)
            self.visibility_checks['baseline'] = baseline_checkbox
            
            row += 1

        # Add Grid Lines checkbox if grid centers exist in metadata
        metadata = self.current_analysis_result.get('metadata', {}) if self.current_analysis_result else {}
        grid_visible = (
            metadata.get('row_centers') is not None
            and metadata.get('col_centers') is not None
        )
        
        if grid_visible:
            if 'grid_lines' in self.view_checkboxes_pool:
                grid_checkbox = self.view_checkboxes_pool['grid_lines']
                previous_state = grid_checkbox.isChecked()
            else:
                grid_checkbox = QCheckBox()
                grid_checkbox.stateChanged.connect(self.schedule_image_update)
                if self._det_scene:
                    grid_checkbox.stateChanged.connect(
                        lambda state: self._det_scene.set_grid_visible(state == Qt.CheckState.Checked.value)
                    )
                self.view_checkboxes_pool['grid_lines'] = grid_checkbox
                previous_state = True
            
            grid_checkbox.setText("⎯ Grid Lines")
            grid_checkbox.setToolTip("Show/hide the calculated grid lines for heatmaps")
            grid_checkbox.setChecked(previous_state)
            grid_checkbox.setVisible(True)
            
            grid_style = """
                QCheckBox {
                    color: #4A90E2;
                    font-weight: bold;
                    font-size: 10px;
                }
                QCheckBox::indicator {
                    width: 16px;
                    height: 16px;
                }
            """
            grid_checkbox.setStyleSheet(grid_style)
            
            self.view_content_layout.addWidget(grid_checkbox, row, 0, 1, 2)
            self.visibility_checks['grid_lines'] = grid_checkbox
            row += 1


    _CLASS_DISPLAY_NAMES = {
        "data_point": "Key Points",
        "cell": "Heatmap Cells",
        "color_bar": "Color Bars",
        "color_bar_label": "Color Bar Labels",
        "color_bar_title": "Color Bar Titles",
    }

    def _add_view_checkbox(self, class_name, items, row, col):
        """Add checkbox while preserving previous state."""
        count = len(items)
        display_name = self._CLASS_DISPLAY_NAMES.get(
            class_name,
            class_name.replace('_', ' ').title()
        )
        
        # Check if checkbox already exists in pool
        if class_name in self.view_checkboxes_pool:
            checkbox = self.view_checkboxes_pool[class_name]
            # Preserve existing checked state
            previous_state = checkbox.isChecked()
        else:
            checkbox = QCheckBox()
            checkbox.stateChanged.connect(self.schedule_image_update)
            if self._det_scene:
                _cn = class_name  # capture for closure
                checkbox.stateChanged.connect(
                    lambda state, cn=_cn: self._det_scene.set_class_visible(cn, state == Qt.CheckState.Checked.value)
                )
            self.view_checkboxes_pool[class_name] = checkbox
            previous_state = True  # Default to checked for new checkboxes
        
        checkbox.setText(f"{display_name} ({count})")
        checkbox.setToolTip(
            f"{display_name}: {count} detected — reference points used to delineate the graph area."
            if class_name in ("data_point", "slice")
            else f"{display_name}: {count} detected"
        )
        checkbox.setChecked(previous_state)
        checkbox.setVisible(True)
        
        self.view_content_layout.addWidget(checkbox, row, col)
        self.visibility_checks[class_name] = checkbox

    # ------------------------------------------------------------------
    # Protocol tab population & interaction
    # ------------------------------------------------------------------

    def _populate_protocol_tab(self):
        if not self.current_analysis_result:
            return
        if 'protocol_rows' not in self.current_analysis_result:
            from core.protocol_row_builder import build_protocol_rows
            context = self.context.data_manager.get_context() if hasattr(self, 'context') and self.context else {}
            rows = build_protocol_rows(self.current_analysis_result, context)
            session = getattr(self, 'session', None)
            if session is not None:
                session.set_protocol_rows(rows)
            else:
                self.current_analysis_result['protocol_rows'] = rows
        self._refresh_filter_combos()
        self._apply_protocol_filters()
        self._sync_accumulated_table_ui()

    def _refresh_filter_combos(self, preserve_selection: bool = False):
        """
        Refresh protocol filter comboboxes with unique outcome/group values.
        Uses safe_combo_populate to prevent macOS NSRangeException with empty lists.
        """
        session = getattr(self, 'session', None)
        rows = (self.current_analysis_result or {}).get('protocol_rows', [])
        outcomes = sorted({
            str(r.get('outcome')) for r in rows
            if isinstance(r, dict) and r.get('outcome') not in (None, '')
        })
        groups = sorted({
            str(r.get('group')) for r in rows
            if isinstance(r, dict) and r.get('group') not in (None, '')
        })

        stale_filter = False
        if preserve_selection:
            if session is not None:
                cur_outcome = session.filters.get("outcome", "All")
                cur_group = session.filters.get("group", "All")
                if cur_outcome != "All" and cur_outcome not in outcomes:
                    session.set_filter("outcome", "All")
                if cur_group != "All" and cur_group not in groups:
                    session.set_filter("group", "All")
            else:
                cur_outcome = (
                    self.proto_outcome_combo.currentText()
                    if hasattr(self, 'proto_outcome_combo') and self.proto_outcome_combo.count() > 0
                    else "All"
                )
                cur_group = (
                    self.proto_group_combo.currentText()
                    if hasattr(self, 'proto_group_combo') and self.proto_group_combo.count() > 0
                    else "All"
                )
                if (cur_outcome != "All" and cur_outcome not in outcomes) or (
                    cur_group != "All" and cur_group not in groups
                ):
                    stale_filter = True
        else:
            if session is not None:
                session.reset_filters()

            if hasattr(self, 'proto_status_combo'):
                self.proto_status_combo.blockSignals(True)
                self.proto_status_combo.setCurrentIndex(0)
                self.proto_status_combo.blockSignals(False)

        # Use safe_combo_populate to prevent macOS crash on empty list
        if hasattr(self, 'proto_outcome_combo'):
            safe_combo_populate(
                self.proto_outcome_combo,
                ["All"] + outcomes,
                retain_selection=preserve_selection,
            )
        if hasattr(self, 'proto_group_combo'):
            safe_combo_populate(
                self.proto_group_combo,
                ["All"] + groups,
                retain_selection=preserve_selection,
            )

        if preserve_selection and session is None and stale_filter:
            self._apply_protocol_filters()

    def _apply_protocol_filters(self):
        session = getattr(self, 'session', None)
        if session is not None:
            filtered = session.filtered_rows()
        else:
            rows = (self.current_analysis_result or {}).get('protocol_rows', [])
            outcome_filter = self.proto_outcome_combo.currentText() if hasattr(self, 'proto_outcome_combo') and self.proto_outcome_combo.count() > 0 else "All"
            group_filter = self.proto_group_combo.currentText() if hasattr(self, 'proto_group_combo') and self.proto_group_combo.count() > 0 else "All"
            status_filter = self.proto_status_combo.currentText() if hasattr(self, 'proto_status_combo') and self.proto_status_combo.count() > 0 else "All"

            filtered = rows
            if outcome_filter != "All":
                filtered = [
                    r for r in filtered
                    if r.get('outcome') not in (None, '') and str(r.get('outcome')) == outcome_filter
                ]
            if group_filter != "All":
                filtered = [
                    r for r in filtered
                    if r.get('group') not in (None, '') and str(r.get('group')) == group_filter
                ]
            if status_filter != "All":
                filtered = [r for r in filtered if r.get('review_status') == status_filter]
        self._render_protocol_table(filtered)

    def _render_protocol_table(self, filtered_rows):
        from core.protocol_row_builder import get_protocol_columns, PROTOCOL_READONLY
        from visual.numeric_delegate import NumericCellDelegate
        table = self.protocol_table
        table.blockSignals(True)
        if hasattr(table, "setWordWrap"):
            table.setWordWrap(False)

        # Determine chart type from current result for dynamic columns
        chart_type = ''
        res_dict = getattr(self, 'current_analysis_result', None)
        if not res_dict and hasattr(self, 'session') and self.session is not None:
            res_dict = getattr(self.session, 'result', None)
        if res_dict:
            chart_type = str(res_dict.get('chart_type', '')).lower()
        active_cols = get_protocol_columns(chart_type, res_dict)
        col_ids     = [c[0] for c in active_cols]
        col_labels  = [c[1] for c in active_cols]

        # Rebuild column headers only when chart type changed
        if table.columnCount() != len(active_cols) or [
            table.horizontalHeaderItem(i).text() if table.horizontalHeaderItem(i) else ''
            for i in range(table.columnCount())
        ] != col_labels:
            table.setColumnCount(len(active_cols))
            table.setHorizontalHeaderLabels(col_labels)

        if hasattr(table, "setItemDelegateForColumn"):
            try:
                adv = getattr(self, "advanced_settings", None)
            except RuntimeError:
                adv = self.__dict__.get("advanced_settings")
            sig_digits = (
                (adv or {})
                .get("display_settings", {})
                .get("significant_digits", 5)
            )
            try:
                num_del = getattr(self, "_protocol_numeric_delegate", None)
            except RuntimeError:
                num_del = self.__dict__.get("_protocol_numeric_delegate")
            if num_del is None:
                num_del = NumericCellDelegate(
                    table, sig=int(sig_digits), allow_empty=True
                )
                try:
                    num_del.value_rejected.connect(self._on_protocol_value_rejected)
                except Exception:
                    pass
                try:
                    self._protocol_numeric_delegate = num_del
                except RuntimeError:
                    self.__dict__["_protocol_numeric_delegate"] = num_del
            for c_idx, (_col_id, _col_label, is_numeric) in enumerate(active_cols):
                if is_numeric:
                    table.setItemDelegateForColumn(c_idx, num_del)
                else:
                    table.setItemDelegateForColumn(c_idx, None)

        table.setRowCount(len(filtered_rows))

        status_colors = {
            'corrected': QColor('#FF9800'),
            'reviewed':  QColor('#4CAF50'),
        }

        self.protocol_row_overlay_map.clear()
        overlay_class_map = {
            'bar': 'bar',
            'histogram': 'bar',
            'pie': 'slice',
            'box': 'box_plot',
            'line': 'data_point',
            'scatter': 'data_point',
            'area': 'data_point',
            'heatmap': 'cell',
        }
        default_overlay_class = overlay_class_map.get(chart_type, 'other')

        from uuid import uuid4
        for r_idx, row_dict in enumerate(filtered_rows):
            row_uid = row_dict.get('_uid')
            if not isinstance(row_uid, str) or not row_uid:
                row_uid = uuid4().hex
                row_dict['_uid'] = row_uid

            bbox = row_dict.get('bbox')
            overlay_data = None
            if bbox:
                overlay_data = {'bbox': bbox, 'class_name': default_overlay_class}
                self.protocol_row_overlay_map[r_idx] = overlay_data

            for c_idx, (col_id, col_label, is_numeric) in enumerate(active_cols):
                raw = row_dict.get(col_id)
                item = QTableWidgetItem()
                if is_numeric:
                    if raw is None or raw == '':
                        item.setData(Qt.ItemDataRole.DisplayRole, '')
                    else:
                        try:
                            item.setData(Qt.ItemDataRole.DisplayRole, float(raw))
                        except (TypeError, ValueError):
                            item.setData(Qt.ItemDataRole.DisplayRole, str(raw))
                    text = item.text()
                else:
                    text = '' if raw is None else str(raw)
                    item.setText(text)
                item.setData(Qt.ItemDataRole.UserRole, row_uid)
                if overlay_data:
                    item.setData(Qt.ItemDataRole.UserRole + 1, overlay_data)

                if col_id in PROTOCOL_READONLY:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    item.setBackground(QColor('#2a2a2a'))

                if col_id == 'review_status' and text in status_colors:
                    item.setForeground(status_colors[text])

                if row_dict.get('_monotonicity_warning') and col_id in ('whisker_low', 'q1', 'median', 'q3', 'whisker_high'):
                    item.setBackground(QColor('#5a3015'))
                elif row_dict.get('_override_outdated') and col_id in (row_dict.get('_field_sources') or {}):
                    item.setBackground(QColor('#5a4515'))
                    item.setToolTip(
                        "Possibly outdated: manual value override was recorded before the latest axis recalibration."
                    )

                table.setItem(r_idx, c_idx, item)

        table.blockSignals(False)

    def _on_protocol_cell_changed(self, row_idx, col_idx):
        from core.protocol_row_builder import get_protocol_columns, PROTOCOL_READONLY, ensure_row_uids
        from visual.row_edit_service import RowEditService, parse_outliers_value
        from visual.edit_commands import EditCellCommand
        import math

        chart_type = ''
        if self.current_analysis_result:
            chart_type = str(self.current_analysis_result.get('chart_type', '')).lower()
        active_cols = get_protocol_columns(chart_type, self.current_analysis_result)
        if col_idx >= len(active_cols):
            return
        col_id, _, is_numeric = active_cols[col_idx]
        if col_id in PROTOCOL_READONLY:
            return

        table = self.protocol_table
        item = table.item(row_idx, 0)
        if item is None:
            return
        row_uid = item.data(Qt.ItemDataRole.UserRole)
        if not row_uid:
            return

        rows = (self.current_analysis_result or {}).get('protocol_rows', [])
        ensure_row_uids(rows)
        row_dict = RowEditService.find_row(self.current_analysis_result, row_uid)
        if row_dict is None:
            return

        cell_item = table.item(row_idx, col_idx)
        if cell_item is None:
            return
        new_text = cell_item.text()

        # Step 2: Parse and validate typed value
        if is_numeric:
            from core.numeric_format import parse_user_float
            res = parse_user_float(new_text, allow_empty=True)
            if res.error or (res.value is not None and not math.isfinite(res.value)):
                prev_val = row_dict.get(col_id)
                if hasattr(table, "reject_cell_change"):
                    table.reject_cell_change(row_idx, col_idx, prev_val, is_numeric=True)
                else:
                    table.blockSignals(True)
                    if prev_val is None or prev_val == "":
                        cell_item.setData(Qt.ItemDataRole.DisplayRole, "")
                    else:
                        cell_item.setData(Qt.ItemDataRole.DisplayRole, float(prev_val))
                    table.blockSignals(False)
                if hasattr(self, 'statusBar') and self.statusBar():
                    err_msg = res.error or "Non-finite numeric values (NaN, Inf) not allowed"
                    self.statusBar().showMessage(f"Invalid input: {err_msg}", 4000)
                return
            new_val = res.value
            table.blockSignals(True)
            if new_val is None:
                cell_item.setData(Qt.ItemDataRole.DisplayRole, "")
            else:
                cell_item.setData(Qt.ItemDataRole.DisplayRole, float(new_val))
            if hasattr(table, "_current_data"):
                table._current_data[(row_idx, col_idx)] = cell_item.text()
            table.blockSignals(False)
        elif col_id in ("outliers", "outliers_str"):
            parsed_outliers, err = parse_outliers_value(new_text)
            if err is not None or parsed_outliers is None:
                prev_val = row_dict.get(col_id)
                if hasattr(table, "reject_cell_change"):
                    table.reject_cell_change(row_idx, col_idx, prev_val, is_numeric=False)
                else:
                    table.blockSignals(True)
                    cell_item.setText("" if prev_val is None else str(prev_val))
                    table.blockSignals(False)
                if hasattr(self, 'statusBar') and self.statusBar():
                    self.statusBar().showMessage(f"Invalid outliers: {err}", 4000)
                return
            new_val = parsed_outliers
        else:
            new_val = new_text

        old_val = row_dict.get(col_id)
        if new_val == old_val:
            return

        # Steps 3 & 4: Write-through via RowEditService + recompute_row_status
        record = RowEditService.apply(self.current_analysis_result, row_uid, col_id, new_val)

        # Step 5: Push logical EditCellCommand onto session undo stack
        session = getattr(self, "session", None)
        refresh_fn = getattr(self, "_refresh_visible_protocol_rows_by_uid", None)
        if session is not None:
            cmd = EditCellCommand(
                self.current_analysis_result,
                row_uid,
                col_id,
                old_val,
                new_val,
                record=record,
                on_after_apply=refresh_fn,
                description=f"Edit {col_id}",
            )
            session.undo_stack.push(cmd)
            session.set_source_dirty("results_table", session.undo_stack.canUndo() or any(
                isinstance(r, dict) and r.get("_original") is not None for r in rows
            ))
            session.protocol_rows_changed.emit(rows)

        if row_dict.get("_monotonicity_warning") and hasattr(self, "statusBar") and self.statusBar():
            self.statusBar().showMessage(
                "Warning: Box plot quartiles/whiskers are non-monotonic (Min <= Q1 <= Median <= Q3 <= Max)",
                5000,
            )
        elif col_id in (
            "value", "value_x", "value_y", "median", "q1", "q3",
            "whisker_low", "whisker_high", "error_bar_value"
        ):
            msg = "ℹ️ Value overridden manually; axis calibration has not changed."
            if hasattr(self, "statusBar") and self.statusBar():
                self.statusBar().showMessage(msg, 4000)
            if hasattr(self, "update_status"):
                self.update_status(msg)

        # Step 7: Refresh visible cells
        if callable(refresh_fn):
            refresh_fn([row_uid])

    def _on_protocol_batch_changes_requested(self, changes: list, description: str) -> None:
        """Batch-apply Paste, Delete, or Ctrl+D Fill-Down through RowEditService as a single QUndoCommand."""
        if not self.current_analysis_result or not changes:
            return
        from core.protocol_row_builder import get_protocol_columns, PROTOCOL_READONLY, ensure_row_uids
        from visual.row_edit_service import RowEditService, parse_outliers_value
        from visual.edit_commands import BatchEditCommand
        from core.numeric_format import parse_user_float
        import math

        chart_type = str(self.current_analysis_result.get("chart_type", "")).lower()
        active_cols = get_protocol_columns(chart_type, self.current_analysis_result)
        rows = self.current_analysis_result.get("protocol_rows", [])
        ensure_row_uids(rows)
        table = self.protocol_table

        edits = []
        records = []
        affected_uids = []

        for r_idx, c_idx, _old_txt, new_txt in changes:
            if c_idx >= len(active_cols):
                continue
            col_id, _, is_numeric = active_cols[c_idx]
            if col_id in PROTOCOL_READONLY:
                continue
            uid_item = table.item(r_idx, 0)
            if uid_item is None:
                continue
            row_uid = uid_item.data(Qt.ItemDataRole.UserRole)
            if not row_uid:
                continue
            row_dict = RowEditService.find_row(self.current_analysis_result, row_uid)
            if row_dict is None:
                continue
            if is_numeric:
                res = parse_user_float(str(new_txt), allow_empty=True)
                if res.error or (res.value is not None and not math.isfinite(res.value)):
                    continue
                coerced = res.value
            elif col_id in ("outliers", "outliers_str"):
                parsed_outliers, err = parse_outliers_value(new_txt)
                if err is not None or parsed_outliers is None:
                    continue
                coerced = parsed_outliers
            else:
                coerced = str(new_txt)

            old_val = row_dict.get(col_id)
            if coerced == old_val:
                continue
            rec = RowEditService.apply(self.current_analysis_result, row_uid, col_id, coerced)
            edits.append((row_uid, col_id, old_val, coerced))
            records.append(rec)
            if row_uid not in affected_uids:
                affected_uids.append(row_uid)

        if not records:
            return

        refresh_fn = getattr(self, "_refresh_visible_protocol_rows_by_uid", None)
        session = getattr(self, "session", None)
        if session is not None:
            cmd = BatchEditCommand(
                self.current_analysis_result,
                edits=edits,
                records=records,
                on_after_apply=refresh_fn,
                description=description,
            )
            session.undo_stack.push(cmd)
            session.set_source_dirty("results_table", True)
            session.protocol_rows_changed.emit(rows)

        if callable(refresh_fn):
            refresh_fn(affected_uids)

    def _refresh_visible_protocol_rows_by_uid(self, row_uids: List[str]) -> None:
        """Refresh visible cells in protocol_table matching row_uids without resetting scroll/selection."""
        if not self.current_analysis_result or not hasattr(self, "protocol_table"):
            return
        from core.protocol_row_builder import get_protocol_columns, PROTOCOL_READONLY
        from visual.row_edit_service import RowEditService
        from visual.data_tab_schema import build_data_tab_model

        chart_type = str(self.current_analysis_result.get("chart_type", "")).lower()
        active_cols = get_protocol_columns(chart_type, self.current_analysis_result)
        uid_set = set(row_uids)
        table = self.protocol_table

        status_colors = {
            "corrected": QColor("#FF9800"),
            "reviewed": QColor("#4CAF50"),
            "auto": QColor("#d4d4d4"),
        }

        table.blockSignals(True)
        try:
            for r_idx in range(table.rowCount()):
                first_item = table.item(r_idx, 0)
                if first_item is None:
                    continue
                uid = first_item.data(Qt.ItemDataRole.UserRole)
                if uid not in uid_set:
                    continue
                row_dict = RowEditService.find_row(self.current_analysis_result, uid)
                if row_dict is None:
                    continue
                has_mono_warn = bool(row_dict.get("_monotonicity_warning"))
                for c_idx, (col_id, _, is_numeric) in enumerate(active_cols):
                    cell = table.item(r_idx, c_idx)
                    if cell is None:
                        continue
                    raw = row_dict.get(col_id)
                    if is_numeric:
                        if raw is None or raw == "":
                            cell.setData(Qt.ItemDataRole.DisplayRole, "")
                        else:
                            try:
                                cell.setData(Qt.ItemDataRole.DisplayRole, float(raw))
                            except (TypeError, ValueError):
                                cell.setData(Qt.ItemDataRole.DisplayRole, str(raw))
                        text = cell.text()
                    else:
                        text = "" if raw is None else str(raw)
                        cell.setText(text)
                    table._current_data[(r_idx, c_idx)] = text
                    if col_id == "review_status":
                        cell.setForeground(status_colors.get(text, QColor("#d4d4d4")))
                    if col_id in ("whisker_low", "q1", "median", "q3", "whisker_high"):
                        if has_mono_warn:
                            cell.setBackground(QColor("#5a3015"))
                        elif col_id not in PROTOCOL_READONLY:
                            cell.setBackground(QColor("#1e1e1e"))
        finally:
            table.blockSignals(False)

        # Keep Data tab inspector model and accumulated-table button state synchronized
        self.current_analysis_result["data_tab_model"] = build_data_tab_model(self.current_analysis_result)
        if hasattr(self, "data_table"):
            self._populate_data_tab()
        refresh_combos = getattr(self, "_refresh_filter_combos", None)
        if callable(refresh_combos):
            try:
                refresh_combos(preserve_selection=True)
            except TypeError:
                refresh_combos()
        self._sync_accumulated_table_ui()

    def _load_context_file(self):
        # Start the dialog in the input folder if available, else home dir
        start_dir = ""
        if hasattr(self, 'input_path_edit'):
            from pathlib import Path as _Path
            raw = self.input_path_edit.text().strip()
            if raw:
                p = _Path(raw)
                start_dir = str(p if p.is_dir() else p.parent)
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Context", start_dir,
            "JSON Files (*.json);;Text Files (*.txt);;All Files (*)"
        )
        if not path:
            return
        try:
            ctx = self.context.data_manager.load_context(path)
            self.update_status(
                f"Context loaded: {len(ctx.get('outcomes', []))} outcomes, "
                f"{len(ctx.get('groups', []))} groups"
            )
            if self.current_analysis_result:
                existing_rows = self.current_analysis_result.get('protocol_rows')
                if existing_rows:
                    from core.protocol_row_builder import merge_context_into_rows
                    rows = merge_context_into_rows(
                        existing_rows, self.current_analysis_result, ctx
                    )
                else:
                    from core.protocol_row_builder import build_protocol_rows
                    rows = build_protocol_rows(
                        self.current_analysis_result, ctx
                    )
                session = getattr(self, 'session', None)
                if session is not None:
                    session.set_protocol_rows(rows)
                else:
                    self.current_analysis_result['protocol_rows'] = rows
                self._populate_protocol_tab()
        except Exception as e:
            QMessageBox.warning(self, "Context Error", f"Failed to load context: {e}")

    def _export_protocol_csv(self):
        session = getattr(self, 'session', None)
        if session is not None:
            filtered = session.filtered_rows()
            if not filtered and not session.current_analysis_result:
                QMessageBox.information(self, "Export", "No analysis results to export.")
                return
            if not filtered:
                total_rows = (session.current_analysis_result or {}).get('protocol_rows', [])
                if not total_rows:
                    QMessageBox.information(self, "Export", "No protocol rows to export.")
                    return
        else:
            if not self.current_analysis_result:
                QMessageBox.information(self, "Export", "No analysis results to export.")
                return
            rows = self.current_analysis_result.get('protocol_rows', [])
            if not rows:
                QMessageBox.information(self, "Export", "No protocol rows to export.")
                return

            outcome_f = self.proto_outcome_combo.currentText() if hasattr(self, 'proto_outcome_combo') and self.proto_outcome_combo.count() > 0 else "All"
            group_f   = self.proto_group_combo.currentText()   if hasattr(self, 'proto_group_combo') and self.proto_group_combo.count()   > 0 else "All"
            status_f  = self.proto_status_combo.currentText()  if hasattr(self, 'proto_status_combo') and self.proto_status_combo.count()  > 0 else "All"

            filtered = rows
            if outcome_f != "All":
                filtered = [r for r in filtered if r.get('outcome') == outcome_f]
            if group_f != "All":
                filtered = [r for r in filtered if r.get('group') == group_f]
            if status_f != "All":
                filtered = [r for r in filtered if r.get('review_status') == status_f]

        from pathlib import Path as _Path
        default_dir = ""
        if hasattr(self, 'output_path_edit'):
            default_dir = self.output_path_edit.text().strip()
        stem = _Path(self.current_image_path).stem if getattr(self, 'current_image_path', None) else "protocol"
        default_path = str(_Path(default_dir) / f"{stem}_protocol.csv") if default_dir else f"{stem}_protocol.csv"
        dest, _ = QFileDialog.getSaveFileName(
            self, "Export Results CSV", default_path, "CSV Files (*.csv);;All Files (*)"
        )
        if not dest:
            return

        # --- Use the same dynamic column list shown in the table (1:1 parity) ---
        from core.protocol_row_builder import get_protocol_columns
        chart_type = str(self.current_analysis_result.get('chart_type', '')).lower()
        active_cols = get_protocol_columns(chart_type, self.current_analysis_result)
        col_ids = [c[0] for c in active_cols]

        try:
            if not ExportManager.export_protocol_csv(filtered, str(dest), columns=col_ids):
                raise RuntimeError("Header verification failed while exporting protocol CSV")
            self.update_status(f"Results CSV exported: {dest}")
        except Exception as exc:
            QMessageBox.warning(self, "Export Error", f"Failed to export CSV:\n{exc}")

    def _resolve_output_dir(self) -> Optional[Path]:
        raw = ""
        if hasattr(self, "output_path_edit") and self.output_path_edit is not None:
            raw = self.output_path_edit.text().strip()
        if not raw and getattr(self, "output_dir", None):
            raw = str(self.output_dir)
        if not raw and getattr(self, "current_image_path", None):
            raw = str(Path(self.current_image_path).parent)
        return Path(raw) if raw else None

    def _sync_accumulated_table_ui(self) -> str:
        """Update 'Add to table' / 'Update in table' button label and file list table_state."""
        from core.accumulated_table import (
            TABLE_STATE_IN_TABLE,
            TABLE_STATE_MODIFIED,
            TABLE_STATE_NOT_ADDED,
            get_image_table_state,
        )
        out_dir = self._resolve_output_dir()
        if not self.current_analysis_result or out_dir is None:
            if hasattr(self, "add_to_table_btn") and self.add_to_table_btn is not None:
                self.add_to_table_btn.setText("Add to table")
            return TABLE_STATE_NOT_ADDED

        stem = (
            self._get_unique_stem(self.current_image_path)
            if getattr(self, "current_image_path", None) and hasattr(self, "_get_unique_stem")
            else None
        )
        state = get_image_table_state(out_dir, self.current_analysis_result, stem=stem)
        if hasattr(self, "add_to_table_btn") and self.add_to_table_btn is not None:
            if state in (TABLE_STATE_IN_TABLE, TABLE_STATE_MODIFIED):
                self.add_to_table_btn.setText("Update in table")
            else:
                self.add_to_table_btn.setText("Add to table")

        if (
            hasattr(self, "file_list_model")
            and self.file_list_model is not None
            and getattr(self, "current_image_path", None)
        ):
            self.file_list_model.update_file_state(
                str(self.current_image_path),
                table_state=state,
            )
        return state

    def _add_or_update_in_accumulated_table(self) -> bool:
        """Add or update the current image's protocol rows in the accumulated project table."""
        if not self.current_analysis_result:
            QMessageBox.information(self, "Accumulated Table", "No analysis results to add.")
            return False

        if self.current_analysis_result.get("excluded_from_export") or self.current_analysis_result.get("split_into_panels"):
            reply = QMessageBox.question(
                self,
                "Split Parent Image",
                "This image was split into separate child panels and excluded to prevent duplicate rows.\n"
                "Do you still want to add its original unsplit rows to the accumulated table?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return False

        out_dir = self._resolve_output_dir()
        if out_dir is None:
            QMessageBox.warning(self, "Accumulated Table", "Please set an output directory first.")
            return False

        from core.accumulated_table import (
            check_external_csv_modification,
            upsert_image_to_accumulated_table,
        )

        self._update_results_from_gui()
        stem = (
            self._get_unique_stem(self.current_image_path)
            if getattr(self, "current_image_path", None) and hasattr(self, "_get_unique_stem")
            else None
        )

        policy = "overwrite"
        save_as_path = None
        if check_external_csv_modification(out_dir):
            box = QMessageBox(self)
            box.setWindowTitle("External CSV Modification Detected")
            box.setText(
                "accumulated_protocol.csv was modified outside Plot-in.\n"
                "How would you like to proceed?"
            )
            merge_btn = box.addButton("Merge External Changes", QMessageBox.ButtonRole.AcceptRole)
            overwrite_btn = box.addButton("Overwrite", QMessageBox.ButtonRole.DestructiveRole)
            save_as_btn = box.addButton("Save As New...", QMessageBox.ButtonRole.ActionRole)
            cancel_btn = box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            clicked = box.clickedButton()
            if clicked == cancel_btn or clicked is None:
                return False
            elif clicked == merge_btn:
                policy = "merge"
            elif clicked == save_as_btn:
                policy = "save_as_new"
                chosen, _ = QFileDialog.getSaveFileName(
                    self,
                    "Save Accumulated CSV As",
                    str(out_dir / "accumulated_protocol_new.csv"),
                    "CSV Files (*.csv);;All Files (*)",
                )
                if not chosen:
                    return False
                save_as_path = chosen
            else:
                policy = "overwrite"

        try:
            ctx = (
                self.context.data_manager.get_context()
                if hasattr(self, "context") and self.context and getattr(self.context, "data_manager", None)
                else {}
            )
            report = upsert_image_to_accumulated_table(
                out_dir,
                self.current_analysis_result,
                stem=stem,
                context=ctx,
                on_external_change=policy,
                save_as_path=save_as_path,
            )
            self._sync_accumulated_table_ui()
            verb = "Updated" if report["status"] == "updated" else "Added"
            warnings = []
            if report["blank_value_rows"] > 0:
                warnings.append(f"{report['blank_value_rows']} blank/uncalibrated")
            if report["low_confidence_rows"] > 0:
                warnings.append(f"{report['low_confidence_rows']} low-conf")
            warn_suffix = f" (⚠️ {', '.join(warnings)})" if warnings else ""
            self.update_status(
                f"✅ {verb} {report['row_count']} row(s) in accumulated table "
                f"(total: {report['total_table_rows']} rows){warn_suffix}"
            )
            return True
        except Exception as exc:
            QMessageBox.warning(self, "Accumulated Table Error", f"Failed to update accumulated table:\n{exc}")
            return False

    def _mark_reviewed_and_add_to_table(self) -> bool:
        """Mark current image as reviewed, upsert into accumulated table, and advance to next image."""
        if not self.mark_image_reviewed():
            return False
        if not self._add_or_update_in_accumulated_table():
            return False
        self.next_image()
        return True

    def _add_all_reviewed_to_table(self) -> Dict[str, Any]:
        """Batch-add all reviewed images in the output directory to the accumulated table."""
        out_dir = self._resolve_output_dir()
        if out_dir is None:
            QMessageBox.warning(self, "Accumulated Table", "Please set an output directory first.")
            return {"images_added": 0, "images_updated": 0, "total_table_rows": 0}
        from core.accumulated_table import add_all_reviewed_to_accumulated_table
        ctx = (
            self.context.data_manager.get_context()
            if hasattr(self, "context") and self.context and getattr(self.context, "data_manager", None)
            else {}
        )
        report = add_all_reviewed_to_accumulated_table(out_dir, context=ctx)
        self._sync_accumulated_table_ui()
        self.update_status(
            f"✅ Batch table update: {report['images_added']} added, "
            f"{report['images_updated']} updated (total: {report['total_table_rows']} rows)"
        )
        return report

    def schedule_image_update(self):
        """
        Invalidate ALL caches when visibility changes.
        Must clear pixmaps properly to avoid stale displays.
        """
        # Clear base image
        if hasattr(self, 'base_image_with_detections') and self.base_image_with_detections:
            try:
                self._close_pil_image_safely(self.base_image_with_detections)
            except:
                pass
            self.base_image_with_detections = None
        
        # Clear highlight cache
        if hasattr(self, 'highlight_cache'):
            for img in list(self.highlight_cache.values()):
                if img is not None:
                    try:
                        self._close_pil_image_safely(img)
                    except:
                        pass
            self.highlight_cache.clear()

        # Clear current displayed pixmap
        if hasattr(self, 'current_pixmap'):
            self.current_pixmap = None

        # Force Qt to process pending deletions (skipped under pytest to avoid C++ event loop teardown aborts)
        import os
        if "PYTEST_CURRENT_TEST" not in os.environ:
            from PyQt6.QtWidgets import QApplication
            app = QApplication.instance()
            if app is not None:
                try:
                    app.processEvents()
                except Exception:
                    pass

        # Schedule image update
        self.update_timer.start(100)

    def _sync_navigation_bar(self) -> None:
        """Update persistent NavigationBar state in place without recreating widgets."""
        nav = getattr(self, "nav_frame", None)
        if nav is None or not hasattr(nav, "set_state"):
            return
        image_files = getattr(self, "image_files", None) or []
        total = len(image_files)
        idx = int(getattr(self, "current_image_index", -1))
        busy = bool(getattr(self, "is_processing", False))
        can_prev = (total > 0) and (idx > 0)
        can_next = (total > 0) and (0 <= idx < total - 1)
        has_result = getattr(self, "current_analysis_result", None) is not None
        if hasattr(nav, "set_save_enabled"):
            nav.set_save_enabled(has_result)
        nav.set_state(
            index=idx,
            total=total,
            can_prev=can_prev,
            can_next=can_next,
            busy=busy,
        )

    def _setup_navigation_controls(self):
        self._sync_navigation_bar()

    def update_displayed_image(self, highlight_bbox=None, highlight_class=None, force_refresh: bool = False):
        """Update displayed image on detection scene."""
        self._update_scene_display(highlight_bbox, highlight_class)

    def _apply_highlight(self):
        """Apply pending highlight with thread safety."""
        with self._highlight_lock:
            if self._pending_highlight_bbox is not None:
                pending_bbox = self._pending_highlight_bbox
                highlight_class = self._pending_highlight_class
            else:
                pending_bbox = None
                highlight_class = None

            if pending_bbox is None:
                return

            if self.highlighted_bbox == pending_bbox:
                return

            self.highlighted_bbox = pending_bbox
        
        # Update display OUTSIDE lock to avoid deadlock
        self.update_displayed_image(self.highlighted_bbox, highlight_class)

    def _clear_hover_highlight(self):
        """Clear hover highlight with debounce to prevent flicker while moving between fields."""
        with self._highlight_lock:
            if self._pending_highlight_bbox is not None:
                return
            if self.highlighted_bbox is None:
                return
            self.highlighted_bbox = None
        self.update_displayed_image(None, None)

    def on_widget_hover_enter(self, bbox, class_name, event=None):
        """Handle mouse enter with thread-safe state management."""
        with self._highlight_lock:
            # Stop any pending highlight/clear cycle
            self.highlight_timer.stop()
            self.hover_clear_timer.stop()
            
            # Set new pending highlight
            self._pending_highlight_bbox = bbox
            self._pending_highlight_class = class_name
            
            # Start timer
            self.highlight_timer.start(35)  # Short debounce keeps UI stable while moving quickly between entries
    
    def on_widget_hover_leave(self, event=None):
        """Handle mouse leave with delayed cleanup to avoid visual blinking."""
        with self._highlight_lock:
            self.highlight_timer.stop()
            self._pending_highlight_bbox = None
            self._pending_highlight_class = None
            self.hover_clear_timer.stop()
            self.hover_clear_timer.start(110)

    def _flush_widgets_to_result(self, refresh_ui: bool = False) -> None:
        logging.debug("Flushing widgets to result (refresh_ui=%s)...", refresh_ui)
        ocr_edited = False
        for widget_id, widget_info in getattr(self, "analysis_results_widgets", {}).items():
            if not isinstance(widget_info, dict) or 'entry' not in widget_info or 'original_item' not in widget_info:
                continue
            entry = widget_info['entry']
            new_text = entry.text() if hasattr(entry, 'text') else ''
            original_item = widget_info['original_item']

            if widget_info.get('type') == 'bar_label':
                logging.debug("Updating bar_label from '%s' to '%s'", original_item.get('bar_label'), new_text)
                original_item['bar_label'] = new_text
            elif 'shown_text' in widget_info and new_text == widget_info['shown_text']:
                # Untouched entry: nothing to record (see "shown_text" where it is registered).
                continue
            else:
                logging.debug("Updating text from '%s' to '%s'", original_item.get('text'), new_text)
                old_text = original_item.get('text')
                section = widget_info.get('section')
                # Records the edit (text, user_edited_text flag, refreshed numeric value) so it
                # survives Recalibrate and calibration sees the corrected value.
                if mark_user_edit(original_item, new_text):
                    # The element/bar tick labels and the classifier pools hold *copies* of
                    # this label; update them so tables, exports and the Recalibrate merge
                    # see the correction rather than the stale OCR string.
                    sync_edit_to_copies(self.current_analysis_result, original_item, new_text)
                    # Heatmap axis labels are plain strings on the cells (no bbox to match), and
                    # rows already edited in the Results table keep a stale group/label.
                    if section in ("row_label", "col_label"):
                        sync_heatmap_axis_label(self.current_analysis_result, section, old_text, new_text)
                    sync_edit_to_protocol_rows(self.current_analysis_result, old_text, new_text, section)
                    ocr_edited = True
                # The entry now matches what was stored, so "back to the text it was first shown
                # with" is a real edit on the next flush instead of being skipped as untouched.
                widget_info['shown_text'] = new_text

        # An OCR edit just changed the tick/category text on the elements. protocol_rows still
        # hold the old OCR string, and the write-through below would copy that stale "group"
        # straight back over the correction (and Recalibrate would then snapshot the stale text).
        # Rebuild untouched rows from the corrected elements first; rows the user edited in the
        # Results table are preserved by merge_context_into_rows.
        if (ocr_edited and refresh_ui and self.current_analysis_result is not None
                and self.current_analysis_result.get("protocol_rows")
                and hasattr(self, "_refresh_protocol_rows_from_result")):
            self._refresh_protocol_rows_from_result()

        # Results table edits write through live via RowEditService (ADR-015 T-015.3).
        if self.current_analysis_result is not None:
            chart_type = str(self.current_analysis_result.get("chart_type", "")).lower()
            rows = self.current_analysis_result.get("protocol_rows")
            if isinstance(rows, list) and rows:
                elements = self.current_analysis_result.get("elements", [])
                bars = self.current_analysis_result.get("bars", [])
                from visual.row_edit_service import RowEditService
                for idx, r in enumerate(rows):
                    if not isinstance(r, dict):
                        continue
                    el_idx = r.get("element_index")
                    if el_idx is None:
                        el_idx = idx
                        r["element_index"] = el_idx
                    targets = []
                    if isinstance(elements, list) and 0 <= el_idx < len(elements) and isinstance(elements[el_idx], dict):
                        targets.append(elements[el_idx])
                    if isinstance(bars, list) and 0 <= el_idx < len(bars) and isinstance(bars[el_idx], dict) and (not targets or bars[el_idx] is not targets[0]):
                        targets.append(bars[el_idx])
                    for tgt in targets:
                        for field_name in (
                            "value", "group", "outcome", "error_bar_value", "error_bar_type",
                            "percent", "value_x", "value_y", "median", "q1", "q3",
                            "whisker_low", "whisker_high", "outliers"
                        ):
                            if field_name in r:
                                RowEditService._write_field_to_element(tgt, r, chart_type, field_name, r[field_name])
            elif hasattr(self, "data_table") and getattr(self, "data_tab_bindings", None):
                # Fallback for legacy fixtures lacking protocol_rows
                if hasattr(self, "_rebuild_data_bindings_from_table"):
                    self._rebuild_data_bindings_from_table()
                data_edits: List[Dict[str, Any]] = []
                for (row_idx, col_idx), binding in self.data_tab_bindings.items():
                    if not isinstance(binding, dict):
                        continue
                    item = self.data_table.item(row_idx, col_idx)
                    if item is None:
                        continue
                    edit = dict(binding)
                    edit["value"] = item.text()
                    data_edits.append(edit)
                if data_edits:
                    from visual.data_tab_schema import apply_data_tab_edits
                    apply_data_tab_edits(self.current_analysis_result, data_edits)

            from visual.data_tab_schema import build_data_tab_model
            self.current_analysis_result["data_tab_model"] = build_data_tab_model(self.current_analysis_result)
            if refresh_ui and "protocol_rows" not in self.current_analysis_result and hasattr(self, "_refresh_protocol_rows_from_result"):
                self._refresh_protocol_rows_from_result()

    def _update_results_from_gui(self):
        ModernChartAnalysisApp._flush_widgets_to_result(self, refresh_ui=True)

    def _refresh_protocol_rows_from_result(self):
        if not self.current_analysis_result:
            return
        from core.protocol_row_builder import build_protocol_rows, merge_context_into_rows

        context = self.context.data_manager.get_context() or {}
        existing_rows = self.current_analysis_result.get("protocol_rows", [])
        if isinstance(existing_rows, list) and existing_rows:
            rows = merge_context_into_rows(existing_rows, self.current_analysis_result, context)
        else:
            rows = build_protocol_rows(self.current_analysis_result, context)
        session = getattr(self, 'session', None)
        if session is not None:
            session.set_protocol_rows(rows)
        else:
            self.current_analysis_result['protocol_rows'] = rows
        if hasattr(self, 'protocol_table'):
            self._refresh_filter_combos()
            self._apply_protocol_filters()

    @staticmethod
    def _preserve_manual_text_fields(previous: Dict[str, Any], refreshed: Dict[str, Any],
                                     protected_texts: Optional[Iterable[str]] = None) -> None:
        """Carry manually edited element/bar labels over to a re-run result.

        Items are paired by box overlap (see ``match_by_overlap``), not by list position, so a
        detection that appears, disappears or changes order in the re-run cannot shift every
        later label onto the wrong item.

        ``protected_texts`` are the user's own OCR corrections (label overrides). The re-run
        already applied them, so a refreshed field that holds one of them is never replaced by
        the stale pre-recalibration string.
        """
        protected = {t for t in (protected_texts or ()) if isinstance(t, str)}

        def _copy_fields(old_rows: Any, new_rows: Any):
            fields = ("label", "bar_label", "text", "text_label", "row_label", "col_label")
            for old_item, new_item in match_by_overlap(old_rows, new_rows):
                for field in fields:
                    value = old_item.get(field)
                    if new_item.get(field) in protected:
                        continue
                    if isinstance(value, str) and value.strip():
                        new_item[field] = value
                old_tick = old_item.get("tick_label")
                if isinstance(old_tick, dict):
                    old_tick_text = old_tick.get("text")
                    new_tick_now = new_item.get("tick_label")
                    if isinstance(new_tick_now, dict) and new_tick_now.get("text") in protected:
                        continue
                    if isinstance(old_tick_text, str) and old_tick_text.strip():
                        new_tick = new_item.get("tick_label")
                        if not isinstance(new_tick, dict):
                            new_tick = {}
                        new_tick["text"] = old_tick_text
                        new_item["tick_label"] = new_tick

        _copy_fields(previous.get("elements"), refreshed.get("elements"))
        _copy_fields(previous.get("bars"), refreshed.get("bars"))

    def mark_image_reviewed(self) -> bool:
        """Mark the current image as reviewed (ADR-014 T-014.3 / T-014.6)."""
        if not self.current_analysis_result:
            return False
        self.current_analysis_result["review_status"] = "reviewed"
        rows = self.current_analysis_result.get("protocol_rows") or []
        uids = []
        for r in rows:
            if isinstance(r, dict):
                r["review_status"] = "reviewed"
                uid = r.get("_uid") or r.get("row_uid")
                if uid:
                    uids.append(uid)
        if hasattr(self, "_refresh_visible_protocol_rows_by_uid") and uids:
            self._refresh_visible_protocol_rows_by_uid(uids)
        return self._save_analysis_results()

    def _save_analysis_results(self):
        if not self.current_analysis_result:
            QMessageBox.warning(self, "No Data", "No analysis results to save.")
            return False

        session = getattr(self, "session", None)
        if session is not None and "boxes" in getattr(session, "dirty_sources", set()):
            reply = QMessageBox.question(
                self,
                "Unsaved Box Edits",
                "You have unapplied box edits. To save them, click Cancel and press Apply (re-extract) on the canvas editor. Discard box edits and save current table results?",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if reply != QMessageBox.StandardButton.Discard:
                return False
            if getattr(self, "_editor_state", None):
                self._editor_state.clear()
            session.set_source_dirty("boxes", False)
            
        try:
            self._update_results_from_gui()

            output_path = Path(self.output_path_edit.text())
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Resolve unified unique stem incorporating filename, file size, and dimensions
            base_name = self._get_unique_stem(self.current_image_path)
            from visual.file_list_controller import build_image_identity_metadata
            img_size = self.original_pil_image.size if self.original_pil_image is not None else None
            identity_meta = build_image_identity_metadata(
                self.current_image_path,
                unique_stem=base_name,
                image_size=img_size,
            )
            self.current_analysis_result["_image_identity"] = identity_meta
            self.current_analysis_result.setdefault("metadata", {})["image_identity"] = identity_meta
            
            json_path = output_path / f"{base_name}_analysis.json"
            atomic_write_json(json_path, self.current_analysis_result, compact=True)

            # Persist protocol corrections and edited detections sidecars (ADR-014 T-014.2)
            ExportManager.write_protocol_corrections_sidecar(
                self.current_analysis_result, output_path, stem=base_name
            )

            # Rewrite summary sidecar with _image_identity metadata
            try:
                from core.review_summary import build_summary, write_summary
                summary_payload = build_summary(self.current_analysis_result)
                summary_payload["_image_identity"] = identity_meta
                write_summary(output_path / f"{base_name}_summary.json", summary_payload)
            except Exception as sum_err:
                logging.getLogger(__name__).warning("Failed to update summary sidecar: %s", sum_err)

            output_settings = (self.advanced_settings or {}).get('output_settings', {})
            if output_settings.get('save_annotated_image', False):
                try:
                    import cv2
                    annotated_path = output_path / f"{base_name}_annotated.png"
                    img = None
                    if self.original_pil_image is not None:
                        img = cv2.cvtColor(np.array(self.original_pil_image), cv2.COLOR_RGB2BGR)
                    elif self.current_image_path and os.path.exists(self.current_image_path):
                        img = cv2.imread(str(self.current_image_path))
                    if img is not None and hasattr(self, 'context') and self.context:
                        vis_service = getattr(self.context, 'visualization_service', None)
                        if vis_service and hasattr(vis_service, 'save_annotated_image'):
                            vis_service.save_annotated_image(
                                img, self.current_analysis_result, str(annotated_path)
                            )
                except Exception as vis_err:
                    logging.getLogger(__name__).warning("Failed to save annotated image: %s", vis_err)
            
            self.update_status(f"✅ Saved: {os.path.basename(self.current_image_path)}")
            # Update in-memory cache and refresh the file-list button icon.
            self._benchmark_result_cache[str(self.current_image_path)] = str(json_path)
            self._update_file_list_button_cached_state(self.current_image_index, cached=True)

            # Update FileListModel state (ADR-014 T-014.3 / T-017.5b)
            if hasattr(self, "file_list_model") and self.file_list_model is not None:
                from core.review_state import derive_image_state
                from core.review_summary import build_summary
                summary_data = build_summary(self.current_analysis_result)
                threshold = 0.60
                if hasattr(self, "advanced_settings") and isinstance(self.advanced_settings, dict):
                    threshold = self.advanced_settings.get("review_settings", {}).get("low_confidence_threshold", 0.60)
                st = derive_image_state(summary_data, threshold=threshold)
                self.file_list_model.update_file_state(
                    str(self.current_image_path),
                    state=st,
                    confidence=summary_data.get("min_confidence"),
                    is_cached=True,
                )

            self.refresh_low_confidence_tab()
            self._discard_current_draft()
            session = getattr(self, 'session', None)
            if session is not None:
                session.mark_clean()
            return True
            
        except Exception as e:
            error_msg = f"❌ Save error: {str(e)}"
            self.update_status(error_msg)
            QMessageBox.critical(self, "Save Error", error_msg)
            return False

    def save_and_next(self):
        if self._save_analysis_results():
            self.next_image()

    def next_image(self):
        if self.current_image_index < len(self.image_files) - 1:
            self.load_image_by_index(self.current_image_index + 1)
        else:
            QMessageBox.information(self, "Finished", "🎉 Last image processed!")
            self.update_status("🏁 Finished: All images processed")

    def prev_image(self):
        if self.current_image_index > 0:
            self.load_image_by_index(self.current_image_index - 1)
        else:
            self.update_status("ℹ️ This is the first image")

    def recalibrate_scale(self):
        if not self.current_analysis_result:
            QMessageBox.warning(self, "No Data", "No analysis results available.")
            return

        chart_type = str(self.current_analysis_result.get("chart_type", "")).lower()
        cartesian_types = {"bar", "histogram", "line", "scatter", "box", "area"}
        if chart_type not in cartesian_types:
            QMessageBox.information(
                self,
                "Recalibration Disabled",
                f"Recalibration is available only for cartesian charts. Current type: {chart_type or 'unknown'}.",
            )
            return

        if not self.current_image_path:
            QMessageBox.warning(self, "No Image", "No image is currently selected.")
            return

        self.update_status("🔄 Recalibrating scale...")
        self._update_results_from_gui()
        self._pending_recalibration_previous = dict(self.current_analysis_result)
        # Carry the user's OCR corrections into the re-run so a fixed scale label
        # actually feeds calibration instead of being re-OCR'd back to the misread.
        label_overrides = collect_label_overrides(self.current_analysis_result)

        provenance = self.current_analysis_result.get("_provenance")
        if not isinstance(provenance, dict):
            provenance = None

        output_dir = self.output_path_edit.text().strip()
        if not output_dir:
            output_dir = str(self.project_root / "output")

        output_stem = getattr(self, "_unique_stems", {}).get(self.current_image_path)

        if hasattr(self, "_recalibration_thread") and self._recalibration_thread:
            if getattr(self._recalibration_thread, 'isRunning', lambda: False)():
                safely_stop_thread(self._recalibration_thread, timeout_ms=3000, force_terminate=True)
            self._recalibration_thread = None

        thread = ModernAnalysisThread(
            image_path=self.current_image_path,
            conf=self.conf_slider.value() / 10.0,
            output_path=output_dir,
            advanced_settings=self.advanced_settings,
            models_dir=self.models_dir_edit.text().strip(),
            context=self.context,
            provenance=provenance,
            output_stem=output_stem,
            chart_type=chart_type,
            label_overrides=label_overrides or None,
            parent=None,
        )
        callback = getattr(self, '_on_recalibration_complete', lambda res: None)
        thread.analysis_complete.connect(callback)
        thread.status_updated.connect(self.update_status)
        self._recalibration_thread = thread

        from PyQt6.QtCore import QObject
        (thread.run if not isinstance(self, QObject) else thread.start)()
        if not getattr(self, 'isVisible', lambda: False)():
            thread.wait(1000)

    def _on_recalibration_complete(self, refreshed):
        previous_result = getattr(self, '_pending_recalibration_previous', {})
        if refreshed is None or self._is_error_result(refreshed):
            message = refreshed.get("error") if isinstance(refreshed, dict) else "Reprocessing returned no result."
            QMessageBox.critical(self, "Recalibration Failed", str(message))
            self.update_status("❌ Recalibration failed")
            return

        normalized_refreshed = self._normalize_result_for_gui(refreshed)
        self._preserve_manual_text_fields(
            previous_result, normalized_refreshed,
            protected_texts=[o.get("text") for o in collect_label_overrides(previous_result)],
        )
        prev_value_overrides = previous_result.get("value_overrides")
        if isinstance(prev_value_overrides, list) and prev_value_overrides:
            import copy
            normalized_refreshed["value_overrides"] = copy.deepcopy(prev_value_overrides)
        report = (normalized_refreshed.get("metadata") or {}).get("label_overrides")
        override_warning = ""
        if isinstance(report, dict) and report.get("applied", 0) < report.get("requested", 0):
            lost = report["requested"] - report["applied"]
            # Kept until the final status below: setting it here would be overwritten at once.
            override_warning = (
                f"⚠️ {lost} of {report['requested']} corrected label(s) could not be matched after "
                "re-detection and were re-read from the image. Please check them."
            )
        normalized_refreshed["data_tab_model"] = build_data_tab_model(normalized_refreshed)
        self.current_analysis_result = normalized_refreshed
        self._refresh_protocol_rows_from_result()
        outdated_overrides = sum(
            1
            for r in (self.current_analysis_result.get("protocol_rows") or [])
            if isinstance(r, dict) and r.get("_override_outdated")
        )
        if outdated_overrides > 0:
            outdated_msg = (
                f"⚠️ {outdated_overrides} manual value override(s) may be outdated after calibration change."
            )
            override_warning = f"{override_warning}  {outdated_msg}".strip() if override_warning else outdated_msg

        if self.base_image_with_detections:
            self._close_pil_image_safely(self.base_image_with_detections)
            self.base_image_with_detections = None

        self._update_ui_with_results()
        self.update_displayed_image()

        r_squared = None
        scale_info = self.current_analysis_result.get("scale_info", {})
        if isinstance(scale_info, dict):
            r_squared = scale_info.get("r_squared")
        if isinstance(r_squared, (int, float)):
            final_status = f"✅ Recalibrated (R² = {float(r_squared):.4f})"
        else:
            final_status = "✅ Recalibrated"
        self.update_status(f"{final_status}  —  {override_warning}" if override_warning else final_status)

    def resizeEvent(self, event):
        """Handle window resize events to adjust splitter sizes dynamically."""
        super().resizeEvent(event)
        # Only adjust splitters if the UI is fully set up
        if hasattr(self, 'vertical_splitter') and hasattr(self, 'left_panel'):
            # Adjust the main splitter sizes based on window size
            central_widget = self.centralWidget()
            if central_widget:
                available_width = central_widget.width()
                if available_width > 0:
                    if self.sidebar_collapsed:
                        QTimer.singleShot(0, lambda: self._set_main_splitter_sizes([0, available_width]))
                    else:
                        left_width = min(400, max(220, int(available_width * 0.22)))
                        right_width = available_width - left_width
                        if right_width > 0:
                            QTimer.singleShot(0, lambda: self._set_main_splitter_sizes([left_width, right_width]))
            
            # Adjust the vertical splitter as well if needed
            right_panel = None
            for i in range(self.findChild(QSplitter).count() if hasattr(self, 'findChild') else 0):
                w = self.findChild(QSplitter).widget(i)
                if w != self.left_panel:
                    right_panel = w
                    break
            if right_panel:
                available_height = right_panel.height()
                if available_height > 0:
                    top_height = int(available_height * 0.65)  # 65% for image viewer
                    bottom_height = available_height - top_height
                    if top_height > 0 and bottom_height > 0:
                        QTimer.singleShot(0, lambda: self._set_vertical_splitter_sizes([top_height, bottom_height]))
    
    def _set_main_splitter_sizes(self, sizes):
        """Safely set main splitter sizes."""
        if hasattr(self, 'main_splitter_widget') and self.main_splitter_widget:
            self.main_splitter_widget.setSizes(sizes)
            if not self.sidebar_collapsed and sizes and sizes[0] > 32:
                self._sidebar_saved_width = sizes[0]
    
    def _set_vertical_splitter_sizes(self, sizes):
        """Safely set vertical splitter sizes."""
        if hasattr(self, 'vertical_splitter') and self.vertical_splitter:
            self.vertical_splitter.setSizes(sizes)


def main():
    import sys
    import logging

    # Configure logging to file
    _state_root = resolve_state_root()
    ensure_state_dirs(_state_root)
    log_file = _state_root / "analysis.log"
    
    # Get the root logger
    root_logger = logging.getLogger()
    debug_enabled = os.environ.get("CHART_ANALYSIS_DEBUG", "0").strip().lower() in {"1", "true", "yes"}
    default_level = logging.DEBUG if debug_enabled else logging.INFO
    root_logger.setLevel(default_level)

    # Remove any existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Create and add new handlers
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(name)s - %(message)s')
    
    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(default_level)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(default_level)
    stream_handler.setFormatter(formatter)
    root_logger.addHandler(stream_handler)

    if not debug_enabled:
        logging.getLogger("PIL").setLevel(logging.WARNING)
        logging.getLogger("onnxruntime").setLevel(logging.WARNING)

    startup_profile = load_install_profile()
    if startup_profile:
        apply_profile_environment(startup_profile)
        logging.info(
            "Active install profile: %s",
            startup_profile.get("profile_name", startup_profile.get("name", "unknown")),
        )

    logging.info("Root logger configured successfully.")
    
    # Set DPI policies BEFORE creating the application instance
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    
    app = QApplication(sys.argv)

    # PyQt6 aborts the whole process (SIGABRT / "Abort trap: 6") when a
    # Python exception escapes a Qt slot, since there's no safe way for it to
    # propagate back through the C++ call stack. Without a hook, any
    # unexpected error raised while handling a button click, signal, etc.
    # (e.g. a transient import error, a bad file path) crashes the entire
    # application instead of surfacing as a recoverable error. Install a
    # global hook that logs the error and shows a dialog instead.
    def _handle_uncaught_exception(exc_type, exc_value, exc_tb):
        import traceback
        tb_str = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logging.getLogger(__name__).critical("Uncaught exception:\n%s", tb_str)
        try:
            QMessageBox.critical(
                None,
                "Unexpected Error",
                "An unexpected error occurred and was logged:\n\n"
                f"{exc_type.__name__}: {exc_value}\n\n"
                "The application will try to keep running. If this keeps "
                "happening, please check analysis.log and report the issue.",
            )
        except Exception:
            # If even showing the dialog fails, fall back to the default
            # behavior so we don't swallow the error silently.
            sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _handle_uncaught_exception

    app.setApplicationName("Plot-in")
    app.setApplicationVersion("12.0")
    app.setOrganizationName("Plot-in")
    
    app.setStyle('Fusion')
    
    # Initialize service container and context
    config_path = project_root / "config" / "services.json"
    container = create_service_container(config_path)
    context = ApplicationContext(container)
    
    window = ModernChartAnalysisApp(context)
    window.show()
    
    exit_code = 0
    try:
        exit_code = app.exec()
    finally:
        window.cleanup_resources()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
