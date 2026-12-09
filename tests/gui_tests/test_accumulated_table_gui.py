"""GUI tests for Step 4: read-only Data tab (`data_table`) and Two-Button Accumulated Table UI."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")
from PyQt6.QtCore import Qt  # noqa: E402

_src_dir = Path(__file__).resolve().parents[2] / "src"
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

from core.accumulated_table import (  # noqa: E402
    ACCUMULATED_CSV_FILENAME,
    ACCUMULATED_MANIFEST_FILENAME,
)
from tests.core_tests.test_accumulated_table_workflow import _make_bar_result  # noqa: E402


def test_gui_data_table_is_readonly_and_add_button_toggles_to_update(window_factory, tmp_path):
    window = window_factory()
    window.output_path_edit.setText(str(tmp_path))
    window.current_image_path = str(tmp_path / "bar_1.png")
    window.current_analysis_result = _make_bar_result("bar_1.png", values=(10.0, 20.0))

    window._populate_data_tab()
    window._populate_protocol_tab()

    # 1. Every cell in data_table must be read-only (no ItemIsEditable flag)
    assert window.data_table.rowCount() == 2
    for r in range(window.data_table.rowCount()):
        for c in range(window.data_table.columnCount()):
            item = window.data_table.item(r, c)
            assert item is not None
            assert not bool(item.flags() & Qt.ItemFlag.ItemIsEditable)

    # 2. Two-button workflow: starts as "Add to table" + "Export this image"
    assert window.add_to_table_btn.text() == "Add to table"
    assert window.export_image_csv_btn.text() == "Export this image"

    # 3. Click "Add to table" -> toggles button to "Update in table" and writes accumulated_protocol.csv
    assert window._add_or_update_in_accumulated_table() is True
    assert window.add_to_table_btn.text() == "Update in table"
    assert (tmp_path / ACCUMULATED_CSV_FILENAME).is_file()
    assert (tmp_path / ACCUMULATED_MANIFEST_FILENAME).is_file()
