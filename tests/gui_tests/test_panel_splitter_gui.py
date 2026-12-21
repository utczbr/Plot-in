# -*- coding: utf-8 -*-
"""
Headless PyQt6 GUI tests for PanelSplitterDialog, FileListModel split helpers,
and multi-panel banner / split integration in ModernChartAnalysisApp.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QLabel, QLineEdit, QPushButton

from core.accumulated_table import load_accumulated_manifest, upsert_image_to_accumulated_table
from core.input_resolver import ResolvedAsset
from core.panel_splitter import PanelCropSpec
from visual.file_list_model import FileListModel, FileListRoles
from visual.panel_splitter_dialog import PanelSplitterDialog


def _write_two_panel_png(path: Path) -> Path:
    img = np.full((400, 300, 3), 255, dtype=np.uint8)
    img[20:180, 20:280] = (180, 60, 20)
    img[220:380, 20:280] = (20, 60, 180)
    cv2.imwrite(str(path), img)
    return path


def test_panel_splitter_dialog_proposals_rotation_and_specs(qapp, tmp_path: Path):
    img_path = _write_two_panel_png(tmp_path / "dual.png")
    proposals = [
        {"xyxy": [20, 20, 280, 180], "chart_type": "bar", "conf": 0.9},
        {"xyxy": [20, 220, 280, 380], "chart_type": "bar", "conf": 0.88},
    ]

    dlg = PanelSplitterDialog(img_path, initial_proposals=proposals, is_pdf_backed=True)
    specs = dlg.get_crop_specs()
    assert len(specs) == 2
    assert specs[0].xyxy == (20, 20, 280, 180)
    assert specs[1].xyxy == (20, 220, 280, 380)
    assert dlg.exclude_parent is True
    assert dlg.analyze_immediately is True

    # Rotate 90° CW: 300x400 -> 400x300, boxes rotate cleanly too
    dlg.rotate_view(90)
    assert dlg.view_rotation_deg == 90
    rot_specs = dlg.get_crop_specs()
    assert len(rot_specs) == 2
    # Top panel (20, 20, 280, 180) on 300x400 rotated 90° CW -> (400-180, 20, 400-20, 280) = (220, 20, 380, 280)
    assert rot_specs[0].xyxy == (220, 20, 380, 280)

    # Clear all boxes while rotated -> Apply Rotation returns full rotated image spec
    dlg.clear_boxes()
    full_rot_specs = dlg.get_crop_specs()
    assert len(full_rot_specs) == 1
    assert full_rot_specs[0].xyxy == (0, 0, 400, 300)
    assert dlg._btn_extract.isEnabled() is True

    # Rotate back to 0° with no boxes -> Extract disabled
    dlg.rotate_view(270)
    assert dlg.view_rotation_deg == 0
    assert dlg.get_crop_specs() == []
    assert dlg._btn_extract.isEnabled() is False

    # Add full image box and remove selected
    dlg.add_full_image_box()
    assert len(dlg.get_crop_specs()) == 1
    removed = dlg.remove_selected_boxes()
    assert removed == 1
    assert dlg.get_crop_specs() == []
    dlg.close()


def test_file_list_model_insert_after_and_mark_split(qapp):
    model = FileListModel()
    model.set_files(["/a/p1.png", "/a/p2.png", "/a/p3.png"])

    insert_row = model.insert_files_after("/a/p2.png", ["/out/p2_panel01.png", "/out/p2_panel02.png"])
    assert insert_row == 2
    assert model.rowCount() == 5
    assert model.get_item(1).path == "/a/p2.png"
    assert model.get_item(2).path == "/out/p2_panel01.png"
    assert model.get_item(3).path == "/out/p2_panel02.png"
    assert model.get_item(4).path == "/a/p3.png"
    assert model.index_for_path("/a/p3.png").row() == 4

    assert model.mark_file_split("/a/p2.png", panel_count=2, excluded=True) is True
    idx = model.index(1, 0)
    assert idx.data(Qt.ItemDataRole.DisplayRole) == "[Split] p2.png"
    assert idx.data(FileListRoles.IsSplitRole) is True
    assert "excluded" in idx.data(Qt.ItemDataRole.ToolTipRole).lower()


def test_main_window_apply_panel_split_and_banner(qapp, tmp_path: Path):
    from main_modern import ModernChartAnalysisApp

    parent_img = _write_two_panel_png(tmp_path / "stacked.png")
    out_dir = tmp_path / "output"
    out_dir.mkdir()

    # Build a lightweight shell of ModernChartAnalysisApp without running full __init__
    win = ModernChartAnalysisApp.__new__(ModernChartAnalysisApp)
    win.image_files = [str(parent_img)]
    win._resolved_assets = [
        ResolvedAsset(
            image_path=parent_img,
            source_document=None,
            page_index=None,
            figure_id=None,
        )
    ]
    win._unique_stems = {str(parent_img): "stacked_stem"}
    win.current_image_index = 0
    win.current_image_path = str(parent_img)
    win.file_list_model = FileListModel()
    win.file_list_model.set_files(win.image_files, win._unique_stems)
    win.output_path_edit = QLineEdit(str(out_dir))
    win.multipanel_banner = QFrame()
    win.multipanel_banner_label = QLabel()
    win.split_panels_btn = QPushButton()
    win._dismissed_multipanel_paths = set()
    win.update_status = MagicMock()
    win.highlight_selected_file = MagicMock()
    win._sync_navigation_bar = MagicMock()
    win._sync_accumulated_table_ui = MagicMock()
    win.load_image_by_index = MagicMock()

    # Pre-seed parent cached JSON & accumulated table entry to verify exclusion
    parent_res = {
        "image_file": "stacked.png",
        "chart_type": "bar",
        "review_status": "reviewed",
        "metadata": {
            "detected_panels": [
                {"xyxy": [20, 20, 280, 180], "chart_type": "bar", "conf": 0.9},
                {"xyxy": [20, 220, 280, 380], "chart_type": "bar", "conf": 0.85},
            ]
        },
        "protocol_rows": [
            {"source_file": "stacked.png", "chart_type": "bar", "element_index": 0, "value": 42.0}
        ],
    }
    win.current_analysis_result = parent_res
    (out_dir / "stacked_stem_analysis.json").write_text(json.dumps(parent_res), encoding="utf-8")
    upsert_image_to_accumulated_table(out_dir, parent_res, stem="stacked_stem")
    assert "stacked_stem" in load_accumulated_manifest(out_dir)["entries"]

    # Banner should appear when >=2 detected_panels are present
    win._update_multipanel_banner()
    assert win.multipanel_banner.isHidden() is False
    assert "2 panels" in win.multipanel_banner_label.text()

    # Apply split into 2 panels
    outputs = win._apply_panel_split(
        str(parent_img),
        [
            PanelCropSpec(xyxy=(20, 20, 280, 180)),
            PanelCropSpec(xyxy=(20, 220, 280, 380)),
        ],
        view_rotation_deg=0,
        exclude_parent=True,
        analyze_immediately=True,
    )

    assert len(outputs) == 2
    assert len(win.image_files) == 3
    assert win.image_files[1] == str(outputs[0].image_path)
    assert win.image_files[2] == str(outputs[1].image_path)
    assert win.file_list_model.rowCount() == 3
    assert win.file_list_model.get_item(0).is_split is True
    assert win.multipanel_banner.isHidden() is True

    # Parent removed from accumulated manifest & marked excluded in cached JSON
    assert "stacked_stem" not in load_accumulated_manifest(out_dir)["entries"]
    updated_parent_json = json.loads((out_dir / "stacked_stem_analysis.json").read_text(encoding="utf-8"))
    assert updated_parent_json["excluded_from_export"] is True
    assert len(updated_parent_json["split_into_panels"]) == 2

    # First child panel auto-selected for analysis
    win.load_image_by_index.assert_called_once_with(1)
