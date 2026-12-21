# -*- coding: utf-8 -*-
"""
Core tests for multi-panel detection proposals, 90° rotation + bbox transforms,
high-DPI PDF sub-rectangle re-rendering, provenance inheritance, and accumulated-table
exclusion of split parent images.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from core.accumulated_table import (
    ACCUMULATED_CSV_FILENAME,
    ACCUMULATED_MANIFEST_FILENAME,
    add_all_reviewed_to_accumulated_table,
    load_accumulated_manifest,
    remove_image_from_accumulated_table,
    upsert_image_to_accumulated_table,
)
from core.ensemble_classifier import WeightedChartClassifier
from core.input_resolver import ResolvedAsset, asset_provenance_dict
from core.panel_splitter import (
    PanelCropSpec,
    map_crop_to_pdf_rect,
    materialize_panel_crops,
    propose_panels_from_detections,
    render_pdf_subrect,
    rotate_bbox_90,
    rotate_image_90,
)


def _make_two_panel_image(path: Path, width: int = 400, height: int = 600) -> Path:
    """Create a synthetic image with distinct top (blue) and bottom (red) panels."""
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    # Top panel: BGR blue
    img[20:260, 30:370] = (200, 40, 20)
    # Bottom panel: BGR red
    img[320:560, 30:370] = (20, 40, 220)
    cv2.imwrite(str(path), img)
    return path


def test_propose_panels_nms_sorting_and_padding():
    dets = [
        # Bottom panel detected first with two overlapping class predictions
        {"xyxy": [40, 330, 360, 550], "cls": 1, "conf": 0.90},
        {"xyxy": [42, 332, 358, 548], "cls": 5, "conf": 0.72},  # Duplicate -> suppressed by NMS
        # Top panel
        {"xyxy": [40, 30, 360, 250], "cls": 1, "conf": 0.85},
        # Noise / tiny box -> filtered out
        {"xyxy": [5, 5, 20, 20], "cls": 1, "conf": 0.95},
        # Below confidence threshold -> filtered out
        {"xyxy": [100, 100, 300, 200], "cls": 1, "conf": 0.10},
    ]
    proposals = propose_panels_from_detections(
        dets, img_shape=(600, 400, 3), conf_threshold=0.25, padding=10
    )
    assert len(proposals) == 2
    # Sorted top-to-bottom
    assert proposals[0]["xyxy"] == [30, 20, 370, 260]
    assert proposals[1]["xyxy"] == [30, 320, 370, 560]
    assert proposals[0]["chart_type"] == "bar"
    assert proposals[1]["chart_type"] == "bar"


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_rotate_image_and_bbox_roundtrip(angle: int):
    # Create an asymmetric image with a single green rectangle at (20, 40, 120, 90)
    w, h = 200, 140
    img = np.zeros((h, w, 3), dtype=np.uint8)
    box = (20, 40, 120, 90)
    img[box[1]:box[3], box[0]:box[2]] = (0, 255, 0)

    rot_img = rotate_image_90(img, angle)
    rot_box = rotate_bbox_90(box, w, h, angle)

    # Every pixel inside rot_box in rot_img must be green, and area matches exactly
    rx1, ry1, rx2, ry2 = rot_box
    crop = rot_img[ry1:ry2, rx1:rx2]
    assert crop.size > 0
    assert np.all(crop[:, :, 1] == 255)
    assert (rx2 - rx1) * (ry2 - ry1) == (box[2] - box[0]) * (box[3] - box[1])

    # Inverse rotation maps rot_box back to original box
    inv_angle = (360 - angle) % 360
    rh, rw = rot_img.shape[:2]
    back_box = rotate_bbox_90(rot_box, rw, rh, inv_angle)
    assert back_box == box


def test_materialize_native_panel_crops_and_rotation(tmp_path: Path):
    parent = _make_two_panel_image(tmp_path / "figure_ab.png")
    out_dir = tmp_path / "output"

    specs = [
        PanelCropSpec(xyxy=(30, 20, 370, 260), chart_type="bar"),
        PanelCropSpec(xyxy=(30, 320, 370, 560), chart_type="line"),
    ]
    outputs = materialize_panel_crops(parent, specs, out_dir)
    assert len(outputs) == 2
    assert all(o.image_path.is_file() for o in outputs)
    assert outputs[0].rendered_from_pdf is False
    assert outputs[0].provenance["parent_image"] == str(parent)
    assert outputs[0].provenance["panel_index"] == 1
    assert outputs[0].provenance["panel_total"] == 2
    assert outputs[0].provenance["crop_bbox"] == [30, 20, 370, 260]

    # Verify panel 1 is blue and panel 2 is red
    p1 = cv2.imread(str(outputs[0].image_path))
    p2 = cv2.imread(str(outputs[1].image_path))
    assert p1.shape[:2] == (240, 340)
    assert p2.shape[:2] == (240, 340)
    assert int(p1[100, 100, 0]) == 200  # Blue channel
    assert int(p2[100, 100, 2]) == 220  # Red channel

    # Full-image rotation (90° CW): 400x600 -> 600x400
    rot_outputs = materialize_panel_crops(
        parent,
        [PanelCropSpec(xyxy=(0, 0, 600, 400))],
        out_dir,
        view_rotation_deg=90,
    )
    assert len(rot_outputs) == 1
    rot_img = cv2.imread(str(rot_outputs[0].image_path))
    assert rot_img.shape[:2] == (400, 600)
    assert rot_outputs[0].rotation_deg == 90
    assert rot_outputs[0].provenance["rotation_deg"] == 90


def test_materialize_pdf_backed_panel_rerenders_high_dpi(tmp_path: Path):
    fitz = pytest.importorskip("fitz")

    # Build a crisp synthetic vector PDF with two panels on page 1 (200x300 pt)
    pdf_path = tmp_path / "vector_fig.pdf"
    doc = fitz.open()
    page = doc.new_page(width=200, height=300)
    # Top panel (blue)
    page.draw_rect(fitz.Rect(10, 10, 190, 140), color=(0, 0, 1), fill=(0.1, 0.2, 0.9))
    # Bottom panel (red)
    page.draw_rect(fitz.Rect(10, 160, 190, 290), color=(1, 0, 0), fill=(0.9, 0.2, 0.1))
    doc.save(str(pdf_path))
    doc.close()

    # Simulate a low-res (100 DPI) rendered parent image: 200x300 pt -> ~278x417 px
    low_res_parent = tmp_path / "vector_fig_page01_fig01.png"
    low_bgr = render_pdf_subrect(pdf_path, 1, (0, 0, 200, 300), dpi=100)
    assert low_bgr is not None
    cv2.imwrite(str(low_res_parent), low_bgr)
    lh, lw = low_bgr.shape[:2]

    parent_prov = {
        "source_document": str(pdf_path),
        "page_index": 1,
        "figure_id": "vector_fig_p001_f01",
        "pdf_rect": [0.0, 0.0, 200.0, 300.0],
    }

    # Crop top half in low-res pixel coords; materialize at 350 DPI -> should be ~3.5x larger!
    outputs = materialize_panel_crops(
        low_res_parent,
        [PanelCropSpec(xyxy=(0, 0, lw, lh // 2))],
        tmp_path / "out",
        parent_provenance=parent_prov,
        high_res_pdf_dpi=350,
    )
    assert len(outputs) == 1
    out = outputs[0]
    assert out.rendered_from_pdf is True
    assert out.provenance["source_document"] == str(pdf_path)
    assert out.provenance["page_index"] == 1
    assert out.provenance["figure_id"] == "vector_fig_p001_f01_p01"
    assert out.provenance["render_dpi"] == 350

    hi_bgr = cv2.imread(str(out.image_path))
    assert hi_bgr is not None
    # High-DPI crop should be ~3.5x wider than the low-res parent
    assert hi_bgr.shape[1] > lw * 3.0


def test_map_crop_to_pdf_rect_accuracy():
    sub = map_crop_to_pdf_rect((100, 50, 300, 250), (400, 500), (20.0, 40.0, 220.0, 290.0))
    assert sub == pytest.approx((70.0, 65.0, 170.0, 165.0))


def test_remove_parent_and_skip_split_parents_in_accumulated_table(tmp_path: Path):
    out_dir = tmp_path / "output"
    parent_result = {
        "image_file": "multi.png",
        "chart_type": "bar",
        "review_status": "reviewed",
        "protocol_rows": [
            {"source_file": "multi.png", "chart_type": "bar", "element_index": 0, "group": "A", "value": 99.0},
        ],
    }
    child_result = {
        "image_file": "multi_panel01.png",
        "chart_type": "bar",
        "review_status": "reviewed",
        "protocol_rows": [
            {"source_file": "multi_panel01.png", "chart_type": "bar", "element_index": 0, "group": "A", "value": 2.18},
        ],
    }

    upsert_image_to_accumulated_table(out_dir, parent_result, stem="multi_stem")
    upsert_image_to_accumulated_table(out_dir, child_result, stem="child_stem")
    assert len(load_accumulated_manifest(out_dir)["entries"]) == 2

    # Remove split parent from accumulated table
    rem = remove_image_from_accumulated_table(out_dir, "multi_stem")
    assert rem["removed"] is True
    assert rem["total_table_rows"] == 1
    manifest = load_accumulated_manifest(out_dir)
    assert "multi_stem" not in manifest["entries"]
    assert "child_stem" in manifest["entries"]

    csv_text = (out_dir / ACCUMULATED_CSV_FILENAME).read_text(encoding="utf-8")
    assert "multi_panel01.png" in csv_text
    assert "99.0" not in csv_text

    # Batch-add reviewed must skip parent JSON marked excluded_from_export / split_into_panels
    parent_result["excluded_from_export"] = True
    parent_result["split_into_panels"] = ["multi_panel01.png"]
    (out_dir / "multi_stem_analysis.json").write_text(json.dumps(parent_result), encoding="utf-8")
    (out_dir / "child_stem_analysis.json").write_text(json.dumps(child_result), encoding="utf-8")

    batch_rep = add_all_reviewed_to_accumulated_table(out_dir)
    assert batch_rep["total_table_rows"] == 1
    assert "multi_stem" not in load_accumulated_manifest(out_dir)["entries"]


def test_weighted_chart_classifier_records_detected_panels():
    WeightedChartClassifier.clear_cache()
    mock_mm = MagicMock()
    mock_mm._models = {"type_detect": object()}
    mock_mm.get_model.side_effect = lambda name: object() if name == "type_detect" else None

    def fake_infer(model, img, conf_thresh, class_map, **kwargs):
        return [
            {"xyxy": [20, 20, 380, 260], "cls": 1, "conf": 0.91},
            {"xyxy": [20, 310, 380, 560], "cls": 1, "conf": 0.88},
        ]

    clf = WeightedChartClassifier(mock_mm, infer_func=fake_infer)
    img = np.zeros((600, 400, 3), dtype=np.uint8)
    types, score = clf.classify_image_with_conf(img)
    assert types[0] == "bar"
    assert score > 0.5
    assert len(clf.last_detected_panels) == 2


def test_asset_provenance_dict_backwards_compat_and_extra_fields():
    # Standard PDF asset without pdf_rect/extra_provenance keeps exact 3-key shape
    plain_pdf = ResolvedAsset(
        image_path=Path("/tmp/f.png"),
        source_document="/doc.pdf",
        page_index=2,
        figure_id="doc_p002_f01",
    )
    assert asset_provenance_dict(plain_pdf) == {
        "source_document": "/doc.pdf",
        "page_index": 2,
        "figure_id": "doc_p002_f01",
    }

    # Child panel with pdf_rect + extra_provenance preserves all JSON-safe metadata
    child = ResolvedAsset(
        image_path=Path("/tmp/f_panel01.png"),
        source_document="/doc.pdf",
        page_index=2,
        figure_id="doc_p002_f01_p01",
        pdf_rect=(10.0, 20.0, 110.0, 120.0),
        extra_provenance={"panel_index": 1, "rotation_deg": 90},
    )
    prov = asset_provenance_dict(child)
    assert prov["pdf_rect"] == [10.0, 20.0, 110.0, 120.0]
    assert prov["panel_index"] == 1
    assert prov["rotation_deg"] == 90


def test_unicode_path_panel_crop_safe_for_windows_macos_linux(tmp_path: Path):
    """Ensure reading and writing cropped panels works on non-ASCII Unicode paths."""
    from core.panel_splitter import read_image_bgr, write_image_png

    unicode_dir = tmp_path / "Gráficos_ção"
    unicode_dir.mkdir(parents=True, exist_ok=True)
    parent = unicode_dir / "figura_painéis_αβ.png"
    img = np.full((300, 200, 3), 255, dtype=np.uint8)
    img[20:140, 20:180] = (10, 180, 90)
    assert write_image_png(parent, img) is True

    outputs = materialize_panel_crops(
        parent,
        [PanelCropSpec(xyxy=(20, 20, 180, 140))],
        unicode_dir / "saída",
    )
    assert len(outputs) == 1
    assert outputs[0].image_path.is_file()
    loaded = read_image_bgr(outputs[0].image_path)
    assert loaded is not None
    assert loaded.shape[:2] == (120, 160)
    assert int(loaded[50, 50, 1]) == 180

