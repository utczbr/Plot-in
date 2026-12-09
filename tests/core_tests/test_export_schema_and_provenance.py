"""Step 2 & Step 3 regression tests:
- Export schema preserves Box Plot quartiles/outliers, Heatmap row/col coordinates, calibrated baseline (DP-04), and axis.
- 1:1 round-trip parity between Results tab columns (get_protocol_columns) and single-image CSV export across all chart types (including dual-axis).
- OCR edits, Results-table overrides, and box edits derive review_status='corrected', increment correction_count, populate edit_sources, and unlock image-level 'reviewed' status.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

_src_dir = Path(__file__).resolve().parents[2] / "src"
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

from core.export_manager import ExportManager
from core.label_overrides import (
    mark_user_edit,
    sync_edit_to_copies,
    sync_edit_to_protocol_rows,
    sync_heatmap_axis_label,
)
from core.protocol_row_builder import (
    build_protocol_rows,
    ensure_row_uids,
    get_protocol_columns,
)
from visual.row_edit_service import RowEditService


# ---------------------------------------------------------------------------
# 1. Step 2: Calibrated Baseline (DP-04) and Dual-Axis Routing
# ---------------------------------------------------------------------------

def test_dp04_baseline_value_returns_calibrated_data_value_not_pixels():
    """A baseline at pixel y=605.25 on y = -0.0823*px + 49.8 (~0.0) must export ~0.0, not 605.25."""
    result = {
        "image_file": "dual_bar.png",
        "chart_type": "bar",
        "calibration": {
            "primary": {"scale_type": "linear", "r2": 0.9999, "coeffs": [-0.1, 60.0]},
            "secondary": {"scale_type": "linear", "r2": 0.9995, "coeffs": [-2.0, 1300.0]},
        },
        "baselines": [
            {"axis_id": "y", "value": 600.0},    # primary: -0.1 * 600 + 60 = 0.0
            {"axis_id": "y2", "value": 600.0},   # secondary: -2.0 * 600 + 1300 = 100.0
        ],
        "elements": [
            {"index": 0, "xyxy": [10, 100, 30, 600], "axis": "primary", "value": 50.0},
            {"index": 1, "xyxy": [40, 100, 60, 600], "axis": "secondary", "value": 1100.0},
        ],
    }
    rows = build_protocol_rows(result)
    assert len(rows) == 2
    assert rows[0]["axis"] == "primary"
    assert rows[0]["baseline_value"] == pytest.approx(0.0)
    assert rows[1]["axis"] == "secondary"
    assert rows[1]["baseline_value"] == pytest.approx(100.0)


def test_dp04_uncalibrated_or_pixel_fallback_baseline_is_none():
    """When calibration failed or value_is_pixels is True, baseline_value must be None (never raw pixels)."""
    result = {
        "image_file": "uncal.png",
        "chart_type": "bar",
        "calibration": {"primary": None},
        "baselines": [{"axis_id": "y", "value": 450.0}],
        "elements": [
            {"index": 0, "xyxy": [10, 100, 30, 450], "estimated_value": 350.0, "value_is_pixels": True},
        ],
    }
    rows = build_protocol_rows(result)
    assert rows[0]["value"] is None
    assert rows[0]["baseline_value"] is None


# ---------------------------------------------------------------------------
# 2. Step 2: Exporter Preserves Box Plot, Heatmap, and Dual-Axis Columns
# ---------------------------------------------------------------------------

def test_union_exporter_preserves_box_plot_quartiles_and_outliers(tmp_path):
    result = {
        "image_file": "box.png",
        "chart_type": "box",
        "elements": [
            {
                "index": 0,
                "xyxy": [10, 20, 40, 180],
                "tick_label": {"text": "Treated"},
                "whisker_low": 1.5,
                "q1": 3.25,
                "median": 5.0,
                "q3": 7.75,
                "whisker_high": 9.5,
                "outliers": [0.2, 12.4],
                "confidence": 0.92,
            }
        ],
    }
    rows = build_protocol_rows(result)
    out_csv = tmp_path / "union_box.csv"
    assert ExportManager.export_protocol_csv(rows, str(out_csv)) is True

    with open(out_csv, "r", encoding="utf-8") as f:
        written = list(csv.DictReader(f))
    assert len(written) == 1
    r = written[0]
    assert float(r["whisker_low"]) == pytest.approx(1.5)
    assert float(r["q1"]) == pytest.approx(3.25)
    assert float(r["median"]) == pytest.approx(5.0)
    assert float(r["q3"]) == pytest.approx(7.75)
    assert float(r["whisker_high"]) == pytest.approx(9.5)
    assert r["outliers_str"] == "0.2, 12.4"


def test_union_exporter_preserves_heatmap_row_and_col_labels(tmp_path):
    result = {
        "image_file": "heatmap.png",
        "chart_type": "heatmap",
        "elements": [
            {
                "index": 0,
                "bbox": [10, 10, 30, 30],
                "row_label": "BRCA1",
                "col_label": "Control",
                "value": 2.75,
                "confidence": 0.99,
            }
        ],
    }
    rows = build_protocol_rows(result)
    out_csv = tmp_path / "union_heatmap.csv"
    assert ExportManager.export_protocol_csv(rows, str(out_csv)) is True

    with open(out_csv, "r", encoding="utf-8") as f:
        written = list(csv.DictReader(f))
    assert len(written) == 1
    r = written[0]
    assert r["row_label"] == "BRCA1"
    assert r["col_label"] == "Control"
    assert float(r["value"]) == pytest.approx(2.75)


@pytest.mark.parametrize("chart_type,elements", [
    ("bar", [{"index": 0, "xyxy": [0, 0, 10, 20], "value": 4.2, "tick_label": {"text": "G1"}}]),
    ("dual_bar", [
        {"index": 0, "xyxy": [0, 0, 10, 20], "value": 4.2, "axis": "primary", "tick_label": {"text": "G1"}},
        {"index": 1, "xyxy": [20, 0, 30, 20], "value": 85.0, "axis": "secondary", "tick_label": {"text": "G1"}},
    ]),
    ("line", [{"index": 0, "bbox": [0, 0, 5, 5], "value": 1.1, "x_value": 2020.0}]),
    ("scatter", [{"index": 0, "bbox": [0, 0, 5, 5], "x": 3.5, "y": 7.2}]),
    ("box", [{"index": 0, "xyxy": [0, 0, 10, 50], "whisker_low": 1.0, "q1": 2.0, "median": 3.0, "q3": 4.0, "whisker_high": 5.0, "outliers": [9.0]}]),
    ("pie", [{"index": 0, "xyxy": [0, 0, 50, 50], "label": "S1", "value": 0.25}]),
    ("heatmap", [{"index": 0, "bbox": [0, 0, 20, 20], "row_label": "R1", "col_label": "C1", "value": 0.8}]),
])
def test_single_image_export_has_1_to_1_parity_with_results_table_columns(chart_type, elements, tmp_path):
    actual_ct = "bar" if chart_type == "dual_bar" else chart_type
    result = {"image_file": f"{chart_type}.png", "chart_type": actual_ct, "elements": elements}
    rows = build_protocol_rows(result)
    result["protocol_rows"] = rows

    table_cols = [c[0] for c in get_protocol_columns(actual_ct, result)]
    if chart_type == "dual_bar":
        assert "axis" in table_cols
    else:
        assert "axis" not in table_cols

    out_csv = tmp_path / f"{chart_type}_single.csv"
    assert ExportManager.export_protocol_csv(rows, str(out_csv), columns=table_cols) is True

    with open(out_csv, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        data_rows = list(reader)

    assert header == table_cols
    assert len(data_rows) == len(rows)
    for row_dict, csv_row in zip(rows, data_rows):
        for col_id, cell_str in zip(table_cols, csv_row):
            expected = "" if row_dict.get(col_id) is None else str(row_dict.get(col_id, ""))
            assert cell_str == expected


# ---------------------------------------------------------------------------
# 3. Step 3: Derive Status and Provenance (OCR Edits, Value Overrides, Box Edits)
# ---------------------------------------------------------------------------

def test_ocr_tick_edit_derives_corrected_status_and_tracks_provenance(tmp_path):
    box = [10, 300, 60, 310]
    det = {"text": "Cntrl", "xyxy": list(box), "label_type": "tick_label"}
    bar = {
        "index": 0,
        "xyxy": [10, 50, 60, 250],
        "value": 15.0,
        "estimated_value": 15.0,
        "tick_label": {"text": "Cntrl", "bbox": list(box)},
        "confidence": 0.9,
    }
    result = {
        "image_file": "bar_ocr.png",
        "chart_type": "bar",
        "review_status": "reviewed",  # explicit reviewed status before edit
        "detections": {"axis_labels": [det]},
        "elements": [bar],
        "bars": [bar],
    }
    result["protocol_rows"] = build_protocol_rows(result)
    ensure_row_uids(result["protocol_rows"])

    # 1. Perform OCR edit: "Cntrl" -> "Control"
    old_text = det["text"]
    assert mark_user_edit(det, "Control") is True
    sync_edit_to_copies(result, det, "Control")
    assert sync_edit_to_protocol_rows(result, old_text, "Control", section="tick_label") == 1

    row = result["protocol_rows"][0]
    assert row["group"] == "Control"
    assert row["review_status"] == "corrected"
    assert row["correction_count"] == 1
    assert row["edit_sources"] == "ocr_edit"
    assert row["_original"]["group"] == "Cntrl"
    # Image-level 'reviewed' status must be invalidated by the post-review edit
    assert result["review_status"] is None

    # 2. Also override value in Results table -> both sources tracked, count = 2
    RowEditService.apply(result, row["_uid"], "value", 20.0)
    assert row["review_status"] == "corrected"
    assert row["correction_count"] == 2
    assert row["edit_sources"] == "ocr_edit,value_override"

    # 3. Sidecar and CSV include correction_count and edit_sources
    sidecar_path = ExportManager.write_protocol_corrections_sidecar(result, tmp_path, stem="bar_ocr")
    assert sidecar_path is not None
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert payload["rows"][0]["correction_count"] == 2
    assert payload["rows"][0]["edit_sources"] == "ocr_edit,value_override"

    # 4. Revert value back to 15.0 -> leaves only ocr_edit (count = 1)
    RowEditService.apply(result, row["_uid"], "value", 15.0)
    assert row["review_status"] == "corrected"
    assert row["correction_count"] == 1
    assert row["edit_sources"] == "ocr_edit"

    # 5. Revert OCR tick back to "Cntrl" -> returns row to 'auto', count = 0, edit_sources = ''
    assert mark_user_edit(det, "Cntrl") is True
    sync_edit_to_copies(result, det, "Cntrl")
    assert sync_edit_to_protocol_rows(result, "Control", "Cntrl", section="tick_label") == 1
    assert row["review_status"] == "auto"
    assert row["correction_count"] == 0
    assert row["edit_sources"] == ""
    assert row.get("_original") is None


def test_heatmap_ocr_edit_derives_corrected_status_and_reverts_cleanly():
    cell = {
        "index": 0,
        "type": "heatmap_cell",
        "bbox": [0, 0, 20, 20],
        "row_label": "Gene A",
        "col_label": "T1",
        "value": 1.5,
    }
    result = {
        "image_file": "hm.png",
        "chart_type": "heatmap",
        "review_status": "reviewed",
        "elements": [cell],
    }
    result["protocol_rows"] = build_protocol_rows(result)

    sync_heatmap_axis_label(result, "row_label", "Gene A", "BRCA1")
    assert sync_edit_to_protocol_rows(result, "Gene A", "BRCA1", section="row_label") == 1

    row = result["protocol_rows"][0]
    assert row["row_label"] == "BRCA1"
    assert row["review_status"] == "corrected"
    assert row["correction_count"] == 1
    assert row["edit_sources"] == "ocr_edit"
    assert result["review_status"] is None

    # Revert back to "Gene A"
    sync_heatmap_axis_label(result, "row_label", "BRCA1", "Gene A")
    assert sync_edit_to_protocol_rows(result, "BRCA1", "Gene A", section="row_label") == 1
    assert row["review_status"] == "auto"
    assert row["correction_count"] == 0
    assert row["edit_sources"] == ""
    assert row.get("_original") is None


def test_coupled_mirror_fields_count_as_single_logical_correction():
    """Editing value_x (mirrors group), pie percent (mirrors value), or box outliers_str (mirrors outliers) counts as 1 edit."""
    # Scatter value_x -> group
    scatter_res = {
        "chart_type": "scatter",
        "elements": [{"index": 0, "bbox": [0, 0, 5, 5], "x": 1.0, "y": 2.0}],
    }
    scatter_res["protocol_rows"] = build_protocol_rows(scatter_res)
    ensure_row_uids(scatter_res["protocol_rows"])
    s_row = scatter_res["protocol_rows"][0]
    RowEditService.apply(scatter_res, s_row["_uid"], "value_x", 5.0)
    assert s_row["correction_count"] == 1
    assert s_row["edit_sources"] == "value_override"

    # Pie percent -> value
    pie_res = {
        "chart_type": "pie",
        "elements": [{"index": 0, "xyxy": [0, 0, 20, 20], "label": "A", "value": 0.25}],
    }
    pie_res["protocol_rows"] = build_protocol_rows(pie_res)
    ensure_row_uids(pie_res["protocol_rows"])
    p_row = pie_res["protocol_rows"][0]
    RowEditService.apply(pie_res, p_row["_uid"], "percent", 50.0)
    assert p_row["correction_count"] == 1
    assert p_row["edit_sources"] == "value_override"
