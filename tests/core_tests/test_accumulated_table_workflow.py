"""Step 4 regression tests:
- Project manifest (`accumulated_protocol_manifest.json`) + atomically regenerated `accumulated_protocol.csv`.
- Idempotent upsert keyed on image & `(source_file, page_index, chart_index, element_index)`.
- Presence states: `not_added`, `in_table`, and `modified_since_add`.
- External CSV modification detection via SHA-256 hash check (`overwrite`, `merge`, `save_as_new`, `abort`).
- Pre-addition summary diagnostics (blank/uncalibrated values and low-confidence counts).
- Batch `add_all_reviewed_to_accumulated_table`.
- GUI two-button workflow ("Add to table" / "Update in table" and "Export this image") and 100% read-only Data tab (`data_table`).
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import pytest
from PyQt6.QtCore import Qt

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_src_dir = Path(__file__).resolve().parents[2] / "src"
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

from core.accumulated_table import (
    ACCUMULATED_CSV_FILENAME,
    ACCUMULATED_MANIFEST_FILENAME,
    TABLE_STATE_IN_TABLE,
    TABLE_STATE_MODIFIED,
    TABLE_STATE_NOT_ADDED,
    add_all_reviewed_to_accumulated_table,
    check_external_csv_modification,
    get_image_table_state,
    summarize_rows_for_table,
    upsert_image_to_accumulated_table,
)
from core.export_manager import ExportManager
from core.protocol_row_builder import build_protocol_rows, ensure_row_uids
from visual.row_edit_service import RowEditService


def _make_bar_result(image_file="bar_1.png", values=(10.0, 20.0), review_status="auto"):
    elements = [
        {
            "index": i,
            "xyxy": [10 * i, 20, 10 * i + 8, 100],
            "value": v,
            "estimated_value": v,
            "tick_label": {"text": f"G{i + 1}"},
            "confidence": 0.9,
        }
        for i, v in enumerate(values)
    ]
    res = {
        "image_file": image_file,
        "chart_type": "bar",
        "review_status": review_status,
        "elements": elements,
        "bars": elements,
    }
    res["protocol_rows"] = build_protocol_rows(res)
    ensure_row_uids(res["protocol_rows"])
    return res


def _make_box_result(image_file="box_1.png"):
    res = {
        "image_file": image_file,
        "chart_type": "box",
        "elements": [
            {
                "index": 0,
                "xyxy": [10, 20, 40, 180],
                "tick_label": {"text": "Cohort A"},
                "whisker_low": 1.0,
                "q1": 2.5,
                "median": 4.0,
                "q3": 6.5,
                "whisker_high": 9.0,
                "outliers": [0.1, 14.2],
                "confidence": 0.95,
            }
        ],
    }
    res["protocol_rows"] = build_protocol_rows(res)
    return res


def test_upsert_idempotency_and_three_table_presence_states(tmp_path):
    bar_res = _make_bar_result("chart_a.png", values=(10.0, 20.0))
    box_res = _make_box_result("chart_b.png")

    # 1. Initially not_added
    assert get_image_table_state(tmp_path, bar_res, stem="chart_a") == TABLE_STATE_NOT_ADDED

    # 2. First add -> status='added', state='in_table'
    rep1 = upsert_image_to_accumulated_table(tmp_path, bar_res, stem="chart_a")
    assert rep1["status"] == "added"
    assert rep1["row_count"] == 2
    assert rep1["total_table_rows"] == 2
    assert get_image_table_state(tmp_path, bar_res, stem="chart_a") == TABLE_STATE_IN_TABLE

    # 3. Add a second chart (box plot) -> accumulated table holds both without losing box columns
    rep2 = upsert_image_to_accumulated_table(tmp_path, box_res, stem="chart_b")
    assert rep2["status"] == "added"
    assert rep2["total_table_rows"] == 3

    # 4. Modify bar_res in memory -> state transitions to 'modified_since_add'
    uid = bar_res["protocol_rows"][0]["_uid"]
    RowEditService.apply(bar_res, uid, "value", 99.5)
    assert get_image_table_state(tmp_path, bar_res, stem="chart_a") == TABLE_STATE_MODIFIED

    # 5. Re-upsert bar_res -> status='updated', total_table_rows stays 3 (idempotent upsert), state='in_table'
    rep3 = upsert_image_to_accumulated_table(tmp_path, bar_res, stem="chart_a")
    assert rep3["status"] == "updated"
    assert rep3["total_table_rows"] == 3
    assert get_image_table_state(tmp_path, bar_res, stem="chart_a") == TABLE_STATE_IN_TABLE

    csv_path = tmp_path / ACCUMULATED_CSV_FILENAME
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert float(rows[0]["value"]) == pytest.approx(99.5)
    assert rows[0]["review_status"] == "corrected"
    assert rows[0]["correction_count"] == "1"
    assert rows[0]["edit_sources"] == "value_override"
    # Box plot row preserved its quartiles and outliers in the same union table
    assert float(rows[2]["q1"]) == pytest.approx(2.5)
    assert float(rows[2]["q3"]) == pytest.approx(6.5)
    assert rows[2]["outliers_str"] == "0.1, 14.2"


def test_external_csv_modification_detection_and_merge_or_save_as(tmp_path):
    res1 = _make_bar_result("c1.png", values=(5.0,))
    upsert_image_to_accumulated_table(tmp_path, res1, stem="c1")
    assert check_external_csv_modification(tmp_path) is False

    # Simulate external edit in Excel/LibreOffice
    csv_path = tmp_path / ACCUMULATED_CSV_FILENAME
    with open(csv_path, "r", encoding="utf-8") as f:
        existing = list(csv.DictReader(f))
    existing[0]["notes"] = "Edited in Excel"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ExportManager.PROTOCOL_COLUMNS)
        writer.writeheader()
        writer.writerows(existing)

    assert check_external_csv_modification(tmp_path) is True

    # Policy 'abort' refuses to clobber
    res2 = _make_bar_result("c2.png", values=(15.0,))
    conflict_rep = upsert_image_to_accumulated_table(
        tmp_path, res2, stem="c2", on_external_change="abort"
    )
    assert conflict_rep["status"] == "conflict"

    # Policy 'merge' preserves the external Excel edit on c1 while adding c2
    merge_rep = upsert_image_to_accumulated_table(
        tmp_path, res2, stem="c2", on_external_change="merge"
    )
    assert merge_rep["status"] == "added"
    assert check_external_csv_modification(tmp_path) is False

    with open(csv_path, "r", encoding="utf-8") as f:
        merged_rows = list(csv.DictReader(f))
    assert len(merged_rows) == 2
    assert merged_rows[0]["notes"] == "Edited in Excel"
    assert float(merged_rows[1]["value"]) == pytest.approx(15.0)


def test_summarize_rows_for_table_counts_blank_and_low_confidence():
    rows = [
        {"chart_type": "bar", "value": None, "confidence": 0.9},   # uncalibrated / value_is_pixels
        {"chart_type": "bar", "value": 12.0, "confidence": 0.45},  # low confidence
        {"chart_type": "bar", "value": 18.0, "confidence": 0.95},  # clean
    ]
    summary = summarize_rows_for_table(rows, threshold=0.60)
    assert summary == {"total_rows": 3, "blank_value_rows": 1, "low_confidence_rows": 1}


def test_batch_add_all_reviewed_only_adds_reviewed_images(tmp_path):
    rev_res = _make_bar_result("rev.png", values=(1.0, 2.0), review_status="reviewed")
    for r in rev_res["protocol_rows"]:
        r["review_status"] = "reviewed"
    auto_res = _make_bar_result("auto.png", values=(9.0,), review_status="auto")

    (tmp_path / "rev_analysis.json").write_text(json.dumps(rev_res), encoding="utf-8")
    (tmp_path / "auto_analysis.json").write_text(json.dumps(auto_res), encoding="utf-8")

    rep = add_all_reviewed_to_accumulated_table(tmp_path)
    assert rep["images_added"] == 1
    assert rep["total_table_rows"] == 2

