"""Tests for Step 5: Derived `protocol_rows` and persistent `value_overrides` layer.

Covers:
1. `RowEditService.apply` records field-level `value_overrides` (with bbox, row_uid,
   original baseline, field_sources, and calibration_signature), and `RowEditService.revert`
   restores `result` byte-for-byte.
2. Editing a field back to its `_original` baseline automatically removes that field
   (and the override entry when empty) from `result['value_overrides']`.
3. `build_protocol_rows` and `derive_protocol_rows` derive rows deterministically from
   `(elements, detections, calibration, baselines, value_overrides)`, matching overrides by
   bounding-box IoU >= 0.5 so re-ordered or dropped detections during re-extraction do not
   shift overrides onto the wrong element.
4. OCR edits on an element whose value was overridden in the Results table cleanly combine
   both edits in the derived row (`edit_sources == 'ocr_edit,value_override'`,
   `correction_count == 2`) without one clobbering the other.
5. Recalibration with a changed `calibration` signature flags numeric `value_overrides`
   as `possibly_outdated=True` and derived rows with `_override_outdated=True`.
"""

from __future__ import annotations

import copy

import pytest

from core.label_overrides import mark_user_edit, sync_edit_to_copies, sync_heatmap_axis_label
from core.protocol_row_builder import (
    build_protocol_rows,
    derive_protocol_rows,
    get_calibration_signature,
    merge_context_into_rows,
)
from visual.row_edit_service import RowEditService


def _make_calibrated_bar_result() -> dict:
    t0 = {"text": "Control", "xyxy": [10, 200, 50, 215]}
    t1 = {"text": "Dose_A", "xyxy": [70, 200, 110, 215]}
    res = {
        "image_file": "exp_bars.png",
        "chart_type": "bar",
        "calibration": {
            "primary": {"coeffs": [-0.5, 100.0], "scale_type": "linear"},
        },
        "baselines": [{"value": 200.0, "axis_id": "y1"}],
        "detections": {
            "axis_labels": [copy.deepcopy(t0), copy.deepcopy(t1)],
        },
        "elements": [
            {
                "index": 0,
                "value": 25.0,
                "bbox": [10, 150, 50, 200],
                "tick_label": copy.deepcopy(t0),
                "confidence": 0.92,
            },
            {
                "index": 1,
                "value": 50.0,
                "bbox": [70, 100, 110, 200],
                "tick_label": copy.deepcopy(t1),
                "confidence": 0.88,
            },
        ],
    }
    res["protocol_rows"] = build_protocol_rows(res)
    return res


def test_row_edit_service_records_and_reverts_value_overrides_byte_for_byte():
    res = _make_calibrated_bar_result()
    before = copy.deepcopy(res)
    row0 = res["protocol_rows"][0]
    uid0 = row0["_uid"]

    rec = RowEditService.apply(res, uid0, "value", 27.5)
    assert "value_overrides" in res
    assert len(res["value_overrides"]) == 1
    ov = res["value_overrides"][0]
    assert ov["element_index"] == 0
    assert ov["row_uid"] == uid0
    assert ov["bbox"] == [10.0, 150.0, 50.0, 200.0]
    assert ov["fields"] == {"value": 27.5}
    assert ov["original"] == {"value": 25.0}
    assert ov["field_sources"] == {"value": "value_override"}
    assert ov["calibration_signature"] == get_calibration_signature(res["calibration"])
    assert ov["possibly_outdated"] is False

    # Byte-for-byte revert removes value_overrides when none existed before
    RowEditService.revert(rec)
    assert res == before


def test_restoring_original_value_clears_value_override_entry():
    res = _make_calibrated_bar_result()
    uid0 = res["protocol_rows"][0]["_uid"]

    RowEditService.apply(res, uid0, "value", 33.0)
    assert len(res.get("value_overrides", [])) == 1

    # Typing the original value 25.0 back removes the override entry and resets status to 'auto'
    RowEditService.apply(res, uid0, "value", 25.0)
    assert "value_overrides" not in res
    assert res["protocol_rows"][0]["review_status"] == "auto"
    assert res["protocol_rows"][0]["correction_count"] == 0
    assert res["protocol_rows"][0]["edit_sources"] == ""


def test_derived_rows_combine_ocr_edit_and_value_override_without_clobbering():
    res = _make_calibrated_bar_result()
    uid0 = res["protocol_rows"][0]["_uid"]

    # 1. Researcher overrides value in Results tab
    RowEditService.apply(res, uid0, "value", 29.0)

    # 2. Researcher corrects tick label in OCR tab
    det_tick0 = res["detections"]["axis_labels"][0]
    assert mark_user_edit(det_tick0, "Vehicle") is True
    sync_edit_to_copies(res, det_tick0, "Vehicle")

    # 3. Re-derive protocol_rows from source of truth (or via merge_context_into_rows)
    derived = merge_context_into_rows(res["protocol_rows"], res, {})
    r0 = derived[0]
    assert r0["_uid"] == uid0
    assert r0["group"] == "Vehicle"
    assert r0["value"] == pytest.approx(29.0)
    assert r0["review_status"] == "corrected"
    assert r0["correction_count"] == 2
    assert r0["edit_sources"] == "ocr_edit,value_override"


def test_value_overrides_survive_element_reordering_and_dropped_detection_by_bbox_iou():
    res = _make_calibrated_bar_result()
    uid1 = res["protocol_rows"][1]["_uid"]

    # Override Dose_A (element 1 at bbox [70, 100, 110, 200])
    RowEditService.apply(res, uid1, "value", 55.5)
    saved_overrides = copy.deepcopy(res["value_overrides"])

    # Simulate re-extraction where element 0 (Control) was dropped and Dose_A is now index 0
    reextracted = {
        "image_file": "exp_bars.png",
        "chart_type": "bar",
        "calibration": copy.deepcopy(res["calibration"]),
        "baselines": [{"value": 200.0, "axis_id": "y1"}],
        "elements": [
            {
                "index": 0,
                "value": 50.0,
                "bbox": [71, 101, 109, 199],  # High IoU with [70, 100, 110, 200]
                "tick_label": {"text": "Dose_A", "xyxy": [70, 200, 110, 215]},
                "confidence": 0.90,
            },
            {
                "index": 1,
                "value": 80.0,
                "bbox": [140, 40, 180, 200],  # New bar at index 1! Must NOT receive index 1 override
                "tick_label": {"text": "Dose_B", "xyxy": [140, 200, 180, 215]},
                "confidence": 0.91,
            },
        ],
        "value_overrides": saved_overrides,
    }

    rows = derive_protocol_rows(reextracted)
    assert len(rows) == 2
    # Dose_A (now index 0) received the override by bbox overlap
    assert rows[0]["group"] == "Dose_A"
    assert rows[0]["value"] == pytest.approx(55.5)
    assert rows[0]["_uid"] == uid1
    assert rows[0]["review_status"] == "corrected"
    assert rows[0]["edit_sources"] == "value_override"
    assert not rows[0].get("_override_outdated")

    # Dose_B (now index 1) was NOT polluted by old index 1 override
    assert rows[1]["group"] == "Dose_B"
    assert rows[1]["value"] == pytest.approx(80.0)
    assert rows[1]["review_status"] == "auto"


def test_recalibration_change_flags_numeric_value_override_as_possibly_outdated():
    res = _make_calibrated_bar_result()
    uid0 = res["protocol_rows"][0]["_uid"]

    # Override bar 0 value under initial calibration (coeffs=[-0.5, 100.0])
    RowEditService.apply(res, uid0, "value", 28.0)
    assert not res["protocol_rows"][0].get("_override_outdated")

    # Simulate Recalibrate after user fixed a scale label (1O0 -> 1000), changing calibration 10x
    recalibrated = copy.deepcopy(res)
    recalibrated.pop("protocol_rows", None)
    recalibrated["calibration"] = {
        "primary": {"coeffs": [-5.0, 1000.0], "scale_type": "linear"},
    }
    recalibrated["elements"][0]["value"] = 250.0
    recalibrated["elements"][1]["value"] = 500.0

    rows = derive_protocol_rows(recalibrated)
    # Bar 0 keeps the manual override 28.0, but is flagged _override_outdated=True
    assert rows[0]["value"] == pytest.approx(28.0)
    assert rows[0]["_override_outdated"] is True
    assert recalibrated["value_overrides"][0]["possibly_outdated"] is True
    # And _original['value'] reflects the new calibrated baseline (250.0) so reverting restores 250.0
    assert rows[0]["_original"]["value"] == pytest.approx(250.0)


def test_heatmap_ocr_edit_derives_provenance_on_fresh_build_protocol_rows():
    res = {
        "image_file": "hm.png",
        "chart_type": "heatmap",
        "elements": [
            {
                "index": 0,
                "bbox": [10, 10, 40, 40],
                "row_label": "Gene1",
                "col_label": "CondA",
                "value": 1.2,
                "confidence": 0.9,
            },
        ],
    }
    assert sync_heatmap_axis_label(res, "row_label", "Gene1", "BRCA1") == 1
    rows = build_protocol_rows(res)
    assert rows[0]["row_label"] == "BRCA1"
    assert rows[0]["review_status"] == "corrected"
    assert rows[0]["correction_count"] == 1
    assert rows[0]["edit_sources"] == "ocr_edit"
