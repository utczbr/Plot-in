"""Image review state model and row-level status derivation.

Defines the normative review states (ADR-014) and pure helper functions for
deriving image review state and recomputing row-level edit statuses.
"""

from __future__ import annotations

import copy
import math
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Union

CANONICAL_EDIT_SOURCES = ("ocr_edit", "value_override", "box_edit")

_ROW_META_KEYS = frozenset({
    "review_status",
    "_uid",
    "_original",
    "_original_status",
    "_monotonicity_warning",
    "correction_count",
    "edit_sources",
    "_field_sources",
    "_extra_sources",
})


class ImageReviewState(str, Enum):
    """Normative per-image review states defined in ADR-014."""
    PENDING = "pending"
    AUTO = "auto"
    NEEDS_REVIEW = "needs_review"
    REVIEWED = "reviewed"
    FAILED = "failed"
    UNKNOWN = "unknown"

    def __str__(self) -> str:
        return self.value


# String constants for direct comparison and convenience
STATE_PENDING = ImageReviewState.PENDING.value
STATE_AUTO = ImageReviewState.AUTO.value
STATE_NEEDS_REVIEW = ImageReviewState.NEEDS_REVIEW.value
STATE_REVIEWED = ImageReviewState.REVIEWED.value
STATE_FAILED = ImageReviewState.FAILED.value
STATE_UNKNOWN = ImageReviewState.UNKNOWN.value

ALL_IMAGE_STATES = frozenset({
    ImageReviewState.PENDING,
    ImageReviewState.AUTO,
    ImageReviewState.NEEDS_REVIEW,
    ImageReviewState.REVIEWED,
    ImageReviewState.FAILED,
    ImageReviewState.UNKNOWN,
})


def _values_equal(a: Any, b: Any) -> bool:
    """Compare two cell values with float tolerance, NaN matching, and None/empty string equivalence."""
    a_empty = (a is None or a == "")
    b_empty = (b is None or b == "")
    if a_empty and b_empty:
        return True
    if a_empty or b_empty:
        return False

    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(_values_equal(x, y) for x, y in zip(a, b))

    a_float = None
    b_float = None
    if isinstance(a, (int, float)):
        a_float = float(a)
    elif isinstance(a, str):
        try:
            a_float = float(a)
        except ValueError:
            pass

    if isinstance(b, (int, float)):
        b_float = float(b)
    elif isinstance(b, str):
        try:
            b_float = float(b)
        except ValueError:
            pass

    if a_float is not None and b_float is not None:
        if math.isnan(a_float) and math.isnan(b_float):
            return True
        if math.isnan(a_float) or math.isnan(b_float):
            return False
        return math.isclose(a_float, b_float, rel_tol=1e-7, abs_tol=1e-9)

    return a == b


def snapshot_row_original(
    row: Dict[str, Any],
    extra_keys: Optional[Iterable[str]] = None,
) -> None:
    """Capture a baseline `_original` snapshot on `row` before its first non-status edit."""
    if isinstance(row.get("_original"), dict):
        return
    snap_keys = (set(row.keys()) | set(extra_keys or ())) - _ROW_META_KEYS
    row["_original"] = {k: copy.deepcopy(row.get(k)) for k in snap_keys}
    if "_original_status" not in row:
        row["_original_status"] = row.get("review_status", "auto")


def _logical_changed_keys(
    row: Dict[str, Any],
    changed_keys: List[str],
    field_sources: Optional[Dict[str, str]],
) -> List[str]:
    """ Collapse coupled mirror field pairs so a single edit counts once in correction_count."""
    keys = list(changed_keys)
    fs = field_sources if isinstance(field_sources, dict) else {}

    # 1. Box plot outliers & outliers_str are always updated together
    if "outliers" in keys and "outliers_str" in keys:
        keys.remove("outliers")

    # 2. Scatter/Line/Area value_x mirrors into group unless group was edited independently
    if "value_x" in keys and "group" in keys and "group" not in fs:
        keys.remove("group")

    # 3. Pie value <-> percent mirror
    chart_type = str(row.get("chart_type") or "").lower()
    if chart_type == "pie" and "value" in keys and "percent" in keys:
        if "percent" in fs and "value" not in fs:
            keys.remove("value")
        elif "value" in fs and "percent" not in fs:
            keys.remove("percent")

    # 4. Heatmap row_label <-> outcome and col_label <-> group mirrors
    if chart_type == "heatmap":
        if "row_label" in keys and "outcome" in keys:
            if "row_label" in fs and "outcome" not in fs:
                keys.remove("outcome")
            elif "outcome" in fs and "row_label" not in fs:
                keys.remove("row_label")
        if "col_label" in keys and "group" in keys:
            if "col_label" in fs and "group" not in fs:
                keys.remove("group")
            elif "group" in fs and "col_label" not in fs:
                keys.remove("col_label")

    return keys


def recompute_row_status(row: Dict[str, Any]) -> str:
    """
    Recompute row review_status, correction_count, and edit_sources by comparing
    editable fields with row.get('_original').

    - Uses math.isclose(rel_tol=1e-7, abs_tol=1e-9) for floats.
    - Treats NaN as equivalent to NaN.
    - Treats None and "" as equivalent.
    - If identical to _original (and no extra box_edit source): restores _original_status
      (default 'auto'), removes _original, and resets correction_count=0, edit_sources=''.
    - If changed: sets review_status to 'corrected', updates correction_count and edit_sources,
      and returns 'corrected'.
    """
    original = row.get("_original")
    extra_sources = [
        s for s in (row.get("_extra_sources") or [])
        if s in CANONICAL_EDIT_SOURCES
    ]

    if original is None:
        if extra_sources:
            row["review_status"] = "corrected"
            row["correction_count"] = len(extra_sources)
            row["edit_sources"] = ",".join(
                s for s in CANONICAL_EDIT_SOURCES if s in extra_sources
            )
            return "corrected"
        return row.get("review_status", "auto")

    if not isinstance(original, dict):
        if _values_equal(row.get("value"), original) and not extra_sources:
            restored = row.pop("_original_status", "auto")
            row.pop("_original", None)
            row.pop("_field_sources", None)
            row["review_status"] = restored
            row["correction_count"] = 0
            row["edit_sources"] = ""
            return restored
        else:
            row["review_status"] = "corrected"
            active = {"value_override"} | set(extra_sources)
            row["correction_count"] = 1 + len(extra_sources)
            row["edit_sources"] = ",".join(
                s for s in CANONICAL_EDIT_SOURCES if s in active
            )
            return "corrected"

    changed_keys: List[str] = []
    for key, orig_val in original.items():
        if key in _ROW_META_KEYS:
            continue
        curr_val = row.get(key)
        if not _values_equal(curr_val, orig_val):
            changed_keys.append(key)

    field_sources = row.get("_field_sources")
    if isinstance(field_sources, dict):
        for k in list(field_sources.keys()):
            if k not in changed_keys:
                field_sources.pop(k, None)

    logical_keys = _logical_changed_keys(row, changed_keys, field_sources if isinstance(field_sources, dict) else None)

    if not logical_keys and not extra_sources:
        restored = row.pop("_original_status", "auto")
        row.pop("_original", None)
        row.pop("_field_sources", None)
        row.pop("_extra_sources", None)
        row["review_status"] = restored
        row["correction_count"] = 0
        row["edit_sources"] = ""
        return restored
    else:
        row["review_status"] = "corrected"
        active_sources = set(extra_sources)
        for k in logical_keys:
            src = (
                field_sources.get(k, "value_override")
                if isinstance(field_sources, dict)
                else "value_override"
            )
            if src not in CANONICAL_EDIT_SOURCES:
                src = "value_override"
            active_sources.add(src)
        row["edit_sources"] = ",".join(
            s for s in CANONICAL_EDIT_SOURCES if s in active_sources
        )
        row["correction_count"] = len(logical_keys) + len(extra_sources)
        return "corrected"


def derive_image_state(
    result_or_summary: Optional[Dict[str, Any]],
    threshold: float = 0.60,
    failed: bool = False,
) -> str:
    """
    Derive the image review state from an analysis result dictionary or summary dictionary.

    Precedence order per ADR-014:
        failed > unknown > (reviewed iff no rows are corrected) > needs_review > auto;
        pending applies when no result exists.

    Criteria for needs_review:
    - Min confidence < threshold
    - calibration_quality in {'low', 'approximate', 'failed', 'uncalibrated'}
    - fallback worst_r2 < 0.95
    - unexpected axis inversion (e.g. inverted X axis)
    - non-monotonic box quartiles
    - pie sum error > 5% (sum outside [95%, 105%])
    - pipeline warnings > 0
    - unreviewed row corrections (corrected_rows > 0)
    """
    if failed:
        return ImageReviewState.FAILED.value

    if result_or_summary is None:
        return ImageReviewState.PENDING.value

    if not isinstance(result_or_summary, dict) or not result_or_summary:
        return ImageReviewState.PENDING.value

    if (
        result_or_summary.get("failed") is True
        or result_or_summary.get("review_status") == "failed"
        or bool(result_or_summary.get("error"))
    ):
        return ImageReviewState.FAILED.value

    if result_or_summary.get("review_status") == "unknown":
        return ImageReviewState.UNKNOWN.value

    # Extract corrected rows count
    corrected_rows = result_or_summary.get("corrected_rows")
    protocol_rows = result_or_summary.get("protocol_rows") or []
    if corrected_rows is None:
        corrected_rows = sum(
            1 for r in protocol_rows
            if isinstance(r, dict) and (r.get("review_status") == "corrected" or r.get("_original") is not None)
        )

    review_status = result_or_summary.get("review_status")
    if review_status == "reviewed" and corrected_rows == 0:
        return ImageReviewState.REVIEWED.value

    # --- Needs Review Criteria ---
    # 1. Unreviewed corrections or reviewed invalidation by correction
    if corrected_rows > 0 or review_status == "corrected":
        return ImageReviewState.NEEDS_REVIEW.value
    if review_status == "reviewed":  # corrected_rows > 0 already handled, but safeguard
        return ImageReviewState.NEEDS_REVIEW.value

    # 2. Pipeline warnings
    warning_count = result_or_summary.get("warning_count")
    if warning_count is None:
        warnings = result_or_summary.get("warnings")
        if warnings is None:
            warnings = result_or_summary.get("metadata", {}).get("warnings")
        if isinstance(warnings, list):
            warning_count = len(warnings)
        elif warnings:
            warning_count = 1
        else:
            warning_count = 0
    if warning_count > 0:
        return ImageReviewState.NEEDS_REVIEW.value

    # 3. Confidence threshold
    min_conf = result_or_summary.get("min_confidence")
    if min_conf is None:
        confs = []
        for r in protocol_rows:
            if isinstance(r, dict) and r.get("confidence") is not None:
                try:
                    confs.append(float(r["confidence"]))
                except (TypeError, ValueError):
                    pass
        for e in result_or_summary.get("elements") or []:
            if isinstance(e, dict) and e.get("confidence") is not None:
                try:
                    confs.append(float(e["confidence"]))
                except (TypeError, ValueError):
                    pass
        if confs:
            min_conf = min(confs)
    if min_conf is not None and min_conf < threshold:
        return ImageReviewState.NEEDS_REVIEW.value

    # 4. Calibration quality & fallback worst_r2
    cal_quality = result_or_summary.get("calibration_quality")
    if not cal_quality:
        cal_quality = result_or_summary.get("metadata", {}).get("calibration_quality")

    if cal_quality in {"low", "approximate", "failed", "uncalibrated"}:
        return ImageReviewState.NEEDS_REVIEW.value

    worst_r2 = result_or_summary.get("worst_r2")
    if worst_r2 is None:
        worst_r2 = result_or_summary.get("metadata", {}).get("worst_r2")

    calibrations = result_or_summary.get("calibration") or {}
    if worst_r2 is None and isinstance(calibrations, dict):
        r2_list = []
        for cal in calibrations.values():
            if isinstance(cal, dict) and cal.get("r2") is not None:
                # Skip 2-point manual fits where n_points == 2 (ADR-014 T-014.0)
                if cal.get("provenance") == "manual" and cal.get("n_points") == 2:
                    continue
                try:
                    r2_list.append(float(cal["r2"]))
                except (TypeError, ValueError):
                    pass
        if r2_list:
            worst_r2 = min(r2_list)

    if worst_r2 is not None:
        if worst_r2 < 0.95:
            return ImageReviewState.NEEDS_REVIEW.value
        if not cal_quality:
            try:
                from calibration.conformal import derive_calibration_quality
                derived_q = derive_calibration_quality(worst_r2)
                if derived_q in {"low", "approximate", "failed", "uncalibrated"}:
                    return ImageReviewState.NEEDS_REVIEW.value
            except ImportError:
                pass

    # 5. Unexpected axis inversion (e.g. inverted X axis)
    if isinstance(calibrations, dict):
        x_cal = calibrations.get("x")
        if isinstance(x_cal, dict) and x_cal.get("is_inverted") is True:
            return ImageReviewState.NEEDS_REVIEW.value
        for cal in calibrations.values():
            if isinstance(cal, dict) and cal.get("axis") == "x" and cal.get("is_inverted") is True:
                return ImageReviewState.NEEDS_REVIEW.value

    # 6. Non-monotonic box quartiles
    chart_type = result_or_summary.get("chart_type")
    if chart_type == "box":
        box_items = list(protocol_rows) + list(result_or_summary.get("elements") or [])
        for item in box_items:
            if not isinstance(item, dict):
                continue
            for key_seq in [
                ("whisker_low", "q1", "median", "q3", "whisker_high"),
                ("min", "q1", "median", "q3", "max"),
            ]:
                vals = []
                for k in key_seq:
                    if item.get(k) is not None:
                        try:
                            vals.append(float(item[k]))
                        except (TypeError, ValueError):
                            pass
                if len(vals) >= 2:
                    if any(vals[i] > vals[i + 1] for i in range(len(vals) - 1)):
                        return ImageReviewState.NEEDS_REVIEW.value

    # 7. Pie percent sum error > 5%
    if chart_type == "pie":
        pie_items = (
            list(protocol_rows)
            or list(result_or_summary.get("elements") or [])
            or list(result_or_summary.get("slices") or [])
        )
        percents = []
        for item in pie_items:
            if isinstance(item, dict):
                p = item.get("percent")
                if p is None and "percent" not in item:
                    p = item.get("percentage")
                if p is not None:
                    try:
                        percents.append(float(p))
                    except (TypeError, ValueError):
                        pass
        if percents:
            total_pct = sum(percents)
            if total_pct <= 1.5:  # Fraction form (1.0 = 100%)
                total_pct *= 100.0
            if abs(total_pct - 100.0) > 5.0:
                return ImageReviewState.NEEDS_REVIEW.value

    return ImageReviewState.AUTO.value
