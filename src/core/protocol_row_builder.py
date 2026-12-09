"""
Protocol Row Builder — converts pipeline elements to protocol-level rows.

Pure functions, no GUI dependencies.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from pipelines.types import ProtocolRow

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Chart-type-aware column definitions
# ---------------------------------------------------------------------------

# Each entry: (column_id, display_label, is_numeric)
_COMMON_COLUMNS = [
    ('source_file',    'Source',       False),
    ('chart_type',     'Type',         False),
    ('group',          'Tick label',   False),
    ('outcome',        'Legend',       False),
]
_COMMON_TAIL = [
    ('unit',           'Unit',         False),
    ('confidence',     'Conf.',        True),
    ('review_status',  'Status',       False),
    ('notes',          'Notes',        False),
]

# Readonly columns (not user-editable)
PROTOCOL_READONLY = frozenset({'source_file', 'chart_type', 'confidence', 'axis'})

# Numeric fields derived from axis calibration whose manual overrides can become
# outdated when axis calibration changes on Recalibrate / scale-label correction.
CALIBRATED_VALUE_FIELDS = frozenset({
    'value',
    'value_x',
    'value_y',
    'median',
    'q1',
    'q3',
    'whisker_low',
    'whisker_high',
    'error_bar_value',
})


def get_calibration_signature(calibration: Any) -> Optional[Tuple[Any, ...]]:
    """Compute a deterministic hashable signature of the active axis calibration(s)."""
    if not isinstance(calibration, dict) or not calibration:
        return None
    parts: List[Tuple[Any, ...]] = []
    for axis_key in sorted(calibration.keys()):
        cal = calibration.get(axis_key)
        if cal is None:
            continue
        coeffs = cal.get('coeffs') if isinstance(cal, dict) else getattr(cal, 'coeffs', None)
        if not isinstance(coeffs, (list, tuple)) or len(coeffs) < 2:
            continue
        try:
            c0 = round(float(coeffs[0]), 8)
            c1 = round(float(coeffs[1]), 8)
        except (TypeError, ValueError):
            continue
        scale_type = str(
            (cal.get('scale_type') if isinstance(cal, dict) else getattr(cal, 'scale_type', 'linear'))
            or 'linear'
        ).lower()
        parts.append((str(axis_key), scale_type, (c0, c1)))
    return tuple(parts) if parts else None

# Per-chart-type value columns inserted between common-head and common-tail
_VALUE_COLUMNS: Dict[str, List] = {
    'box': [
        ('whisker_low',  'Min (Whisker)', True),
        ('q1',           'Q1',            True),
        ('median',       'Median',        True),
        ('q3',           'Q3',            True),
        ('whisker_high', 'Max (Whisker)', True),
        ('outliers_str', 'Outliers',      False),
    ],
    'scatter': [
        ('value_x',      'X',             True),
        ('value',        'Y',             True),
    ],
    'pie': [
        ('value',        'Proportion',    True),
        ('percent',      '%',             True),
    ],
    'heatmap': [
        ('row_label',    'Row',           False),
        ('col_label',    'Col',           False),
        ('value',        'Value',         True),
    ],
}
_DEFAULT_VALUE_COLUMNS = [
    ('value', 'Value', True),
    ('error_bar_value', 'Error Bar', True),
    ('baseline_value',  'Baseline',  True),
]


def _normalize_axis(item: Optional[Dict[str, Any]]) -> str:
    """Normalize element or row axis tag to 'primary' or 'secondary'."""
    if not isinstance(item, dict):
        return 'primary'
    raw = str(item.get('axis') or item.get('axis_assignment') or '').strip().lower()
    if raw in ('secondary', '2nd', 'y2', 'x2'):
        return 'secondary'
    return 'primary'


def _has_secondary_axis(result: Optional[Dict[str, Any]]) -> bool:
    """True when any element, bar, or protocol row in result is assigned to the secondary axis."""
    if not isinstance(result, dict):
        return False
    for key in ('elements', 'bars', 'protocol_rows'):
        items = result.get(key)
        if isinstance(items, list) and any(
            isinstance(i, dict) and _normalize_axis(i) == 'secondary' for i in items
        ):
            return True
    return False


def get_protocol_columns(
    chart_type: str,
    result: Optional[Dict[str, Any]] = None,
) -> List[tuple]:
    """
    Return ordered list of (column_id, label, is_numeric) for a given chart type.
    Used by the GUI to set dynamic protocol table headers and 1:1 single-image CSV exports.
    When `result` has secondary-axis elements, includes ('axis', 'Axis', False) before the value columns.
    """
    value_cols = list(_VALUE_COLUMNS.get(chart_type, _DEFAULT_VALUE_COLUMNS))
    if _has_secondary_axis(result):
        value_cols.insert(0, ('axis', 'Axis', False))
    return _COMMON_COLUMNS + value_cols + _COMMON_TAIL



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_value(element: Dict[str, Any]) -> Optional[float]:
    """Extract numeric value with fallback: value → estimated_value → y → median (box) → q1/q3."""
    # A pixel distance produced by a failed/absent calibration is not a data value; never export it
    # as one (the extractors flag such elements with value_is_pixels).
    if element.get('value_is_pixels'):
        return None
    for key in ('value', 'estimated_value', 'y', 'median', 'q1', 'q3'):
        v = element.get(key)
        if v is not None:
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                return fv
    return None


def _is_number(v: Any) -> bool:
    """True for finite numbers (and numeric strings); guards outlier formatting against crashes."""
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _is_synthetic(element: Dict[str, Any]) -> bool:
    """True for summary/synthetic entries that should not become protocol rows."""
    if element.get('type') == 'summary':
        return True
    if 'bbox' not in element and 'xyxy' not in element:
        return True
    return False


def _match_outcome(
    axis_titles: List[str],
    context_outcomes: List[str],
) -> str:
    """Case-insensitive substring match of axis titles against outcome list."""
    if not context_outcomes or not axis_titles:
        return ''
    for outcome in context_outcomes:
        outcome_lower = outcome.lower()
        for title in axis_titles:
            if outcome_lower in title.lower() or title.lower() in outcome_lower:
                return outcome
    # Default to first outcome if only one defined
    if len(context_outcomes) == 1:
        return context_outcomes[0]
    return ''


def _extract_group(element: Dict[str, Any]) -> str:
    """Extract group label from tick_label or bar_label."""
    tick = element.get('tick_label')
    if isinstance(tick, dict):
        text = tick.get('text', '')
        if isinstance(text, str) and text.strip():
            return text.strip()
    elif isinstance(tick, str) and tick.strip():
        return tick.strip()
    # Fallback to bar_label for bar charts
    bar_label = element.get('bar_label', '')
    if isinstance(bar_label, str) and bar_label.strip():
        return bar_label.strip()
    # Polar charts (pie) commonly expose semantic category in `label`.
    pie_label = element.get('label', '')
    if isinstance(pie_label, str) and pie_label.strip():
        return pie_label.strip()
    # Fallback to x_value for numeric independent axes (line, scatter, etc.)
    x_val = element.get('x_value')
    if x_val is not None:
        try:
            fv = float(x_val)
            return f"{fv:.10g}"
        except (TypeError, ValueError):
            return str(x_val).strip()
    return ''


def _extract_series_id(element: Dict[str, Any], chart_type: str) -> str:
    """Extract series identifier from element.

    Precedence per ADR-012 & DP-07:
    1. Non-empty string legend_label.
    2. series_id: int / digit-string formatted as "Series {n+1}", or string label.
    3. For scatter charts: if series_id equals formatted X coordinate or float
       leakage, normalize to empty string '' per DP-07. Unlabelled scatter points
       do NOT fall back to coordinate text.
    4. text_label fallback for non-scatter chart types.
    """
    legend = element.get('legend_label')
    if isinstance(legend, str) and legend.strip():
        return legend.strip()

    raw_series = element.get('series_id')
    val_str = ''
    if isinstance(raw_series, int) and not isinstance(raw_series, bool):
        val_str = f"Series {raw_series + 1}"
    elif isinstance(raw_series, str) and raw_series.strip():
        s = raw_series.strip()
        if s.isdigit():
            val_str = f"Series {int(s) + 1}"
        else:
            val_str = s

    if chart_type == 'scatter':
        if val_str:
            x_cands = [element.get('x'), element.get('x_value')]
            is_leakage = False
            for xc in x_cands:
                if xc is not None:
                    if val_str == str(xc):
                        is_leakage = True
                        break
                    try:
                        if float(val_str) == float(xc):
                            is_leakage = True
                            break
                    except (ValueError, TypeError):
                        pass
            if is_leakage:
                val_str = ''
            else:
                try:
                    float(val_str)
                    val_str = ''
                except ValueError:
                    pass
        return val_str

    if val_str:
        return val_str

    text_label = element.get('text_label', '')
    if isinstance(text_label, str) and text_label.strip():
        return text_label.strip()
    return ''


def _evaluate_calibration_at(cal: Any, px: float) -> Optional[float]:
    """Evaluate a calibration object or serialized calibration dict at pixel coordinate `px`."""
    if cal is None:
        return None
    func = cal.get('func') if isinstance(cal, dict) else getattr(cal, 'func', None)
    if callable(func):
        try:
            val = float(func(px))
            if math.isfinite(val):
                return 0.0 if abs(val) < 1e-6 else val
        except Exception:
            pass
    coeffs = cal.get('coeffs') if isinstance(cal, dict) else getattr(cal, 'coeffs', None)
    if isinstance(coeffs, (list, tuple)) and len(coeffs) >= 2:
        try:
            m, b = float(coeffs[0]), float(coeffs[1])
            scale_type = str(
                (cal.get('scale_type') if isinstance(cal, dict) else getattr(cal, 'scale_type', 'linear'))
                or 'linear'
            ).lower()
            val = math.exp(m * px + b) if scale_type == 'log' else (m * px + b)
            if math.isfinite(val):
                return 0.0 if abs(val) < 1e-6 else val
        except Exception:
            pass
    return None


def _get_baseline_value(
    baselines: Any,
    calibration: Any = None,
    axis: str = 'primary',
    *,
    has_calibration_key: bool = False,
    value_is_pixels: bool = False,
) -> Optional[float]:
    """Extract calibrated baseline value in data units from pipeline baselines and calibration.

    Never returns raw pixel coordinates when calibration is present or when `value_is_pixels`
    is True (DP-04). Falls back to `b['value']` only for synthetic unit-test fixtures that
    omit `'calibration'` entirely and are not flagged `value_is_pixels`.
    """
    if value_is_pixels or not baselines or not isinstance(baselines, list):
        return None
    dict_baselines = [b for b in baselines if isinstance(b, dict)]
    if not dict_baselines:
        return None

    is_sec = str(axis).strip().lower() in ('secondary', '2nd', 'y2', 'x2')
    chosen = None
    for b in dict_baselines:
        aid = str(b.get('axis_id', '')).strip().lower()
        b_is_sec = aid in ('y2', 'x2', 'secondary', '2nd')
        if b_is_sec == is_sec:
            chosen = b
            break
    if chosen is None:
        chosen = dict_baselines[0]

    if chosen.get('calibrated_value') is not None:
        try:
            cval = float(chosen['calibrated_value'])
            if math.isfinite(cval):
                return 0.0 if abs(cval) < 1e-6 else cval
        except (TypeError, ValueError):
            pass

    raw_val = chosen.get('value')
    if raw_val is None:
        return None
    try:
        px = float(raw_val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(px):
        return None

    if isinstance(calibration, dict) and calibration:
        cal = (
            calibration.get('secondary')
            if is_sec
            else (calibration.get('primary') or calibration.get('y') or calibration.get('x'))
        )
        return _evaluate_calibration_at(cal, px)

    if has_calibration_key:
        return None
    return px


def _get_axis_titles(pipeline_result: Dict[str, Any]) -> List[str]:
    """Extract axis title strings from pipeline result metadata."""
    titles = []
    metadata = pipeline_result.get('metadata', {})
    if isinstance(metadata, dict):
        label_cls = metadata.get('label_classification', {})
        if isinstance(label_cls, dict):
            for at in label_cls.get('axis_titles', []):
                if isinstance(at, dict):
                    t = at.get('text', '')
                elif isinstance(at, str):
                    t = at
                else:
                    continue
                if t.strip():
                    titles.append(t.strip())
    # Also check detections
    detections = pipeline_result.get('detections', {})
    if isinstance(detections, dict):
        for det in detections.get('axis_title', []):
            if isinstance(det, dict):
                t = det.get('text', '')
                if isinstance(t, str) and t.strip() and t.strip() not in titles:
                    titles.append(t.strip())
    return titles


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_protocol_rows(
    pipeline_result: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
) -> List[ProtocolRow]:
    """
    Convert pipeline elements to protocol-level rows.

    Args:
        pipeline_result: PipelineResult dict with elements, chart_type, etc.
        context: Optional context-of-interest dict.

    Returns:
        List of ProtocolRow dicts.
    """
    elements = pipeline_result.get('elements', [])
    if not isinstance(elements, list):
        return []

    chart_type = str(pipeline_result.get('chart_type', ''))
    provenance = pipeline_result.get('_provenance') or {}
    source_file = provenance.get('source_document') or pipeline_result.get('image_file', '')
    page_index = provenance.get('page_index')
    baselines = pipeline_result.get('baselines', [])
    calibration = pipeline_result.get('calibration')
    has_cal_key = 'calibration' in pipeline_result
    is_box_edited_run = (
        pipeline_result.get('correction_source') == 'manual_edit'
        or (isinstance(provenance, dict) and provenance.get('source') == 'manual_edit')
    )

    # Context fields
    ctx = context or {}
    context_outcomes = ctx.get('outcomes', [])
    context_units = ctx.get('units', {})
    context_error_bar_type = ctx.get('error_bar_type', '')
    axis_titles = _get_axis_titles(pipeline_result)
    outcome = _match_outcome(axis_titles, context_outcomes)
    unit = context_units.get(outcome, '') if isinstance(context_units, dict) else ''

    rows: List[Dict[str, Any]] = []
    for idx, element in enumerate(elements):
        if not isinstance(element, dict):
            continue
        if _is_synthetic(element):
            continue

        elem_axis = _normalize_axis(element)
        baseline_value = _get_baseline_value(
            baselines,
            calibration,
            axis=elem_axis,
            has_calibration_key=has_cal_key,
            value_is_pixels=bool(element.get('value_is_pixels')),
        )

        error_bar = element.get('error_bar')
        error_bar_value = None
        if isinstance(error_bar, dict):
            margin = error_bar.get('margin')
            if margin is not None:
                try:
                    error_bar_value = float(margin)
                except (TypeError, ValueError):
                    pass

        # Box-specific stats
        box_fields: Dict[str, Any] = {}
        if chart_type == 'box':
            for k in ('whisker_low', 'q1', 'median', 'q3', 'whisker_high'):
                v = element.get(k)
                try:
                    box_fields[k] = float(v) if v is not None else None
                except (TypeError, ValueError):
                    box_fields[k] = None
            raw_outliers = element.get('outliers', [])
            if isinstance(raw_outliers, list):
                box_fields['outliers_str'] = ', '.join(
                    f'{float(o):.10g}' for o in raw_outliers if _is_number(o)
                )
            else:
                box_fields['outliers_str'] = ''

        # Scatter x-coordinate; line/area carry the calibrated X under 'x_value'
        scatter_x = None
        if chart_type in ('scatter', 'line', 'area'):
            raw_x = element.get('x') if chart_type == 'scatter' else element.get('x_value')
            if raw_x is None and chart_type != 'scatter':
                raw_x = element.get('x')
            try:
                scatter_x = float(raw_x) if raw_x is not None else None
            except (TypeError, ValueError):
                pass

        # Pie percent
        pie_pct = None
        if chart_type == 'pie':
            v = _extract_value(element)
            if v is not None:
                pie_pct = round(v * 100.0, 4)

        # Provenance & edit sources detection
        tick_dict = element.get('tick_label') if isinstance(element.get('tick_label'), dict) else None
        data_lbl_dict = element.get('data_label') if isinstance(element.get('data_label'), dict) else None
        has_ocr_edit = bool(
            (tick_dict and tick_dict.get('user_edited_text'))
            or (data_lbl_dict and data_lbl_dict.get('user_edited_text'))
            or element.get('user_edited_text')
        )
        has_box_edit = bool(is_box_edited_run or element.get('box_edited'))
        row_sources: List[str] = []
        if has_ocr_edit:
            row_sources.append('ocr_edit')
        if has_box_edit:
            row_sources.append('box_edit')

        series_label = _extract_series_id(element, chart_type)
        group_val = _extract_group(element)
        row_original: Optional[Dict[str, Any]] = None
        field_sources: Optional[Dict[str, str]] = None
        if has_ocr_edit and tick_dict and '_original_text' in tick_dict:
            row_original = {'group': str(tick_dict['_original_text'] or '').strip()}
            field_sources = {'group': 'ocr_edit'}
        if has_ocr_edit:
            for hm_sec, hm_mirror in (('row_label', 'outcome'), ('col_label', 'group')):
                orig_hm = element.get(f'_original_{hm_sec}')
                if orig_hm is not None and str(element.get(hm_sec, '')).strip() != str(orig_hm).strip():
                    row_original = row_original or {}
                    field_sources = field_sources or {}
                    row_original[hm_sec] = str(orig_hm).strip()
                    row_original[hm_mirror] = str(orig_hm).strip()
                    field_sources[hm_sec] = 'ocr_edit'

        row: Dict[str, Any] = {
            '_uid': uuid4().hex,
            'source_file': str(source_file),
            'page_index': page_index,
            'chart_type': chart_type,
            'element_index': element.get('index', idx),
            'series_id': series_label,
            'group': group_val,
            # 'Legend' column: context outcome when available, else the series/legend label
            'outcome': outcome or series_label,
            'axis': elem_axis,
            'value': _extract_value(element),
            'unit': unit,
            'error_bar_type': context_error_bar_type,
            'error_bar_value': error_bar_value,
            'baseline_value': baseline_value,
            'confidence': element.get('confidence'),
            'review_status': 'corrected' if row_sources else 'auto',
            'correction_count': len(row_sources),
            'edit_sources': ','.join(row_sources),
            'notes': '',
            '_original': row_original,
            'bbox': element.get('bbox') or element.get('xyxy'),
            # Scatter
            'value_x': scatter_x,
            # Pie
            'percent': pie_pct,
            # Heatmap
            'row_label': element.get('row_label', ''),
            'col_label': element.get('col_label', ''),
            # Box
            **box_fields,
        }
        if field_sources:
            row['_field_sources'] = field_sources
        elif has_ocr_edit:
            row['_extra_sources'] = list(row_sources)
        elif has_box_edit:
            row['_extra_sources'] = ['box_edit']
        rows.append(row)

    if isinstance(pipeline_result.get('value_overrides'), list) and pipeline_result['value_overrides']:
        apply_value_overrides_to_rows(rows, pipeline_result)

    return rows


def _norm_box(bbox: Any) -> Optional[List[float]]:
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        try:
            return [float(v) for v in bbox[:4]]
        except (TypeError, ValueError):
            return None
    return None


def _box_iou(a: List[float], b: List[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def apply_value_overrides_to_rows(
    rows: List[Dict[str, Any]],
    pipeline_result: Dict[str, Any],
    min_iou: float = 0.5,
) -> List[Dict[str, Any]]:
    """Apply persistent `pipeline_result['value_overrides']` onto derived protocol rows.

    Matches overrides to rows by bounding-box IoU (>= `min_iou`, global best-first) when both
    carry boxes, falling back to `element_index` only when either side lacks a bounding box.
    Flags numeric overrides as `_override_outdated` (`possibly_outdated=True`) when the active
    calibration signature changed since the override was recorded.
    """
    import copy
    from core.review_state import recompute_row_status

    overrides = pipeline_result.get('value_overrides')
    if not isinstance(overrides, list) or not overrides or not rows:
        return rows

    valid_overrides: List[Tuple[int, Dict[str, Any]]] = [
        (oi, ov) for oi, ov in enumerate(overrides)
        if isinstance(ov, dict) and isinstance(ov.get('fields'), dict) and ov.get('fields')
    ]
    if not valid_overrides:
        return rows

    # 1. Global best-first bbox IoU matching for pairs where both have boxes
    cands: List[Tuple[float, int, int]] = []
    ov_boxes: Dict[int, Optional[List[float]]] = {}
    row_boxes: Dict[int, Optional[List[float]]] = {
        ri: _norm_box(r.get('bbox')) for ri, r in enumerate(rows) if isinstance(r, dict)
    }
    for oi, ov in valid_overrides:
        ob = _norm_box(ov.get('bbox'))
        ov_boxes[oi] = ob
        if ob is None:
            continue
        for ri, rb in row_boxes.items():
            if rb is None:
                continue
            iou = _box_iou(ob, rb)
            if iou >= min_iou:
                cands.append((-iou, oi, ri))
    cands.sort()

    used_ov = set()
    used_rows = set()
    matches: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for _neg_iou, oi, ri in cands:
        if oi in used_ov or ri in used_rows:
            continue
        used_ov.add(oi)
        used_rows.add(ri)
        matches.append((overrides[oi], rows[ri]))

    # 2. Fallback to element_index only when override or target row lacks a bbox
    for oi, ov in valid_overrides:
        if oi in used_ov:
            continue
        target_el_idx = ov.get('element_index')
        if target_el_idx is None:
            continue
        ob = ov_boxes.get(oi)
        for ri, r in enumerate(rows):
            if ri in used_rows or not isinstance(r, dict):
                continue
            if r.get('element_index') != target_el_idx:
                continue
            rb = row_boxes.get(ri)
            # If both had boxes and failed IoU >= min_iou, do not force-match onto a shifted element
            if ob is not None and rb is not None:
                continue
            used_ov.add(oi)
            used_rows.add(ri)
            matches.append((ov, r))
            break

    current_cal_sig = get_calibration_signature(pipeline_result.get('calibration'))
    chart_type = str(pipeline_result.get('chart_type', '')).lower()
    elements = pipeline_result.get('elements') if isinstance(pipeline_result.get('elements'), list) else []
    bars = pipeline_result.get('bars') if isinstance(pipeline_result.get('bars'), list) else []

    for ov, row in matches:
        el_idx = row.get('element_index')
        ov['element_index'] = el_idx
        if row.get('bbox'):
            norm_rb = _norm_box(row.get('bbox'))
            if norm_rb is not None:
                ov['bbox'] = norm_rb
        if isinstance(ov.get('row_uid'), str) and ov['row_uid']:
            row['_uid'] = ov['row_uid']

        fields_map = ov.get('fields') or {}
        orig_map = ov.get('original') if isinstance(ov.get('original'), dict) else {}
        src_map = ov.get('field_sources') if isinstance(ov.get('field_sources'), dict) else {}

        has_cal_field = any(k in CALIBRATED_VALUE_FIELDS for k in fields_map)
        prev_cal_sig = ov.get('calibration_signature')
        if isinstance(prev_cal_sig, list):
            # Rehydrate JSON-serialized list signature into nested tuples
            try:
                prev_cal_sig = tuple(
                    (str(p[0]), str(p[1]), (round(float(p[2][0]), 8), round(float(p[2][1]), 8)))
                    for p in prev_cal_sig
                )
            except Exception:
                prev_cal_sig = None

        cal_changed = bool(
            has_cal_field
            and prev_cal_sig is not None
            and current_cal_sig is not None
            and prev_cal_sig != current_cal_sig
        )
        if cal_changed:
            ov['possibly_outdated'] = True
        if ov.get('possibly_outdated'):
            row['_override_outdated'] = True
        else:
            row.pop('_override_outdated', None)

        row_orig = row.get('_original')
        if not isinstance(row_orig, dict):
            row_orig = {}
            row['_original'] = row_orig
        row_fs = row.get('_field_sources')
        if not isinstance(row_fs, dict):
            row_fs = {}
            row['_field_sources'] = row_fs

        for k, v in fields_map.items():
            if k not in row_orig:
                if not cal_changed and k in orig_map:
                    row_orig[k] = copy.deepcopy(orig_map[k])
                else:
                    row_orig[k] = copy.deepcopy(row.get(k))
            row[k] = copy.deepcopy(v)
            row_fs[k] = src_map.get(k, 'value_override')

            if k in ('outliers', 'outliers_str'):
                coerced_list = list(v) if isinstance(v, list) else []
                row_orig.setdefault('outliers', copy.deepcopy(orig_map.get('outliers', [])))
                row_orig.setdefault('outliers_str', copy.deepcopy(orig_map.get('outliers_str', '')))
                row['outliers'] = coerced_list
                row['outliers_str'] = ', '.join(str(x) for x in coerced_list)
            elif k == 'value_x':
                row_orig.setdefault('group', row.get('group', ''))
                row['group'] = '' if v is None else str(v)
            elif chart_type == 'pie':
                if k == 'percent':
                    row_orig.setdefault('value', row.get('value'))
                    row['value'] = (
                        float(v) / 100.0
                        if isinstance(v, (int, float)) and math.isfinite(float(v))
                        else None
                    )
                elif k == 'value':
                    row_orig.setdefault('percent', row.get('percent'))
                    row['percent'] = (
                        float(v) * 100.0
                        if isinstance(v, (int, float)) and math.isfinite(float(v))
                        else None
                    )
            elif chart_type == 'box' and k == 'median':
                row_orig.setdefault('value', row.get('value'))
                row['value'] = copy.deepcopy(v)
            elif chart_type == 'heatmap':
                if k == 'row_label':
                    row_orig.setdefault('outcome', row.get('outcome', ''))
                    row['outcome'] = copy.deepcopy(v)
                elif k == 'col_label':
                    row_orig.setdefault('group', row.get('group', ''))
                    row['group'] = copy.deepcopy(v)

        # Keep underlying element/bar in sync with applied value overrides
        if isinstance(el_idx, int) and el_idx >= 0:
            from visual.row_edit_service import RowEditService, evaluate_box_monotonicity
            targets = []
            if el_idx < len(elements) and isinstance(elements[el_idx], dict):
                targets.append(elements[el_idx])
            if el_idx < len(bars) and isinstance(bars[el_idx], dict) and (not targets or bars[el_idx] is not targets[0]):
                targets.append(bars[el_idx])
            for tgt in targets:
                for k, v in fields_map.items():
                    RowEditService._write_field_to_element(tgt, row, chart_type, k, v)
            if chart_type == 'box':
                if not evaluate_box_monotonicity(row):
                    row['_monotonicity_warning'] = True
                    for tgt in targets:
                        tgt['_monotonicity_warning'] = True
                else:
                    row.pop('_monotonicity_warning', None)
                    for tgt in targets:
                        tgt.pop('_monotonicity_warning', None)

        recompute_row_status(row)

    return rows


def derive_protocol_rows(
    pipeline_result: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
) -> List[ProtocolRow]:
    """Derive `protocol_rows` from the single source of truth (`elements`, `detections`,
    `calibration`, `baselines`, `context`, and `value_overrides`), preserving existing `_uid`s.
    """
    existing_rows = pipeline_result.get('protocol_rows')
    fresh_rows = build_protocol_rows(pipeline_result, context)
    if isinstance(existing_rows, list) and existing_rows:
        uid_by_idx = {
            r.get('element_index'): r.get('_uid')
            for r in existing_rows
            if isinstance(r, dict) and isinstance(r.get('_uid'), str) and r.get('_uid')
        }
        ov_uids = {
            ov.get('row_uid')
            for ov in (pipeline_result.get('value_overrides') or [])
            if isinstance(ov, dict) and ov.get('row_uid')
        }
        for r in fresh_rows:
            if r.get('_uid') not in ov_uids:
                prev_uid = uid_by_idx.get(r.get('element_index'))
                if prev_uid:
                    r['_uid'] = prev_uid
    return fresh_rows


# Context fields that can be filled non-destructively on edited rows
_CONTEXT_FIELDS = frozenset({'group', 'outcome', 'unit', 'error_bar_type', 'series_id', 'value_x'})


def ensure_row_uids(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Ensure every protocol row dict has a non-empty string '_uid'."""
    if not isinstance(rows, list):
        return []
    for row in rows:
        if isinstance(row, dict):
            uid = row.get('_uid')
            if not isinstance(uid, str) or not uid:
                row['_uid'] = uuid4().hex
    return rows


def merge_context_into_rows(
    existing_rows: List[Dict[str, Any]],
    pipeline_result: Dict[str, Any],
    context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Non-destructive context merge into existing protocol rows.

    - Untouched rows (review_status='auto' and _original is None): fully regenerated.
    - Edited rows (_original is not None): only empty context-derived fields are filled.
    """
    # Build fresh rows for reference
    fresh_rows = build_protocol_rows(pipeline_result, context)

    # Build lookup by element_index for matching
    fresh_by_idx: Dict[int, Dict[str, Any]] = {}
    for row in fresh_rows:
        fresh_by_idx[row.get('element_index', -1)] = row

    merged: List[Dict[str, Any]] = []
    seen_indices = set()
    has_value_overrides = bool(
        isinstance(pipeline_result.get('value_overrides'), list)
        and pipeline_result.get('value_overrides')
    )
    ov_indices = {
        ov.get('element_index')
        for ov in (pipeline_result.get('value_overrides') or [])
        if isinstance(ov, dict) and ov.get('element_index') is not None
    }
    ov_uids = {
        ov.get('row_uid')
        for ov in (pipeline_result.get('value_overrides') or [])
        if isinstance(ov, dict) and ov.get('row_uid')
    }

    for row in existing_rows:
        elem_idx = row.get('element_index', -1)
        existing_uid = row.get('_uid') if isinstance(row.get('_uid'), str) and row.get('_uid') else None
        is_untouched = (
            row.get('review_status') == 'auto'
            and row.get('_original') is None
        )
        is_override_backed = has_value_overrides and (
            elem_idx in ov_indices or (existing_uid is not None and existing_uid in ov_uids)
        )

        if (is_untouched or is_override_backed) and elem_idx in fresh_by_idx:
            # Fully replace with fresh derived row (which already includes value_overrides)
            fresh_row = fresh_by_idx[elem_idx]
            if existing_uid and elem_idx != -1 and elem_idx == fresh_row.get('element_index', -1):
                fresh_row['_uid'] = existing_uid
            elif not fresh_row.get('_uid'):
                fresh_row['_uid'] = uuid4().hex
            merged.append(fresh_row)
        else:
            # Preserve existing _uid on kept rows (or assign new if missing)
            if existing_uid:
                row['_uid'] = existing_uid
            else:
                row['_uid'] = uuid4().hex
            # Fill only empty context fields
            fresh = fresh_by_idx.get(elem_idx, {})
            for field in _CONTEXT_FIELDS:
                if field == 'series_id':
                    if not row.get('series_id') and fresh.get('series_id'):
                        row['series_id'] = fresh['series_id']
                elif field == 'value_x':
                    if row.get('value_x') is None and fresh.get('value_x') is not None:
                        row['value_x'] = fresh['value_x']
                else:
                    current = row.get(field, '')
                    if not current and fresh.get(field):
                        row[field] = fresh[field]
            if not row.get('axis') and fresh.get('axis'):
                row['axis'] = fresh['axis']
            row.setdefault('correction_count', 1 if row.get('review_status') == 'corrected' else 0)
            row.setdefault('edit_sources', 'value_override' if row.get('review_status') == 'corrected' else '')
            merged.append(row)
        seen_indices.add(elem_idx)

    # Add any new rows from fresh that weren't in existing
    for row in fresh_rows:
        if row.get('element_index', -1) not in seen_indices:
            if not row.get('_uid'):
                row['_uid'] = uuid4().hex
            merged.append(row)

    return merged
