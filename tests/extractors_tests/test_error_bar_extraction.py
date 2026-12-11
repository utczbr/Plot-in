# -*- coding: utf-8 -*-
"""
Tests for bar chart error bar extraction, dict unpacking, and validator fallback.
"""
import numpy as np
import pytest
from unittest.mock import MagicMock

from extractors.bar_extractor import BarExtractor
from extractors.error_bar_validator import ErrorBarValidator
from handlers.bar_handler import BarHandler


def test_bar_extractor_dict_unpacking_and_margin():
    """Verify BarExtractor handles associated_error_bar as a dict and calculates margin."""
    extractor = BarExtractor()
    img = np.zeros((200, 200, 3), dtype=np.uint8)

    # A single bar from y=50 to y=150, x=40 to x=60
    detections = {
        'bar': [{'xyxy': [40, 50, 60, 150], 'conf': 0.9}],
        'error_bar': [{'xyxy': [48, 30, 52, 70], 'conf': 0.85}],  # Span = 40px
    }

    # Calibration model: pixel -> value (e.g. y=150 -> 0.0, y=50 -> 10.0, slope = -0.1)
    # y=30 -> 12.0, y=70 -> 8.0 -> difference = 4.0, half-span = 2.0
    scale_model = lambda y: (150 - y) * 0.1

    result = extractor.extract(
        img=img,
        detections=detections,
        scale_model=scale_model,
        baseline_coord=150.0,
        img_dimensions={'width': 200, 'height': 200},
    )

    bars = result.get('bars', [])
    assert len(bars) == 1, "Expected 1 extracted bar"
    bar = bars[0]
    assert 'error_bar' in bar, "Bar should have associated error_bar"
    assert bar['error_bar']['bbox'] == [48, 30, 52, 70]
    assert pytest.approx(bar['error_bar']['margin'], 0.01) == 2.0


def test_error_bar_validator_relaxed_thresholds():
    """Verify ErrorBarValidator associates user-drawn error bars with aspect_ratio < 2.0."""
    validator = ErrorBarValidator()
    bar = {'xyxy': [100, 80, 140, 200]}  # width=40, height=120, cx=120
    # Error bar with wide caps: width=18, height=24 -> aspect_ratio = 24/18 = 1.33 < 2.0
    eb = {'xyxy': [111, 60, 129, 84]}

    enriched = validator.associate_and_validate([bar], [eb], 'vertical')
    assert len(enriched) == 1
    assert 'error_bar_validated' in enriched[0], "Should associate error bar despite aspect ratio < 2.0"
    eb_val = enriched[0]['error_bar_validated']
    assert eb_val['is_valid'] is True
    assert eb_val['bbox'] == [111, 60, 129, 84]


def test_bar_handler_end_to_end_error_bar():
    """Verify BarHandler.extract_values enriches bars with calibrated error bar margin."""
    handler = BarHandler(MagicMock(), MagicMock())
    img = np.zeros((300, 300, 3), dtype=np.uint8)

    detections = {
        'bar': [
            {'xyxy': [50, 100, 80, 250], 'conf': 0.95},
            {'xyxy': [150, 150, 180, 250], 'conf': 0.95},
        ],
        'error_bar': [
            {'xyxy': [63, 80, 67, 120], 'conf': 1.0},  # for bar 0, span=40px, half=20px
        ],
    }

    # Linear calibration: val = (250 - y) * 0.5 -> 20px = 10.0 units
    cal_func = lambda y: (250.0 - y) * 0.5
    calib = {'primary': MagicMock(func=cal_func)}
    baselines = MagicMock(baselines=[MagicMock(axis_id='y', value=250.0)])

    bars = handler.extract_values(img, detections, calib, baselines, 'vertical')
    assert len(bars) == 2
    # Bar 0 should have error_bar with margin=10.0
    assert 'error_bar' in bars[0]
    assert bars[0]['error_bar']['bbox'] == [63, 80, 67, 120]
    assert pytest.approx(bars[0]['error_bar']['margin'], 0.01) == 10.0
    # Bar 1 has no error bar
    assert 'error_bar' not in bars[1] or bars[1]['error_bar'] is None


def test_small_4px_and_2px_error_bars_validate_and_extract():
    """Verify 4 px end-to-end (±2 px internal) and 2 px error bars validate and extract cleanly."""
    validator = ErrorBarValidator()

    # 1. Vertical 4 px end-to-end error bar with 8 px wide T-caps on a 400 px tall bar
    v_bar = {'xyxy': [100, 100, 140, 500], 'conf': 0.95}
    v_eb_4px_capped = {'xyxy': [116, 98, 124, 102], 'conf': 1.0}  # width=8, height=4
    enriched_v4 = validator.associate_and_validate([v_bar], [v_eb_4px_capped], 'vertical')
    assert enriched_v4[0]['error_bar_validated']['is_valid'] is True
    assert enriched_v4[0]['error_bar_validated']['bbox'] == [116, 98, 124, 102]

    # 2. Vertical 2 px error bar with 2 px thin stem on a 400 px tall bar
    v_eb_2px = {'xyxy': [119, 99, 121, 101], 'conf': 1.0}  # width=2, height=2
    enriched_v2 = validator.associate_and_validate([v_bar], [v_eb_2px], 'vertical')
    assert enriched_v2[0]['error_bar_validated']['is_valid'] is True

    # 3. Horizontal 4 px end-to-end error bar on a 400 px wide bar
    h_bar = {'xyxy': [50, 100, 450, 140], 'conf': 0.95}
    h_eb_4px = {'xyxy': [448, 116, 452, 124], 'conf': 1.0}  # width=4, height=8
    enriched_h4 = validator.associate_and_validate([h_bar], [h_eb_4px], 'horizontal')
    assert enriched_h4[0]['error_bar_validated']['is_valid'] is True
    assert enriched_h4[0]['error_bar_validated']['bbox'] == [448, 116, 452, 124]

    # 4. End-to-end BarExtractor + BarHandler extraction for 4 px error bar on 400 px bar
    img = np.zeros((600, 300, 3), dtype=np.uint8)
    detections = {
        'bar': [v_bar],
        'error_bar': [v_eb_4px_capped],
    }
    scale_model = lambda y: (500.0 - y) * 0.5  # 4 px span -> 2.0 total -> margin 1.0

    ext_res = BarExtractor().extract(
        img=img,
        detections=detections,
        scale_model=scale_model,
        baseline_coord=500.0,
        img_dimensions={'width': 300, 'height': 600},
    )
    assert ext_res['bars'][0]['error_bar']['bbox'] == [116, 98, 124, 102]
    assert ext_res['bars'][0]['error_bar']['margin'] == pytest.approx(1.0, abs=1e-4)

    handler = BarHandler(MagicMock(), MagicMock())
    calib = {'primary': MagicMock(func=scale_model)}
    baselines = MagicMock(baselines=[MagicMock(axis_id='y', value=500.0)])
    h_bars = handler.extract_values(img, detections, calib, baselines, 'vertical')
    assert h_bars[0]['error_bar']['bbox'] == [116, 98, 124, 102]
    assert h_bars[0]['error_bar']['margin'] == pytest.approx(1.0, abs=1e-4)


def test_sub_2px_error_bar_is_rejected():
    """Verify error bars smaller than 2 px are rejected by validator and not associated."""
    validator = ErrorBarValidator()
    bar = {'xyxy': [100, 100, 140, 500]}
    tiny_eb = {'xyxy': [119, 99.5, 121, 100.5]}  # height=1.0 < 2.0

    range_valid, _, reason = validator.validate_reasonable_range(tiny_eb['xyxy'], bar['xyxy'], 'vertical')
    assert range_valid is False
    assert "Too small" in reason

    enriched = validator.associate_and_validate([bar], [tiny_eb], 'vertical')
    assert 'error_bar_validated' not in enriched[0]
