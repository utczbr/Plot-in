# -*- coding: utf-8 -*-
"""
Regression tests for bar and histogram value extraction when the axis baseline is non-zero
(e.g., truncated axes starting at 1.6, fold-change axes anchored at 1.0, or logarithmic scales).
"""
from unittest.mock import MagicMock

import numpy as np
import pytest

from core.protocol_row_builder import build_protocol_rows
from extractors.bar_extractor import BarExtractor
from extractors.histogram_extractor import HistogramExtractor
from handlers.bar_handler import BarHandler


def test_vertical_bar_truncated_nonzero_baseline():
    """Bars on a truncated Y-axis (1.6 to 2.3) must report their calibrated axis value, not value - 1.6."""
    extractor = BarExtractor()
    img = np.zeros((500, 400, 3), dtype=np.uint8)

    # Linear Y calibration: y=400 -> 1.6, y=50 -> 2.3 (slope = -0.002 / px)
    scale_model = lambda y: 1.6 + (400.0 - float(y)) * 0.002
    baseline_coord = 400.0

    # Bar tops at:
    #   y=107 -> 2.186
    #   y=317 -> 1.766
    #   y=252 -> 1.896
    detections = {
        "bar": [
            {"xyxy": [50, 107, 90, 400], "conf": 0.95},
            {"xyxy": [130, 317, 170, 400], "conf": 0.95},
            {"xyxy": [210, 252, 250, 400], "conf": 0.95},
        ],
    }

    res = extractor.extract(
        img=img,
        detections=detections,
        scale_model=scale_model,
        baseline_coord=baseline_coord,
        img_dimensions={"width": 400, "height": 500},
    )

    bars = res["bars"]
    assert len(bars) == 3
    assert bars[0]["estimated_value"] == pytest.approx(2.186, abs=1e-4)
    assert bars[1]["estimated_value"] == pytest.approx(1.766, abs=1e-4)
    assert bars[2]["estimated_value"] == pytest.approx(1.896, abs=1e-4)


def test_vertical_bar_nonzero_baseline_up_and_down():
    """Fold-change style chart anchored at baseline=1.0 with bars extending both above and below 1.0."""
    extractor = BarExtractor()
    img = np.zeros((400, 300, 3), dtype=np.uint8)

    # y=200 -> 1.0, slope = -0.01 / px (y=50 -> 2.5, y=260 -> 0.4)
    scale_model = lambda y: 1.0 + (200.0 - float(y)) * 0.01
    baseline_coord = 200.0

    detections = {
        "bar": [
            {"xyxy": [40, 50, 80, 200], "conf": 0.95},   # Up to 2.5
            {"xyxy": [140, 200, 180, 260], "conf": 0.95},  # Down to 0.4
        ],
    }

    res = extractor.extract(
        img=img,
        detections=detections,
        scale_model=scale_model,
        baseline_coord=baseline_coord,
        img_dimensions={"width": 300, "height": 400},
    )

    bars = res["bars"]
    assert len(bars) == 2
    assert bars[0]["estimated_value"] == pytest.approx(2.5, abs=1e-4)
    assert bars[1]["estimated_value"] == pytest.approx(0.4, abs=1e-4)


def test_vertical_bar_zero_baseline_with_positive_and_negative():
    """Zero-baseline bars (positive and negative) continue to extract exact signed values."""
    extractor = BarExtractor()
    img = np.zeros((400, 300, 3), dtype=np.uint8)

    scale_model = lambda y: (200.0 - float(y)) * 0.5
    baseline_coord = 200.0

    detections = {
        "bar": [
            {"xyxy": [40, 100, 80, 200], "conf": 0.95},   # +50.0
            {"xyxy": [140, 200, 180, 280], "conf": 0.95},  # -40.0
        ],
    }

    res = extractor.extract(
        img=img,
        detections=detections,
        scale_model=scale_model,
        baseline_coord=baseline_coord,
        img_dimensions={"width": 300, "height": 400},
    )

    bars = res["bars"]
    assert bars[0]["estimated_value"] == pytest.approx(50.0, abs=1e-4)
    assert bars[1]["estimated_value"] == pytest.approx(-40.0, abs=1e-4)


def test_vertical_bar_log_scale_baseline_one():
    """Log-scale bar chart anchored at y=1 must report 10 and 100, not 9 and 99."""
    extractor = BarExtractor()
    img = np.zeros((400, 300, 3), dtype=np.uint8)

    # y=300 -> 10^0 = 1, y=200 -> 10^1 = 10, y=100 -> 10^2 = 100
    scale_model = lambda y: 10.0 ** ((300.0 - float(y)) / 100.0)
    baseline_coord = 300.0

    detections = {
        "bar": [
            {"xyxy": [50, 200, 90, 300], "conf": 0.95},
            {"xyxy": [150, 100, 190, 300], "conf": 0.95},
        ],
    }

    res = extractor.extract(
        img=img,
        detections=detections,
        scale_model=scale_model,
        baseline_coord=baseline_coord,
        img_dimensions={"width": 300, "height": 400},
    )

    bars = res["bars"]
    assert bars[0]["estimated_value"] == pytest.approx(10.0, abs=1e-4)
    assert bars[1]["estimated_value"] == pytest.approx(100.0, abs=1e-4)


def test_horizontal_bar_truncated_nonzero_baseline():
    """Horizontal bars on a truncated X-axis (starting at 1.6) report true calibrated X values."""
    extractor = BarExtractor()
    img = np.zeros((300, 500, 3), dtype=np.uint8)

    # x=100 -> 1.6, slope = +0.002 / px (x=393 -> 2.186, x=183 -> 1.766)
    scale_model = lambda x: 1.6 + (float(x) - 100.0) * 0.002

    detections = {
        "bar": [
            {"xyxy": [100, 40, 393, 80], "conf": 0.95},
            {"xyxy": [100, 120, 183, 160], "conf": 0.95},
        ],
    }

    # Both geometric baseline (x=100 -> 1.6) and extrapolated zero baseline (x=-700 -> 0.0)
    for bl in (100.0, -700.0):
        res = extractor.extract(
            img=img,
            detections=detections,
            scale_model=scale_model,
            baseline_coord=bl,
            img_dimensions={"width": 500, "height": 300},
        )
        bars = res["bars"]
        assert len(bars) == 2
        assert bars[0]["estimated_value"] == pytest.approx(2.186, abs=1e-4)
        assert bars[1]["estimated_value"] == pytest.approx(1.766, abs=1e-4)


def test_dual_axis_bar_with_nonzero_secondary_baseline():
    """Dual-axis extraction preserves non-zero baseline on secondary axis independently."""
    extractor = BarExtractor()
    bars_det = [
        {"xyxy": [100, 300, 150, 500], "conf": 0.95},  # Primary: 0..200 -> 200
        {"xyxy": [700, 300, 750, 500], "conf": 0.95},  # Secondary: starts at 100 -> 300
    ]
    scale_primary = lambda y: (500.0 - float(y)) * 1.0
    scale_secondary = lambda y: 100.0 + (500.0 - float(y)) * 1.0

    res = extractor.extract(
        img=None,
        detections={"bar": bars_det},
        scale_model=scale_primary,
        baseline_coord=500.0,
        img_dimensions={"width": 1000, "height": 600},
        secondary_scale_model=scale_secondary,
        secondary_baseline=500.0,
        dual_axis_threshold_x=400.0,
    )

    assert res["bars"][0]["estimated_value"] == pytest.approx(200.0, abs=1e-4)
    assert res["bars"][1]["estimated_value"] == pytest.approx(300.0, abs=1e-4)


def test_histogram_extractor_nonzero_baseline_vertical_and_horizontal():
    """HistogramExtractor preserves true calibrated values on non-zero baselines."""
    ext = HistogramExtractor()

    # Vertical histogram with baseline at y=300 -> value 50.0
    v_img = np.zeros((400, 300, 3), dtype=np.uint8)
    v_scale = lambda y: 50.0 + (300.0 - float(y)) * 0.5
    v_dets = {
        "bar": [
            {"xyxy": [40, 200, 80, 300], "conf": 0.9},   # 100.0
            {"xyxy": [80, 100, 120, 300], "conf": 0.9},  # 150.0
        ]
    }
    v_res = ext.extract(
        img=v_img,
        detections=v_dets,
        scale_model=v_scale,
        baseline_coord=300.0,
        img_dimensions={"width": 300, "height": 400},
    )
    assert v_res["bars"][0]["estimated_value"] == pytest.approx(100.0, abs=1e-4)
    assert v_res["bars"][1]["estimated_value"] == pytest.approx(150.0, abs=1e-4)

    # Horizontal histogram with baseline at x=80 -> value 10.0
    h_img = np.zeros((300, 400, 3), dtype=np.uint8)
    h_scale = lambda x: 10.0 + (float(x) - 80.0) * 0.25
    h_dets = {
        "bar": [
            {"xyxy": [80, 40, 200, 70], "conf": 0.9},   # 40.0
            {"xyxy": [80, 70, 280, 100], "conf": 0.9},  # 60.0
        ]
    }
    h_res = ext.extract(
        img=h_img,
        detections=h_dets,
        scale_model=h_scale,
        baseline_coord=80.0,
        img_dimensions={"width": 400, "height": 300},
    )
    assert h_res["bars"][0]["estimated_value"] == pytest.approx(40.0, abs=1e-4)
    assert h_res["bars"][1]["estimated_value"] == pytest.approx(60.0, abs=1e-4)


def test_bar_handler_and_protocol_rows_nonzero_baseline_consistency():
    """End-to-end BarHandler + build_protocol_rows reports true value AND calibrated non-zero baseline."""
    handler = BarHandler(MagicMock(), MagicMock())
    img = np.zeros((500, 400, 3), dtype=np.uint8)

    # y=400 -> 1.6014, slope = -0.002 / px
    cal_func = lambda y: 1.6014 + (400.0 - float(y)) * 0.002
    calib = {"primary": MagicMock(func=cal_func)}
    baselines = MagicMock(baselines=[MagicMock(axis_id="y", value=400.0)])

    detections = {
        "bar": [
            {"xyxy": [60, 107.49, 100, 400.0], "conf": 0.95},  # 2.18642
        ],
        "error_bar": [
            {"xyxy": [78, 81.295, 82, 133.685], "conf": 0.9},  # ±0.05239
        ],
    }

    bars = handler.extract_values(img, detections, calib, baselines, "vertical")
    assert len(bars) == 1
    assert bars[0]["estimated_value"] == pytest.approx(2.18642, abs=1e-4)
    assert bars[0]["error_bar"]["margin"] == pytest.approx(0.05239, abs=1e-4)

    rows = build_protocol_rows(
        {
            "chart_type": "bar",
            "elements": bars,
            "baselines": [{"axis_id": "y", "value": 400.0}],
            "calibration": {"primary": {"func": cal_func}},
        }
    )
    assert len(rows) == 1
    assert rows[0]["value"] == pytest.approx(2.18642, abs=1e-4)
    assert rows[0]["baseline_value"] == pytest.approx(1.6014, abs=1e-4)
    assert rows[0]["error_bar_value"] == pytest.approx(0.05239, abs=1e-4)
