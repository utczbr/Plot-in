# -*- coding: utf-8 -*-
"""
Core Panel Splitter & Rotation Service (pure Python — zero Qt imports).

Provides:
- Panel proposal extraction and class-agnostic NMS from ``type_detect.onnx`` detections.
- Lossless 90-degree image rotation and coordinate mapping between rotated and unrotated views.
- High-DPI vector re-rendering of PDF sub-rectangles when a parent image carries PDF provenance
  (``source_document``, ``page_index``, ``pdf_rect``), with transparent fallback to raster cropping.
- Materializing cropped/rotated child panel PNGs with preserved, JSON-safe provenance metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PanelCropSpec:
    """Specification for a single panel crop in the current (possibly rotated) view coordinates."""

    xyxy: Tuple[int, int, int, int]
    rotation_deg: int = 0
    label: Optional[str] = None
    chart_type: Optional[str] = None


@dataclass
class SplitPanelOutput:
    """Materialized child panel file and its provenance metadata."""

    image_path: Path
    provenance: Dict[str, Any]
    panel_index: int
    display_name: str
    crop_bbox: List[int]
    rotation_deg: int
    rendered_from_pdf: bool = False
    chart_type_hint: Optional[str] = None


def read_image_bgr(path: Union[str, Path]) -> Optional[np.ndarray]:
    """Read an image into a BGR numpy array safely across Windows/macOS/Linux (including Unicode paths)."""
    p = Path(str(path))
    if not p.is_file():
        return None
    try:
        raw = p.read_bytes()
        if not raw:
            return None
        buf = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            return img
    except Exception as exc:
        logger.debug("imdecode read failed for %s: %s", p, exc)
    return None


def write_image_png(path: Union[str, Path], img_bgr: np.ndarray) -> bool:
    """Write a BGR numpy array as PNG safely across Windows/macOS/Linux (including Unicode paths)."""
    p = Path(str(path))
    ok, encoded = cv2.imencode(".png", img_bgr)
    if not ok or encoded is None:
        return False
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(encoded.tobytes())
    return True


def normalize_rotation_deg(rotation_deg: int) -> int:
    """Normalize any rotation angle to {0, 90, 180, 270} degrees clockwise."""
    step = int(round(float(rotation_deg) / 90.0)) % 4
    return step * 90


def rotate_image_90(img: np.ndarray, rotation_deg: int) -> np.ndarray:
    """Rotate a numpy image clockwise by a multiple of 90 degrees (0, 90, 180, 270)."""
    angle = normalize_rotation_deg(rotation_deg)
    if angle == 0:
        return img.copy()
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


def rotate_bbox_90(
    xyxy: Sequence[float],
    img_w: int,
    img_h: int,
    delta_deg: int,
) -> Tuple[int, int, int, int]:
    """Transform a bounding box ``(x1, y1, x2, y2)`` when an image of size ``(img_w, img_h)``
    is rotated clockwise by ``delta_deg`` (0, 90, 180, 270).
    """
    x1, y1, x2, y2 = [float(v) for v in xyxy[:4]]
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    angle = normalize_rotation_deg(delta_deg)

    if angle == 0:
        nx1, ny1, nx2, ny2 = x1, y1, x2, y2
        nw, nh = img_w, img_h
    elif angle == 90:
        # (x, y) -> (img_h - y, x)
        nx1, ny1 = img_h - y2, x1
        nx2, ny2 = img_h - y1, x2
        nw, nh = img_h, img_w
    elif angle == 180:
        # (x, y) -> (img_w - x, img_h - y)
        nx1, ny1 = img_w - x2, img_h - y2
        nx2, ny2 = img_w - x1, img_h - y1
        nw, nh = img_w, img_h
    else:  # 270 CW == 90 CCW
        # (x, y) -> (y, img_w - x)
        nx1, ny1 = y1, img_w - x2
        nx2, ny2 = y2, img_w - x1
        nw, nh = img_h, img_w

    ix1 = max(0, min(nw, int(round(min(nx1, nx2)))))
    iy1 = max(0, min(nh, int(round(min(ny1, ny2)))))
    ix2 = max(0, min(nw, int(round(max(nx1, nx2)))))
    iy2 = max(0, min(nh, int(round(max(ny1, ny2)))))
    return (ix1, iy1, ix2, iy2)


def _bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in box_b[:4]]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def propose_panels_from_detections(
    det_results: Iterable[Dict[str, Any]],
    img_shape: Tuple[int, ...],
    *,
    conf_threshold: float = 0.25,
    min_size: int = 50,
    iou_threshold: float = 0.50,
    padding: int = 16,
    class_map: Optional[Dict[int, str]] = None,
) -> List[Dict[str, Any]]:
    """Convert raw ``type_detect`` detections into deduplicated, sorted panel proposals.

    Returns a list of JSON-safe dicts: ``{"xyxy": [x1, y1, x2, y2], "chart_type": str, "conf": float}``.
    """
    if not det_results or not img_shape or len(img_shape) < 2:
        return []

    img_h, img_w = int(img_shape[0]), int(img_shape[1])
    if img_w <= 0 or img_h <= 0:
        return []

    if class_map is None:
        try:
            from core.class_maps import CLASS_MAP_TYPE_DETECT
            class_map = CLASS_MAP_TYPE_DETECT
        except Exception:
            class_map = {}

    candidates: List[Dict[str, Any]] = []
    for d in det_results:
        if not isinstance(d, dict):
            continue
        conf = float(d.get("conf", 0.0) or 0.0)
        if conf < conf_threshold:
            continue
        xyxy = d.get("xyxy") or d.get("bbox")
        if not xyxy or len(xyxy) < 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in xyxy[:4]]
        x1, x2 = max(0.0, min(x1, x2)), min(float(img_w), max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(float(img_h), max(y1, y2))
        if (x2 - x1) < min_size or (y2 - y1) < min_size:
            continue

        chart_type = d.get("chart_type") or d.get("class_name")
        if not chart_type and "cls" in d:
            try:
                chart_type = class_map.get(int(d["cls"]), "chart")
            except (TypeError, ValueError):
                chart_type = "chart"
        candidates.append({
            "raw_xyxy": [x1, y1, x2, y2],
            "chart_type": str(chart_type or "chart"),
            "conf": round(conf, 4),
        })

    if not candidates:
        return []

    # Class-agnostic NMS so duplicate class predictions on the same panel collapse to one
    candidates.sort(key=lambda item: item["conf"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in candidates:
        if any(_bbox_iou(cand["raw_xyxy"], k["raw_xyxy"]) >= iou_threshold for k in kept):
            continue
        kept.append(cand)

    # Apply small safe padding and sort reading order (top-to-bottom bands, then left-to-right)
    proposals: List[Dict[str, Any]] = []
    for item in kept:
        x1, y1, x2, y2 = item["raw_xyxy"]
        px1 = max(0, int(round(x1)) - padding)
        py1 = max(0, int(round(y1)) - padding)
        px2 = min(img_w, int(round(x2)) + padding)
        py2 = min(img_h, int(round(y2)) + padding)
        proposals.append({
            "xyxy": [px1, py1, px2, py2],
            "chart_type": item["chart_type"],
            "conf": item["conf"],
        })

    # Reading-order sort: row band tolerance ~ 15% of image height
    band_h = max(30, int(round(img_h * 0.15)))
    proposals.sort(key=lambda p: (p["xyxy"][1] // band_h, p["xyxy"][0], p["xyxy"][1]))
    return proposals


def detect_panels_in_image(
    img: np.ndarray,
    model_manager: Optional[Any],
    *,
    conf_threshold: float = 0.25,
    padding: int = 16,
) -> List[Dict[str, Any]]:
    """Run ``type_detect.onnx`` on an image to propose individual chart panels."""
    if img is None or getattr(img, "size", 0) == 0 or model_manager is None:
        return []

    try:
        type_detect_model = None
        models_dict = getattr(model_manager, "_models", None)
        if isinstance(models_dict, dict):
            if models_dict.get("type_detect") is not None:
                type_detect_model = model_manager.get_model("type_detect")
            elif models_dict.get("chart_detector") is not None:
                type_detect_model = model_manager.get_model("chart_detector")
        elif hasattr(model_manager, "get_model"):
            type_detect_model = model_manager.get_model("type_detect")

        if type_detect_model is None:
            return []

        from core.class_maps import CLASS_MAP_TYPE_DETECT
        from utils.inference import run_inference_on_image

        raw_dets = run_inference_on_image(
            type_detect_model,
            img,
            conf_threshold,
            CLASS_MAP_TYPE_DETECT,
            input_size=(640, 640),
            model_output_type="yolo_nms",
        )
        return propose_panels_from_detections(
            raw_dets,
            img.shape,
            conf_threshold=conf_threshold,
            padding=padding,
            class_map=CLASS_MAP_TYPE_DETECT,
        )
    except Exception as exc:
        logger.debug("Panel auto-detection skipped/failed: %s", exc)
        return []


def map_crop_to_pdf_rect(
    crop_xyxy: Sequence[float],
    img_size: Tuple[int, int],
    parent_pdf_rect: Sequence[float],
) -> Tuple[float, float, float, float]:
    """Map an image-pixel crop ``(x1, y1, x2, y2)`` into PDF page point coordinates."""
    img_w, img_h = float(img_size[0]), float(img_size[1])
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Invalid image size for PDF mapping: {img_size}")
    px0, py0, px1, py1 = [float(v) for v in parent_pdf_rect[:4]]
    x1, y1, x2, y2 = [float(v) for v in crop_xyxy[:4]]
    x1, x2 = max(0.0, min(x1, x2)), min(img_w, max(x1, x2))
    y1, y2 = max(0.0, min(y1, y2)), min(img_h, max(y1, y2))

    pdf_w = px1 - px0
    pdf_h = py1 - py0
    sub_x0 = px0 + (x1 / img_w) * pdf_w
    sub_y0 = py0 + (y1 / img_h) * pdf_h
    sub_x1 = px0 + (x2 / img_w) * pdf_w
    sub_y1 = py0 + (y2 / img_h) * pdf_h
    return (sub_x0, sub_y0, sub_x1, sub_y1)


def render_pdf_subrect(
    pdf_path: Union[str, Path],
    page_index: int,
    sub_rect: Sequence[float],
    *,
    dpi: int = 350,
    max_dimension: int = 4096,
) -> Optional[np.ndarray]:
    """Re-render a sub-rectangle directly from a vector PDF page at high DPI.

    Args:
        pdf_path: Path to the source PDF file.
        page_index: 1-based page number (as stored in Plot-in provenance).
        sub_rect: ``(x0, y0, x1, y1)`` in PDF points.
        dpi: Target rasterization DPI.
        max_dimension: Safety cap on rendered pixel width/height to prevent OOM.

    Returns:
        BGR numpy array, or ``None`` if PyMuPDF is unavailable or rendering fails.
    """
    pdf_file = Path(str(pdf_path))
    if not pdf_file.is_file():
        return None
    if page_index is None or int(page_index) < 1:
        return None

    try:
        import fitz  # PyMuPDF
    except Exception:
        return None

    try:
        doc = fitz.open(str(pdf_file))
        try:
            idx0 = int(page_index) - 1
            if idx0 < 0 or idx0 >= len(doc):
                return None
            page = doc[idx0]
            rect = fitz.Rect(
                float(sub_rect[0]),
                float(sub_rect[1]),
                float(sub_rect[2]),
                float(sub_rect[3]),
            )
            rect = rect & page.rect  # Intersect with page bounds
            if rect.is_empty or rect.width < 4.0 or rect.height < 4.0:
                return None

            zoom = float(dpi) / 72.0
            est_w = rect.width * zoom
            est_h = rect.height * zoom
            if max(est_w, est_h) > max_dimension:
                zoom *= max_dimension / max(est_w, est_h)

            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=rect, alpha=False)
            if pix.width < 10 or pix.height < 10:
                return None

            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 3:
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            if pix.n == 4:
                return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            if pix.n == 1:
                return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            return None
        finally:
            doc.close()
    except Exception as exc:
        logger.warning("High-DPI PDF subrect render failed for %s p.%s: %s", pdf_file.name, page_index, exc)
        return None


def _next_available_crop_path(crops_dir: Path, base_stem: str, suffix_tag: str) -> Path:
    """Allocate a non-colliding PNG path inside ``crops_dir``."""
    candidate = crops_dir / f"{base_stem}_{suffix_tag}.png"
    if not candidate.exists():
        return candidate
    rev = 2
    while True:
        candidate = crops_dir / f"{base_stem}_{suffix_tag}_v{rev}.png"
        if not candidate.exists():
            return candidate
        rev += 1


def materialize_panel_crops(
    parent_image_path: Union[str, Path],
    specs: Sequence[PanelCropSpec],
    output_dir: Union[str, Path],
    *,
    view_rotation_deg: int = 0,
    parent_provenance: Optional[Dict[str, Any]] = None,
    high_res_pdf_dpi: int = 350,
    min_crop_px: int = 16,
) -> List[SplitPanelOutput]:
    """Crop (and optionally rotate) one or more panels from ``parent_image_path``.

    Coordinates in each ``PanelCropSpec.xyxy`` are interpreted in the parent image *after*
    applying ``view_rotation_deg`` (the orientation shown in the interactive splitter dialog).
    When ``parent_provenance`` carries a valid ``source_document``, ``page_index``, and
    ``pdf_rect``, each crop is re-rendered directly from the vector PDF at ``high_res_pdf_dpi``
    and then rotated—falling back seamlessly to slicing the raster parent image.
    """
    parent_path = Path(str(parent_image_path))
    if not parent_path.is_file():
        raise FileNotFoundError(f"Parent image not found: {parent_path}")

    parent_bgr = read_image_bgr(parent_path)
    if parent_bgr is None or parent_bgr.size == 0:
        raise ValueError(f"Failed to read parent image: {parent_path}")

    orig_h, orig_w = parent_bgr.shape[:2]
    norm_view_rot = normalize_rotation_deg(view_rotation_deg)
    rotated_view_bgr = rotate_image_90(parent_bgr, norm_view_rot)
    view_h, view_w = rotated_view_bgr.shape[:2]

    crops_dir = Path(output_dir) / "panel_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    prov_base = dict(parent_provenance) if isinstance(parent_provenance, dict) else {}
    pdf_source = prov_base.get("source_document")
    pdf_page = prov_base.get("page_index")
    parent_pdf_rect = prov_base.get("pdf_rect")
    can_render_pdf = (
        bool(pdf_source)
        and Path(str(pdf_source)).is_file()
        and str(pdf_source).lower().endswith(".pdf")
        and pdf_page is not None
        and isinstance(parent_pdf_rect, (list, tuple))
        and len(parent_pdf_rect) == 4
    )

    total_panels = len(specs)
    outputs: List[SplitPanelOutput] = []

    for idx, spec in enumerate(specs, start=1):
        x1, y1, x2, y2 = [int(round(float(v))) for v in spec.xyxy[:4]]
        x1, x2 = max(0, min(x1, x2)), min(view_w, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(view_h, max(y1, y2))

        if (x2 - x1) < min_crop_px or (y2 - y1) < min_crop_px:
            logger.warning("Skipping tiny panel crop #%d (%dx%d px)", idx, x2 - x1, y2 - y1)
            continue

        total_rot = normalize_rotation_deg(norm_view_rot + int(spec.rotation_deg or 0))
        # Map crop box from rotated-view coords back into unrotated parent image coords
        unrot_xyxy = rotate_bbox_90((x1, y1, x2, y2), view_w, view_h, (360 - norm_view_rot) % 360)

        crop_bgr: Optional[np.ndarray] = None
        rendered_from_pdf = False
        child_pdf_rect: Optional[List[float]] = None

        if can_render_pdf:
            try:
                sub_rect = map_crop_to_pdf_rect(unrot_xyxy, (orig_w, orig_h), parent_pdf_rect)
                child_pdf_rect = [round(float(v), 3) for v in sub_rect]
                pdf_crop = render_pdf_subrect(
                    pdf_source,
                    int(pdf_page),
                    sub_rect,
                    dpi=high_res_pdf_dpi,
                )
                if pdf_crop is not None and pdf_crop.size > 0:
                    crop_bgr = rotate_image_90(pdf_crop, total_rot)
                    rendered_from_pdf = True
            except Exception as exc:
                logger.debug("PDF sub-rect render fallback to raster for panel %d: %s", idx, exc)

        if crop_bgr is None:
            raw_slice = rotated_view_bgr[y1:y2, x1:x2]
            if raw_slice.size == 0:
                continue
            crop_bgr = rotate_image_90(raw_slice, int(spec.rotation_deg or 0))

        # Build clean, descriptive filename
        if total_panels == 1 and total_rot != 0 and (x1, y1, x2, y2) == (0, 0, view_w, view_h):
            suffix_tag = f"rot{total_rot}"
        else:
            suffix_tag = f"panel{idx:02d}" if total_rot == 0 else f"panel{idx:02d}_rot{total_rot}"

        out_path = _next_available_crop_path(crops_dir, parent_path.stem, suffix_tag)
        ok = write_image_png(out_path, crop_bgr)
        if not ok:
            raise OSError(f"Failed to write panel crop image: {out_path}")

        # Build child provenance preserving PDF source_document/page_index and parent linkage
        child_prov: Dict[str, Any] = {}
        if pdf_source:
            child_prov["source_document"] = str(pdf_source)
        if pdf_page is not None:
            child_prov["page_index"] = int(pdf_page)
        parent_fig = prov_base.get("figure_id")
        if parent_fig:
            child_prov["figure_id"] = f"{parent_fig}_p{idx:02d}"
        else:
            child_prov["figure_id"] = f"{parent_path.stem}_{suffix_tag}"
        if child_pdf_rect is not None and total_rot == 0:
            child_prov["pdf_rect"] = child_pdf_rect

        child_prov["parent_image"] = str(parent_path)
        child_prov["panel_index"] = idx
        child_prov["panel_total"] = total_panels
        child_prov["crop_bbox"] = [int(v) for v in unrot_xyxy]
        child_prov["rotation_deg"] = total_rot
        if rendered_from_pdf:
            child_prov["rendered_from_pdf"] = True
            child_prov["render_dpi"] = int(high_res_pdf_dpi)

        outputs.append(
            SplitPanelOutput(
                image_path=out_path,
                provenance=child_prov,
                panel_index=idx,
                display_name=out_path.name,
                crop_bbox=[int(v) for v in unrot_xyxy],
                rotation_deg=total_rot,
                rendered_from_pdf=rendered_from_pdf,
                chart_type_hint=spec.chart_type,
            )
        )

    return outputs
