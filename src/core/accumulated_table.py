"""Accumulated Project Table & Manifest Service (Step 4).

Maintains a per-project manifest (`accumulated_protocol_manifest.json`) as the single
source of truth for the accumulated table and atomically regenerates
`accumulated_protocol.csv` using the full union schema (`ExportManager.PROTOCOL_COLUMNS`).

Pure Python module: ZERO Qt imports.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from core.export_manager import ExportManager, atomic_write_json, sanitize_csv_cell
from core.protocol_row_builder import build_protocol_rows
from core.review_state import derive_image_state

ACCUMULATED_CSV_FILENAME = "accumulated_protocol.csv"
ACCUMULATED_MANIFEST_FILENAME = "accumulated_protocol_manifest.json"

TABLE_STATE_NOT_ADDED = "not_added"
TABLE_STATE_IN_TABLE = "in_table"
TABLE_STATE_MODIFIED = "modified_since_add"


def row_composite_key(row: Dict[str, Any], fallback_idx: int = 0) -> Tuple[str, str, str, str]:
    """Composite upsert identity key: (source_file, page_index, chart_index, element_index)."""
    src = str(row.get("source_file") or "")
    page = "" if row.get("page_index") is None else str(row.get("page_index"))
    chart = "" if row.get("chart_index") is None else str(row.get("chart_index"))
    if not chart:
        chart = "0"
    elem = fallback_idx if row.get("element_index") is None else row.get("element_index")
    return (src, page, chart, str(elem))


def resolve_image_key(result: Dict[str, Any], stem: Optional[str] = None) -> str:
    """Resolve stable manifest key for an image analysis result."""
    if stem and str(stem).strip():
        return str(stem).strip()
    return ExportManager._resolve_result_unique_stem(result)


def _extract_or_derive_rows(
    result: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    rows = result.get("protocol_rows")
    if isinstance(rows, list) and rows:
        return [r for r in rows if isinstance(r, dict)]
    return build_protocol_rows(result, context or {})


def _canonical_row_dict(row: Dict[str, Any], columns: List[str], idx: int = 0) -> Dict[str, Any]:
    """Normalize a row to the exported union columns plus composite key metadata."""
    out: Dict[str, Any] = {}
    for col in columns:
        val = row.get(col)
        out[col] = "" if val is None else val
    out["element_index"] = idx if row.get("element_index") is None else row.get("element_index")
    if row.get("chart_index") is not None:
        out["chart_index"] = row.get("chart_index")
    return out


def compute_rows_hash(
    rows: List[Dict[str, Any]],
    columns: Optional[List[str]] = None,
) -> str:
    """Compute a deterministic SHA-256 digest of rows over the exported union columns."""
    active_cols = list(columns) if columns else list(ExportManager.PROTOCOL_COLUMNS)
    canonical = [
        {
            k: str(sanitize_csv_cell("" if r.get(k) is None else r.get(k, "")))
            for k in active_cols
        }
        for r in rows
        if isinstance(r, dict)
    ]
    payload = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_file_sha256(path: Union[str, Path]) -> Optional[str]:
    """Return hex SHA-256 of a file on disk, or None if it does not exist."""
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_accumulated_manifest(output_dir: Union[str, Path]) -> Dict[str, Any]:
    """Load the accumulated manifest from `output_dir`, or return an empty manifest structure."""
    manifest_path = Path(output_dir) / ACCUMULATED_MANIFEST_FILENAME
    if manifest_path.is_file():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("entries"), dict):
                return data
        except Exception:
            pass
    return {
        "schema_version": "1.0",
        "csv_filename": ACCUMULATED_CSV_FILENAME,
        "csv_sha256": None,
        "updated_at": None,
        "entries": {},
    }


def check_external_csv_modification(output_dir: Union[str, Path]) -> bool:
    """Return True if `accumulated_protocol.csv` exists and was modified outside Plot-in."""
    out_dir = Path(output_dir)
    csv_path = out_dir / ACCUMULATED_CSV_FILENAME
    if not csv_path.is_file():
        return False
    manifest = load_accumulated_manifest(out_dir)
    expected_sha = manifest.get("csv_sha256")
    if not expected_sha:
        return False
    actual_sha = compute_file_sha256(csv_path)
    return actual_sha is not None and actual_sha != expected_sha


def get_image_table_state(
    output_dir: Union[str, Path],
    result: Optional[Dict[str, Any]],
    stem: Optional[str] = None,
    context: Optional[Dict[str, Any]] = None,
) -> str:
    """Return 'not_added', 'in_table', or 'modified_since_add' for `result`."""
    if not isinstance(result, dict) or not output_dir:
        return TABLE_STATE_NOT_ADDED
    manifest = load_accumulated_manifest(output_dir)
    entries = manifest.get("entries") or {}
    img_key = resolve_image_key(result, stem=stem)
    entry = entries.get(img_key)
    if not isinstance(entry, dict):
        return TABLE_STATE_NOT_ADDED
    rows = _extract_or_derive_rows(result, context)
    current_hash = compute_rows_hash(rows)
    if entry.get("rows_hash") == current_hash:
        return TABLE_STATE_IN_TABLE
    return TABLE_STATE_MODIFIED


def summarize_rows_for_table(
    rows: List[Dict[str, Any]],
    threshold: float = 0.60,
) -> Dict[str, Any]:
    """Compute pre-addition diagnostic summary (row count, blank/uncalibrated values, low confidence)."""
    valid_rows = [r for r in rows if isinstance(r, dict)]
    total = len(valid_rows)
    blank_values = 0
    low_conf = 0
    for r in valid_rows:
        ct = str(r.get("chart_type") or "").lower()
        if ct == "box":
            if r.get("median") is None and r.get("value") is None:
                blank_values += 1
        else:
            if r.get("value") is None or r.get("value") == "":
                blank_values += 1
        conf = r.get("confidence")
        if conf is not None and conf != "":
            try:
                if float(conf) < threshold:
                    low_conf += 1
            except (TypeError, ValueError):
                pass
    return {
        "total_rows": total,
        "blank_value_rows": blank_values,
        "low_confidence_rows": low_conf,
    }


def _merge_external_csv_into_manifest(
    csv_path: Path,
    manifest: Dict[str, Any],
    columns: List[str],
) -> None:
    """Merge rows edited or added externally in `accumulated_protocol.csv` back into `manifest`."""
    if not csv_path.is_file():
        return
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            ext_rows = list(csv.DictReader(f))
    except Exception:
        return

    entries = manifest.setdefault("entries", {})
    # Build lookup from composite key -> (entry_key, row_index_in_entry)
    key_map: Dict[Tuple[str, str, str, str], Tuple[str, int]] = {}
    for e_key, entry in entries.items():
        if not isinstance(entry, dict):
            continue
        for r_idx, r in enumerate(entry.get("rows") or []):
            if isinstance(r, dict):
                key_map[row_composite_key(r, r_idx)] = (e_key, r_idx)

    external_unmatched: List[Dict[str, Any]] = []
    for ext_idx, ext_row in enumerate(ext_rows):
        ckey = row_composite_key(ext_row, ext_idx)
        if ckey in key_map:
            e_key, r_idx = key_map[ckey]
            target = entries[e_key]["rows"][r_idx]
            for col in columns:
                if col in ext_row:
                    target[col] = ext_row[col]
        else:
            external_unmatched.append(_canonical_row_dict(ext_row, columns, ext_idx))

    if external_unmatched:
        ext_entry_key = "__external_csv_rows__"
        entries[ext_entry_key] = {
            "image_key": ext_entry_key,
            "source_file": "external_csv",
            "chart_type": "mixed",
            "row_count": len(external_unmatched),
            "rows_hash": compute_rows_hash(external_unmatched, columns),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "rows": external_unmatched,
        }


def upsert_image_to_accumulated_table(
    output_dir: Union[str, Path],
    result: Dict[str, Any],
    *,
    stem: Optional[str] = None,
    context: Optional[Dict[str, Any]] = None,
    on_external_change: str = "overwrite",
    save_as_path: Optional[Union[str, Path]] = None,
    threshold: float = 0.60,
) -> Dict[str, Any]:
    """Upsert an image's protocol rows into the accumulated manifest and atomically regenerate the CSV.

    Args:
        output_dir: Project output directory containing the manifest and accumulated CSV.
        result: Image analysis result dictionary.
        stem: Optional unique stem for the image.
        context: Optional context dictionary if `protocol_rows` must be derived on-demand.
        on_external_change: Policy when `accumulated_protocol.csv` was modified externally:
            - 'overwrite': regenerate from manifest + new upsert.
            - 'merge': import external CSV changes into the manifest before upserting.
            - 'save_as_new': write the CSV to `save_as_path` without overwriting `accumulated_protocol.csv`.
            - 'abort': return `{'status': 'conflict'}` without modifying files.
        save_as_path: Target CSV path when `on_external_change == 'save_as_new'`.
        threshold: Low-confidence warning threshold for summary diagnostics.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = list(ExportManager.PROTOCOL_COLUMNS)

    external_modified = check_external_csv_modification(out_dir)
    if external_modified and on_external_change == "abort":
        return {
            "status": "conflict",
            "external_modified": True,
            "csv_path": str(out_dir / ACCUMULATED_CSV_FILENAME),
        }

    manifest = load_accumulated_manifest(out_dir)
    default_csv_path = out_dir / ACCUMULATED_CSV_FILENAME

    if external_modified and on_external_change == "merge":
        _merge_external_csv_into_manifest(default_csv_path, manifest, columns)

    raw_rows = _extract_or_derive_rows(result, context)
    summary = summarize_rows_for_table(raw_rows, threshold=threshold)

    # Deduplicate within the image by composite key (last wins) while preserving order
    deduped_by_key: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for idx, row in enumerate(raw_rows):
        ckey = row_composite_key(row, idx)
        deduped_by_key[ckey] = _canonical_row_dict(row, columns, idx)
    clean_rows = list(deduped_by_key.values())

    img_key = resolve_image_key(result, stem=stem)
    entries = manifest.setdefault("entries", {})
    was_present = img_key in entries
    rows_hash = compute_rows_hash(clean_rows, columns)
    now_iso = datetime.now(timezone.utc).isoformat()

    entries[img_key] = {
        "image_key": img_key,
        "source_file": str(result.get("image_file") or (clean_rows[0].get("source_file") if clean_rows else "")),
        "chart_type": str(result.get("chart_type") or ""),
        "row_count": len(clean_rows),
        "rows_hash": rows_hash,
        "updated_at": now_iso,
        "rows": clean_rows,
    }

    # Flatten all entries in insertion order
    all_rows: List[Dict[str, Any]] = []
    for entry in entries.values():
        if isinstance(entry, dict) and isinstance(entry.get("rows"), list):
            all_rows.extend(r for r in entry["rows"] if isinstance(r, dict))

    target_csv = (
        Path(save_as_path)
        if (on_external_change == "save_as_new" and save_as_path is not None)
        else default_csv_path
    )
    if not ExportManager.export_protocol_csv(all_rows, str(target_csv), columns=columns):
        raise RuntimeError(f"Failed to write accumulated CSV to {target_csv}")

    if target_csv == default_csv_path:
        manifest["csv_sha256"] = compute_file_sha256(default_csv_path)
    manifest["updated_at"] = now_iso

    manifest_path = out_dir / ACCUMULATED_MANIFEST_FILENAME
    atomic_write_json(manifest_path, manifest, compact=False, indent=2)

    action = "updated" if was_present else "added"
    return {
        "status": action,
        "image_key": img_key,
        "row_count": len(clean_rows),
        "total_table_rows": len(all_rows),
        "blank_value_rows": summary["blank_value_rows"],
        "low_confidence_rows": summary["low_confidence_rows"],
        "external_modified": external_modified,
        "csv_path": str(target_csv),
        "manifest_path": str(manifest_path),
        "rows_hash": rows_hash,
    }


def remove_image_from_accumulated_table(
    output_dir: Union[str, Path],
    result_or_key: Union[Dict[str, Any], str],
    *,
    stem: Optional[str] = None,
) -> Dict[str, Any]:
    """Remove an image's entry from the accumulated manifest (e.g. when split into child panels)
    and atomically regenerate ``accumulated_protocol.csv``.
    """
    out_dir = Path(output_dir)
    manifest_path = out_dir / ACCUMULATED_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return {"status": "not_found", "removed": False, "total_table_rows": 0}

    manifest = load_accumulated_manifest(out_dir)
    entries = manifest.setdefault("entries", {})
    if isinstance(result_or_key, dict):
        img_key = resolve_image_key(result_or_key, stem=stem)
    else:
        img_key = str(stem or result_or_key).strip()

    if img_key not in entries:
        return {
            "status": "not_found",
            "image_key": img_key,
            "removed": False,
            "total_table_rows": sum(
                len(e.get("rows") or []) for e in entries.values() if isinstance(e, dict)
            ),
        }

    entries.pop(img_key, None)
    columns = list(ExportManager.PROTOCOL_COLUMNS)
    all_rows: List[Dict[str, Any]] = []
    for entry in entries.values():
        if isinstance(entry, dict) and isinstance(entry.get("rows"), list):
            all_rows.extend(r for r in entry["rows"] if isinstance(r, dict))

    default_csv_path = out_dir / ACCUMULATED_CSV_FILENAME
    if not ExportManager.export_protocol_csv(all_rows, str(default_csv_path), columns=columns):
        raise RuntimeError(f"Failed to regenerate accumulated CSV at {default_csv_path}")

    now_iso = datetime.now(timezone.utc).isoformat()
    manifest["csv_sha256"] = compute_file_sha256(default_csv_path)
    manifest["updated_at"] = now_iso
    atomic_write_json(manifest_path, manifest, compact=False, indent=2)

    return {
        "status": "removed",
        "image_key": img_key,
        "removed": True,
        "total_table_rows": len(all_rows),
        "csv_path": str(default_csv_path),
        "manifest_path": str(manifest_path),
    }


def add_all_reviewed_to_accumulated_table(
    output_dir: Union[str, Path],
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Batch-upsert all reviewed `*_analysis.json` results in `output_dir` into the accumulated table."""
    out_dir = Path(output_dir)
    if not out_dir.is_dir():
        return {"images_added": 0, "images_updated": 0, "total_table_rows": 0, "csv_path": ""}

    added = 0
    updated = 0
    total_rows = 0
    csv_path_str = str(out_dir / ACCUMULATED_CSV_FILENAME)

    for json_file in sorted(out_dir.glob("*_analysis.json")):
        try:
            res = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(res, dict):
            continue
        if res.get("excluded_from_export") or res.get("split_into_panels"):
            continue
        if res.get("review_status") != "reviewed" and derive_image_state(res) != "reviewed":
            continue
        stem = json_file.name[: -len("_analysis.json")]
        report = upsert_image_to_accumulated_table(
            out_dir, res, stem=stem, context=context, on_external_change="overwrite"
        )
        if report["status"] == "added":
            added += 1
        elif report["status"] == "updated":
            updated += 1
        total_rows = report["total_table_rows"]
        csv_path_str = report["csv_path"]

    return {
        "images_added": added,
        "images_updated": updated,
        "total_table_rows": total_rows,
        "csv_path": csv_path_str,
    }
