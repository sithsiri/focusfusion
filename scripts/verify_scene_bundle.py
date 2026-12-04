#!/usr/bin/env python3
"""Validate an exported FocusFusion Scene Bundle v1 directory."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def read_png_ihdr(path: Path) -> tuple[int, int, int, int]:
    """Return (width, height, bit_depth, color_type) from a PNG IHDR chunk."""
    with path.open("rb") as f:
        header = f.read(29)
    if len(header) < 29:
        raise ValueError(f"{path}: truncated PNG file ({len(header)} bytes)")
    if header[:8] != PNG_SIGNATURE:
        raise ValueError(f"{path}: invalid PNG signature")
    length, chunk_type = struct.unpack(">I4s", header[8:16])
    if chunk_type != b"IHDR" or length != 13:
        raise ValueError(f"{path}: invalid IHDR chunk ({chunk_type!r}, len={length})")
    width, height, bit_depth, color_type, _comp, _filt, _inter = struct.unpack(
        ">IIBBBBB", header[16:29]
    )
    return width, height, bit_depth, color_type


def validate_intrinsics(obj: Any, label: str, errors: list[str]) -> tuple[int, int] | None:
    if not isinstance(obj, dict):
        errors.append(f"intrinsics.{label} must be an object")
        return None
    width = obj.get("width")
    height = obj.get("height")
    matrix = obj.get("matrix_3x3_row_major")
    ref_dims = obj.get("reference_dimensions")

    if not isinstance(width, int) or width <= 0:
        errors.append(f"intrinsics.{label}.width must be positive int (got {width!r})")
    if not isinstance(height, int) or height <= 0:
        errors.append(f"intrinsics.{label}.height must be positive int (got {height!r})")
    if not isinstance(matrix, list) or len(matrix) != 9 or not all(
        isinstance(x, (int, float)) and math.isfinite(x) for x in matrix
    ):
        errors.append(f"intrinsics.{label}.matrix_3x3_row_major must be 9 finite numbers")
    if (
        not isinstance(ref_dims, list)
        or len(ref_dims) != 2
        or not all(isinstance(x, int) and x > 0 for x in ref_dims)
    ):
        errors.append(f"intrinsics.{label}.reference_dimensions must be [w, h] positive ints")

    if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
        return width, height
    return None


def validate_bundle(bundle_dir: Path) -> tuple[bool, list[str], dict[str, Any]]:
    errors: list[str] = []
    summary: dict[str, Any] = {}

    if not bundle_dir.is_dir():
        return False, [f"Bundle path is not a directory: {bundle_dir}"], summary

    meta_path = bundle_dir / "metadata.json"
    if not meta_path.is_file():
        return False, [f"Missing metadata.json in {bundle_dir}"], summary

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"Failed to parse metadata.json: {exc}"], summary

    if meta.get("schema_version") != "1.0":
        errors.append(f"schema_version must be '1.0', got {meta.get('schema_version')!r}")

    scene_id = meta.get("scene_id")
    if not isinstance(scene_id, str) or not scene_id.startswith("scene_"):
        errors.append(f"Invalid scene_id: {scene_id!r}")
    elif scene_id != bundle_dir.name:
        errors.append(f"scene_id ({scene_id}) does not match directory name ({bundle_dir.name})")

    capture_mode = meta.get("capture_mode")
    if capture_mode not in {"single_session", "sequential_handoff"}:
        errors.append(f"Invalid capture_mode: {capture_mode!r}")

    handoff_ms = meta.get("handoff_duration_ms")
    if capture_mode == "single_session" and handoff_ms is not None:
        errors.append(f"handoff_duration_ms must be null in single_session mode, got {handoff_ms!r}")
    if capture_mode == "sequential_handoff":
        if not isinstance(handoff_ms, (int, float)) or not math.isfinite(handoff_ms) or handoff_ms < 0:
            errors.append(f"handoff_duration_ms must be non-negative number in sequential_handoff, got {handoff_ms!r}")

    probe = meta.get("probe")
    if not isinstance(probe, dict):
        errors.append("probe must be an object")
    else:
        for key in ("lidar_device_supports_locked_focus", "lidar_lens_position_moved", "concurrent_depth_active"):
            if not isinstance(probe.get(key), bool):
                errors.append(f"probe.{key} must be boolean")
        if not isinstance(probe.get("notes"), str):
            errors.append("probe.notes must be string")

    intrinsics = meta.get("intrinsics", {})
    rgb_dims = validate_intrinsics(intrinsics.get("rgb"), "rgb", errors)
    lidar_dims = validate_intrinsics(intrinsics.get("lidar"), "lidar", errors)

    locked_exp = meta.get("locked_exposure", {})
    locked_wb = meta.get("locked_white_balance", {})
    exp_dur = locked_exp.get("duration_seconds")
    exp_iso = locked_exp.get("iso")
    if not isinstance(exp_dur, (int, float)) or exp_dur <= 0:
        errors.append(f"locked_exposure.duration_seconds must be > 0, got {exp_dur!r}")
    if not isinstance(exp_iso, (int, float)) or exp_iso <= 0:
        errors.append(f"locked_exposure.iso must be > 0, got {exp_iso!r}")
    for ch in ("red_gain", "green_gain", "blue_gain"):
        val = locked_wb.get(ch)
        if not isinstance(val, (int, float)) or val < 1.0:
            errors.append(f"locked_white_balance.{ch} must be >= 1.0, got {val!r}")

    # Validate focal_sweep and RGB PNGs
    focal_sweep = meta.get("focal_sweep", {})
    frame_count = focal_sweep.get("frame_count")
    diopter_range = focal_sweep.get("diopter_range")
    frames = focal_sweep.get("frames")

    if not isinstance(frame_count, int) or not (10 <= frame_count <= 15):
        errors.append(f"focal_sweep.frame_count must be in [10, 15], got {frame_count!r}")
    if (
        not isinstance(diopter_range, list)
        or len(diopter_range) != 2
        or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in diopter_range)
        or diopter_range[0] <= diopter_range[1]
    ):
        errors.append(f"focal_sweep.diopter_range must be [d_near, d_far] with d_near > d_far, got {diopter_range!r}")

    if not isinstance(frames, list) or (isinstance(frame_count, int) and len(frames) != frame_count):
        errors.append(f"focal_sweep.frames count ({len(frames) if isinstance(frames, list) else 'N/A'}) != frame_count ({frame_count!r})")
        frames = []

    expected_png_dims: tuple[int, int] | None = rgb_dims
    prev_diopter: float | None = None
    prev_ts: int | None = None

    for idx, frame in enumerate(frames):
        if not isinstance(frame, dict):
            errors.append(f"focal_sweep.frames[{idx}] must be an object")
            continue
        if frame.get("frame_index") != idx:
            errors.append(f"frames[{idx}].frame_index expected {idx}, got {frame.get('frame_index')!r}")

        expected_rel = f"rgb_frames/frame_{idx:02d}.png"
        rel_file = frame.get("file")
        if rel_file != expected_rel:
            errors.append(f"frames[{idx}].file expected {expected_rel!r}, got {rel_file!r}")

        png_path = bundle_dir / (rel_file if isinstance(rel_file, str) else expected_rel)
        if not png_path.is_file():
            errors.append(f"Missing frame PNG: {png_path}")
        else:
            try:
                w, h, bit_depth, _color_type = read_png_ihdr(png_path)
                if bit_depth != 8:
                    errors.append(f"{png_path}: expected 8-bit PNG, got {bit_depth}-bit")
                if expected_png_dims is None:
                    expected_png_dims = (w, h)
                elif (w, h) != expected_png_dims:
                    errors.append(f"{png_path}: dimensions {w}x{h} != expected {expected_png_dims[0]}x{expected_png_dims[1]}")
            except Exception as exc:
                errors.append(str(exc))

        for lp_key in ("lens_position", "actual_lens_position"):
            lp_val = frame.get(lp_key)
            if not isinstance(lp_val, (int, float)) or not (0.0 <= lp_val <= 1.0):
                errors.append(f"frames[{idx}].{lp_key} must be in [0, 1], got {lp_val!r}")

        diopter = frame.get("target_diopter")
        if not isinstance(diopter, (int, float)) or not math.isfinite(diopter):
            errors.append(f"frames[{idx}].target_diopter invalid: {diopter!r}")
        else:
            if prev_diopter is not None and diopter >= prev_diopter:
                errors.append(
                    f"target_diopter is not strictly decreasing at frame {idx}: {prev_diopter} -> {diopter}"
                )
            prev_diopter = float(diopter)

        ts_ns = frame.get("timestamp_ns")
        if not isinstance(ts_ns, int) or ts_ns <= 0:
            errors.append(f"frames[{idx}].timestamp_ns must be positive int, got {ts_ns!r}")
        else:
            if prev_ts is not None and ts_ns <= prev_ts:
                errors.append(f"timestamp_ns is not strictly increasing at frame {idx}: {prev_ts} -> {ts_ns}")
            prev_ts = ts_ns

        # Optional per-frame AE/AWB constancy check
        if "exposure_duration_seconds" in frame and isinstance(exp_dur, (int, float)):
            if abs(frame["exposure_duration_seconds"] - exp_dur) > 1e-4:
                errors.append(f"frames[{idx}].exposure_duration_seconds drifted from locked_exposure")
        if "iso" in frame and isinstance(exp_iso, (int, float)):
            if abs(frame["iso"] - exp_iso) > 1.0:
                errors.append(f"frames[{idx}].iso drifted from locked_exposure")

    # Validate rgb_reference.png
    ref_png = bundle_dir / "rgb_reference.png"
    if not ref_png.is_file():
        errors.append(f"Missing rgb_reference.png in {bundle_dir}")
    else:
        try:
            rw, rh, r_bit_depth, _ = read_png_ihdr(ref_png)
            if r_bit_depth != 8:
                errors.append(f"rgb_reference.png: expected 8-bit PNG, got {r_bit_depth}-bit")
            if expected_png_dims is not None and (rw, rh) != expected_png_dims:
                errors.append(
                    f"rgb_reference.png dimensions {rw}x{rh} != {expected_png_dims[0]}x{expected_png_dims[1]}"
                )
        except Exception as exc:
            errors.append(str(exc))

    # Validate LiDAR depth + confidence binaries
    lidar = meta.get("lidar", {})
    l_width = lidar.get("width")
    l_height = lidar.get("height")
    if lidar_dims is not None and (l_width, l_height) != lidar_dims:
        errors.append(f"lidar dimensions {l_width}x{l_height} != intrinsics.lidar {lidar_dims[0]}x{lidar_dims[1]}")
    if lidar.get("depth_dtype") != "float32_le":
        errors.append(f"lidar.depth_dtype must be 'float32_le', got {lidar.get('depth_dtype')!r}")
    if lidar.get("depth_unit") != "meters":
        errors.append(f"lidar.depth_unit must be 'meters', got {lidar.get('depth_unit')!r}")
    if lidar.get("confidence_dtype") != "uint8":
        errors.append(f"lidar.confidence_dtype must be 'uint8', got {lidar.get('confidence_dtype')!r}")
    if lidar.get("confidence_values") != [0, 1, 2]:
        errors.append(f"lidar.confidence_values must be [0, 1, 2], got {lidar.get('confidence_values')!r}")
    if lidar.get("confidence_source") not in {"per_pixel", "depth_data_quality_mapped"}:
        errors.append(f"Invalid lidar.confidence_source: {lidar.get('confidence_source')!r}")
    if not isinstance(lidar.get("timestamp_ns"), int) or lidar.get("timestamp_ns", 0) <= 0:
        errors.append(f"lidar.timestamp_ns must be positive int, got {lidar.get('timestamp_ns')!r}")

    depth_path = bundle_dir / str(lidar.get("depth_file", "lidar_depth.bin"))
    conf_path = bundle_dir / str(lidar.get("confidence_file", "lidar_confidence.bin"))

    if isinstance(l_width, int) and isinstance(l_height, int) and l_width > 0 and l_height > 0:
        n_pixels = l_width * l_height
        expected_depth_bytes = n_pixels * 4
        expected_conf_bytes = n_pixels

        depth_values: tuple[float, ...] | None = None
        conf_values: bytes | None = None

        if not depth_path.is_file():
            errors.append(f"Missing {depth_path}")
        else:
            raw_depth = depth_path.read_bytes()
            if len(raw_depth) != expected_depth_bytes:
                errors.append(
                    f"{depth_path.name}: size {len(raw_depth)} bytes != expected {expected_depth_bytes} ({l_width}x{l_height}x4)"
                )
            else:
                depth_values = struct.unpack(f"<{n_pixels}f", raw_depth)

        if not conf_path.is_file():
            errors.append(f"Missing {conf_path}")
        else:
            raw_conf = conf_path.read_bytes()
            if len(raw_conf) != expected_conf_bytes:
                errors.append(
                    f"{conf_path.name}: size {len(raw_conf)} bytes != expected {expected_conf_bytes} ({l_width}x{l_height})"
                )
            else:
                conf_values = raw_conf
                invalid_conf = set(raw_conf) - {0, 1, 2}
                if invalid_conf:
                    errors.append(f"{conf_path.name}: found invalid confidence values {sorted(invalid_conf)}")

        if depth_values is not None and conf_values is not None:
            valid_positive = [
                d for d, c in zip(depth_values, conf_values)
                if c > 0 and math.isfinite(d) and 0.0 < d < 50.0
            ]
            bad_positive_conf = sum(
                1 for d, c in zip(depth_values, conf_values)
                if c > 0 and (not math.isfinite(d) or d <= 0.0)
            )
            if not valid_positive:
                errors.append("lidar_depth.bin contains zero valid positive metric depth readings with confidence > 0")
            if bad_positive_conf > 0:
                errors.append(f"{bad_positive_conf} pixels have confidence > 0 but non-finite or non-positive depth")
            if valid_positive:
                summary["depth_min_m"] = min(valid_positive)
                summary["depth_max_m"] = max(valid_positive)
                summary["valid_depth_pixels"] = len(valid_positive)
                summary["total_depth_pixels"] = n_pixels

    summary["scene_id"] = scene_id
    summary["capture_mode"] = capture_mode
    summary["frame_count"] = frame_count
    summary["rgb_dims"] = expected_png_dims
    summary["lidar_dims"] = (l_width, l_height)

    return len(errors) == 0, errors, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a FocusFusion Scene Bundle v1 directory.")
    parser.add_argument("bundle_dir", type=Path, help="Path to scene_<YYYYMMDD_HHMMSS>_<id> directory")
    args = parser.parse_args()

    ok, errors, summary = validate_bundle(args.bundle_dir)
    if ok:
        print(
            f"[PASS] {summary.get('scene_id')} | mode={summary.get('capture_mode')} | "
            f"frames={summary.get('frame_count')} | rgb={summary.get('rgb_dims')} | "
            f"lidar={summary.get('lidar_dims')} | valid_depth={summary.get('valid_depth_pixels')}/"
            f"{summary.get('total_depth_pixels')} ({summary.get('depth_min_m', 0):.3f}m..{summary.get('depth_max_m', 0):.3f}m)"
        )
        return 0

    print(f"[FAIL] {args.bundle_dir} failed Scene Bundle v1 validation ({len(errors)} error(s)):")
    for err in errors:
        print(f"  - {err}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
