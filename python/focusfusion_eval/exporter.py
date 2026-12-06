"""Atomic Depth & 3D Benchmark `mono_fm_depth.bin` exporter and binary validation utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from focusfusion_dff.bundle import read_depth_bin, write_depth_bin


def export_mono_fm_depth(
    bundle_dir: str | Path,
    depth_m: np.ndarray,
    expected_shape: tuple[int, int],
    *,
    min_depth_m: float = 0.05,
    max_depth_m: float = 50.0,
    filename: str = "mono_fm_depth.bin",
    is_oracle_aligned: bool = False,
) -> Path:
    """Validate and atomically write little-endian float32 `mono_fm_depth.bin` at `(H_rgb, W_rgb)`.

    Refuses oracle-aligned (LiDAR-fitted) maps to prevent ground-truth leakage into Spatial Reasoning Benchmark inputs.
    """
    if is_oracle_aligned:
        raise ValueError(
            "Refusing to export LiDAR-fitted / oracle-aligned depth map as mono_fm_depth.bin"
        )

    arr = np.asarray(depth_m)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D depth array, got shape {arr.shape}")

    exp_h, exp_w = int(expected_shape[0]), int(expected_shape[1])
    if arr.shape != (exp_h, exp_w):
        raise ValueError(
            f"Depth shape {arr.shape} does not match expected RGB grid {(exp_h, exp_w)}"
        )

    arr_f32 = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(arr_f32)):
        bad = int(np.sum(~np.isfinite(arr_f32)))
        raise ValueError(f"mono_fm_depth export rejected: {bad} non-finite values")

    min_val = float(np.min(arr_f32))
    max_val = float(np.max(arr_f32))
    if min_val < min_depth_m or max_val > max_depth_m:
        raise ValueError(
            f"mono_fm_depth export rejected: depth range [{min_val:.4f}, {max_val:.4f}]m "
            f"outside allowed [{min_depth_m}, {max_depth_m}]m"
        )

    dest = Path(bundle_dir) / filename
    write_depth_bin(dest, arr_f32)
    expected_bytes = exp_h * exp_w * 4
    actual_bytes = dest.stat().st_size
    if actual_bytes != expected_bytes:
        raise IOError(f"Written {dest} byte count {actual_bytes} != expected {expected_bytes}")
    return dest


def validate_mono_fm_depth_bin(
    bundle_dir: str | Path,
    expected_shape: tuple[int, int],
    *,
    min_depth_m: float = 0.05,
    max_depth_m: float = 50.0,
    filename: str = "mono_fm_depth.bin",
) -> np.ndarray:
    """Validate an existing `mono_fm_depth.bin` file on disk and return its float32 array."""
    exp_h, exp_w = int(expected_shape[0]), int(expected_shape[1])
    src = Path(bundle_dir) / filename
    if not src.is_file():
        raise FileNotFoundError(f"Missing {src}")
    expected_bytes = exp_h * exp_w * 4
    actual_bytes = src.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(f"{src.name} byte count {actual_bytes} != expected {expected_bytes}")

    arr = read_depth_bin(src, width=exp_w, height=exp_h)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{src.name} contains non-finite values")
    if float(np.min(arr)) < min_depth_m or float(np.max(arr)) > max_depth_m:
        raise ValueError(
            f"{src.name} values [{float(np.min(arr)):.4f}, {float(np.max(arr)):.4f}]m "
            f"outside [{min_depth_m}, {max_depth_m}]m"
        )
    return arr
