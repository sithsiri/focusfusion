"""Deterministic high-confidence LiDAR ground-truth extraction for SoM markers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .scene_io import load_vqa_scene_assets
from .schemas import (
    MarkerGroundTruth,
    SoMAnnotationFile,
    SoMMarkerInput,
)


@dataclass(frozen=True)
class DepthPatchStats:
    """Summary statistics of valid depth samples within a SoM marker patch."""

    median_m: float
    iqr_m: float
    valid_count: int
    total_count: int
    valid_ratio: float


@dataclass(frozen=True)
class GroundTruthConfig:
    """Configuration for deterministic LiDAR marker ground-truth extraction."""

    min_confidence: int = 2
    min_valid_pixels: int = 5
    min_valid_ratio: float = 0.25
    min_depth_m: float = 0.05
    max_depth_m: float = 20.0
    min_ordinal_margin_m: float = 0.05


def sample_depth_patch(
    depth_m: np.ndarray,
    normalized_xy: Sequence[float],
    patch_radius: int,
    reference_width: int,
    reference_height: int,
    *,
    confidence: np.ndarray | None = None,
    min_confidence: int = 2,
    min_depth_m: float = 0.05,
    max_depth_m: float = 20.0,
) -> DepthPatchStats | None:
    """Sample valid depth values inside an elliptical marker patch on `depth_m`.

    Mirrors Swift's `DepthPatchSampler.samplePatch` coordinate mapping and median/IQR calculation.
    Returns `None` if no valid pixels exist in the patch (with total_count still tracked internally).
    """
    stats, _total = _sample_depth_patch_with_total(
        depth_m,
        normalized_xy,
        patch_radius,
        reference_width,
        reference_height,
        confidence=confidence,
        min_confidence=min_confidence,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
    )
    return stats


def _sample_depth_patch_with_total(
    depth_m: np.ndarray,
    normalized_xy: Sequence[float],
    patch_radius: int,
    reference_width: int,
    reference_height: int,
    *,
    confidence: np.ndarray | None = None,
    min_confidence: int = 2,
    min_depth_m: float = 0.05,
    max_depth_m: float = 20.0,
) -> tuple[DepthPatchStats | None, int]:
    if depth_m.ndim != 2 or depth_m.size == 0:
        return None, 0
    if confidence is not None and confidence.shape != depth_m.shape:
        raise ValueError(
            f"confidence shape {confidence.shape} != depth shape {depth_m.shape}"
        )

    h, w = depth_m.shape
    nx = float(min(max(normalized_xy[0], 0.0), 1.0))
    ny = float(min(max(normalized_xy[1], 0.0), 1.0))
    if not (math.isfinite(nx) and math.isfinite(ny)):
        return None, 0

    cx = nx * float(max(w - 1, 0))
    cy = ny * float(max(h - 1, 0))

    radius_px = max(int(patch_radius), 0)
    ref_w = float(max(int(reference_width), 1))
    ref_h = float(max(int(reference_height), 1))
    rx = float(radius_px) * float(w) / ref_w
    ry = float(radius_px) * float(h) / ref_h

    if radius_px == 0 or (rx < 0.75 and ry < 0.75):
        px = min(max(int(round(cx)), 0), w - 1)
        py = min(max(int(round(cy)), 0), h - 1)
        patch_vals = np.array([depth_m[py, px]], dtype=np.float64)
        patch_conf = (
            np.array([confidence[py, px]], dtype=np.uint8)
            if confidence is not None
            else None
        )
        total_count = 1
    else:
        min_x = max(0, int(math.floor(cx - rx)))
        max_x = min(w - 1, int(math.ceil(cx + rx)))
        min_y = max(0, int(math.floor(cy - ry)))
        max_y = min(h - 1, int(math.ceil(cy + ry)))
        eff_rx = max(rx, 0.5)
        eff_ry = max(ry, 0.5)

        xs = np.arange(min_x, max_x + 1, dtype=np.float64)[None, :]
        ys = np.arange(min_y, max_y + 1, dtype=np.float64)[:, None]
        ellipse = (((xs - cx) / eff_rx) ** 2 + ((ys - cy) / eff_ry) ** 2) <= 1.0
        total_count = int(np.sum(ellipse))

        sub_depth = depth_m[min_y : max_y + 1, min_x : max_x + 1]
        patch_vals = sub_depth[ellipse].astype(np.float64, copy=False)
        patch_conf = (
            confidence[min_y : max_y + 1, min_x : max_x + 1][ellipse]
            if confidence is not None
            else None
        )

    valid_mask = np.isfinite(patch_vals) & (patch_vals > 0.0) & (patch_vals >= min_depth_m) & (patch_vals <= max_depth_m)
    if patch_conf is not None:
        valid_mask &= patch_conf >= min_confidence

    valid_samples = patch_vals[valid_mask]
    if valid_samples.size == 0:
        return None, total_count

    q25, median, q75 = np.percentile(valid_samples, [25.0, 50.0, 75.0])
    iqr = max(0.0, float(q75 - q25))
    valid_count = int(valid_samples.size)
    valid_ratio = float(valid_count) / float(total_count) if total_count > 0 else 0.0
    return (
        DepthPatchStats(
            median_m=float(median),
            iqr_m=iqr,
            valid_count=valid_count,
            total_count=total_count,
            valid_ratio=valid_ratio,
        ),
        total_count,
    )


def extract_marker_ground_truth(
    marker: SoMMarkerInput,
    lidar_projected_depth_m: np.ndarray,
    lidar_projected_conf: np.ndarray,
    reference_width: int,
    reference_height: int,
    config: GroundTruthConfig | None = None,
) -> MarkerGroundTruth:
    """Compute deterministic high-confidence LiDAR ground truth for one SoM marker."""
    cfg = config or GroundTruthConfig()
    stats, total_count = _sample_depth_patch_with_total(
        lidar_projected_depth_m,
        marker.normalized_xy,
        marker.patch_radius,
        reference_width,
        reference_height,
        confidence=lidar_projected_conf,
        min_confidence=cfg.min_confidence,
        min_depth_m=cfg.min_depth_m,
        max_depth_m=cfg.max_depth_m,
    )

    if stats is None:
        return MarkerGroundTruth(
            marker_id=marker.id,
            normalized_xy=(float(marker.normalized_xy[0]), float(marker.normalized_xy[1])),
            patch_radius=int(marker.patch_radius),
            lidar_depth_m=None,
            lidar_iqr_m=None,
            valid_pixel_count=0,
            total_pixel_count=total_count,
            valid_pixel_ratio=0.0,
            min_confidence=cfg.min_confidence,
            is_valid=False,
            rejection_reason=f"zero_high_conf_lidar_pixels(conf>={cfg.min_confidence})",
        )

    rejection_reasons: list[str] = []
    if stats.valid_count < cfg.min_valid_pixels:
        rejection_reasons.append(
            f"valid_pixels={stats.valid_count}<min_valid_pixels={cfg.min_valid_pixels}"
        )
    if stats.valid_ratio < cfg.min_valid_ratio:
        rejection_reasons.append(
            f"valid_ratio={stats.valid_ratio:.3f}<min_valid_ratio={cfg.min_valid_ratio:.3f}"
        )

    is_valid = len(rejection_reasons) == 0
    return MarkerGroundTruth(
        marker_id=marker.id,
        normalized_xy=(float(marker.normalized_xy[0]), float(marker.normalized_xy[1])),
        patch_radius=int(marker.patch_radius),
        lidar_depth_m=float(stats.median_m),
        lidar_iqr_m=float(stats.iqr_m),
        valid_pixel_count=stats.valid_count,
        total_pixel_count=stats.total_count,
        valid_pixel_ratio=float(stats.valid_ratio),
        min_confidence=cfg.min_confidence,
        is_valid=is_valid,
        rejection_reason="; ".join(rejection_reasons) if rejection_reasons else None,
    )


def extract_scene_ground_truth(
    bundle_dir: str | Path,
    *,
    config: GroundTruthConfig | None = None,
) -> tuple[SoMAnnotationFile, dict[int, MarkerGroundTruth], np.ndarray, np.ndarray, np.ndarray]:
    """Load a Scene Bundle and extract deterministic projected LiDAR ground truth per marker.

    Returns `(som_file, marker_gt_by_id, rgb_reference, lidar_projected_depth_m, lidar_projected_conf)`.
    """
    cfg = config or GroundTruthConfig()
    assets = load_vqa_scene_assets(bundle_dir, require_lidar=True, require_som=True)
    assert assets.som is not None
    assert assets.lidar_projected_depth_m is not None
    assert assets.lidar_projected_conf is not None

    marker_gt: dict[int, MarkerGroundTruth] = {}
    for marker in sorted(assets.som.markers, key=lambda m: m.id):
        marker_gt[marker.id] = extract_marker_ground_truth(
            marker,
            assets.lidar_projected_depth_m,
            assets.lidar_projected_conf,
            reference_width=assets.som.reference_width,
            reference_height=assets.som.reference_height,
            config=cfg,
        )

    return (
        assets.som,
        marker_gt,
        assets.rgb_reference,
        assets.lidar_projected_depth_m,
        assets.lidar_projected_conf,
    )


def min_pairwise_separation_m(depths_m: Sequence[float]) -> float | None:
    """Return minimum absolute depth separation among a sequence of marker depths."""
    if len(depths_m) < 2:
        return None
    sorted_vals = sorted(float(d) for d in depths_m)
    return min(abs(b - a) for a, b in zip(sorted_vals, sorted_vals[1:]))


def is_ordinal_ambiguous(
    depths_m: Sequence[float],
    min_ordinal_margin_m: float = 0.05,
) -> tuple[bool, float | None]:
    """Check whether any pair of depths is closer than `min_ordinal_margin_m`."""
    min_sep = min_pairwise_separation_m(depths_m)
    if min_sep is None:
        return True, None
    return (min_sep < min_ordinal_margin_m), min_sep
