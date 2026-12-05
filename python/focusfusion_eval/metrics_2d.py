"""Stratified 2D depth accuracy metrics (AbsRel, SqRel, RMSE, RMSE_log, delta thresholds)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .bundle_loader import LoadedBenchmarkScene


@dataclass(frozen=True)
class Depth2DMetrics:
    """2D depth metrics computed over a single (confidence, range) stratum."""

    stratum: str
    confidence_level: str
    depth_range: str
    valid_pixels: int
    sparse_coverage: bool
    abs_rel: float | None
    sq_rel: float | None
    rmse: float | None
    rmse_log: float | None
    mae: float | None
    delta1: float | None
    delta2: float | None
    delta3: float | None
    pred_median_m: float | None
    gt_median_m: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stratum": self.stratum,
            "confidence_level": self.confidence_level,
            "depth_range": self.depth_range,
            "valid_pixels": self.valid_pixels,
            "sparse_coverage": self.sparse_coverage,
            "abs_rel": self.abs_rel,
            "sq_rel": self.sq_rel,
            "rmse": self.rmse,
            "rmse_log": self.rmse_log,
            "mae": self.mae,
            "delta1": self.delta1,
            "delta2": self.delta2,
            "delta3": self.delta3,
            "pred_median_m": self.pred_median_m,
            "gt_median_m": self.gt_median_m,
        }


STRATUM_META: dict[str, tuple[str, str]] = {
    "conf_ge1_all": ("conf>=1", "all"),
    "conf_eq2_all": ("conf==2", "all"),
    "conf_ge1_near_lt_0_5m": ("conf>=1", "<0.5m"),
    "conf_eq2_near_lt_0_5m": ("conf==2", "<0.5m"),
    "conf_ge1_mid_0_5_3_0m": ("conf>=1", "0.5-3.0m"),
    "conf_eq2_mid_0_5_3_0m": ("conf==2", "0.5-3.0m"),
}


def compute_depth_2d_metrics(
    pred_m: np.ndarray,
    gt_m: np.ndarray,
    valid_mask: np.ndarray,
    *,
    stratum: str = "conf_ge1_all",
    confidence_level: str = "conf>=1",
    depth_range: str = "all",
    min_stratum_pixels: int = 100,
) -> Depth2DMetrics:
    """Compute standard 2D depth metrics on `valid_mask` pixels."""
    if pred_m.shape != gt_m.shape or pred_m.shape != valid_mask.shape:
        raise ValueError(
            f"Shape mismatch: pred={pred_m.shape}, gt={gt_m.shape}, mask={valid_mask.shape}"
        )

    mask = (
        valid_mask
        & np.isfinite(pred_m)
        & (pred_m > 0.0)
        & np.isfinite(gt_m)
        & (gt_m > 0.0)
    )
    count = int(np.sum(mask))
    sparse = count < min_stratum_pixels

    if count == 0:
        return Depth2DMetrics(
            stratum=stratum,
            confidence_level=confidence_level,
            depth_range=depth_range,
            valid_pixels=0,
            sparse_coverage=True,
            abs_rel=None,
            sq_rel=None,
            rmse=None,
            rmse_log=None,
            mae=None,
            delta1=None,
            delta2=None,
            delta3=None,
            pred_median_m=None,
            gt_median_m=None,
        )

    p = pred_m[mask].astype(np.float64)
    g = gt_m[mask].astype(np.float64)

    diff = p - g
    abs_diff = np.abs(diff)
    abs_rel = float(np.mean(abs_diff / g))
    sq_rel = float(np.mean((diff ** 2) / g))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    rmse_log = float(np.sqrt(np.mean((np.log(p) - np.log(g)) ** 2)))
    mae = float(np.mean(abs_diff))

    ratio = np.maximum(p / g, g / p)
    delta1 = float(np.mean(ratio < 1.25))
    delta2 = float(np.mean(ratio < (1.25 ** 2)))
    delta3 = float(np.mean(ratio < (1.25 ** 3)))

    return Depth2DMetrics(
        stratum=stratum,
        confidence_level=confidence_level,
        depth_range=depth_range,
        valid_pixels=count,
        sparse_coverage=sparse,
        abs_rel=abs_rel,
        sq_rel=sq_rel,
        rmse=rmse,
        rmse_log=rmse_log,
        mae=mae,
        delta1=delta1,
        delta2=delta2,
        delta3=delta3,
        pred_median_m=float(np.median(p)),
        gt_median_m=float(np.median(g)),
    )


def compute_stratified_2d_metrics(
    scene: LoadedBenchmarkScene,
    pred_m: np.ndarray,
    *,
    min_stratum_pixels: int = 100,
) -> dict[str, Depth2DMetrics]:
    """Compute 2D metrics across all confidence x range strata for a scene."""
    results: dict[str, Depth2DMetrics] = {}
    for stratum_name, mask in scene.masks.by_name().items():
        conf_lbl, range_lbl = STRATUM_META[stratum_name]
        results[stratum_name] = compute_depth_2d_metrics(
            pred_m,
            scene.lidar_projected_depth_m,
            mask,
            stratum=stratum_name,
            confidence_level=conf_lbl,
            depth_range=range_lbl,
            min_stratum_pixels=min_stratum_pixels,
        )
    return results
