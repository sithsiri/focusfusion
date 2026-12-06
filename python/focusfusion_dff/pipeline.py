"""Standalone metric DfF inference, LiDAR evaluation, and side-by-side diagnostics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .bundle import load_scene_bundle, project_lidar_to_grid, read_depth_bin, write_depth_bin
from .calibration import CalibrationLUT
from .cost_volume import (
    CostVolumeConfig,
    CostVolumeResult,
    build_focus_cost_volume,
    compute_hires_raw_volume,
)
from .registration import RegistrationConfig, RegisteredStack, register_focal_stack


@dataclass(frozen=True)
class DffInferenceOutput:
    scene_id: str
    dff_depth_m: np.ndarray  # (rgb_height, rgb_width) float32 meters
    dff_depth_working_m: np.ndarray  # (working_height, working_width) float32 meters
    lens_position_map: np.ndarray  # (working_height, working_width) float32
    confidence_map: np.ndarray  # (working_height, working_width) float32
    output_path: Path
    registered: RegisteredStack
    cost_volume: CostVolumeResult


@dataclass(frozen=True)
class EvaluationMetrics:
    scene_id: str
    valid_pixels: int
    abs_rel: float
    rmse_m: float
    mae_m: float
    delta1: float
    dff_median_m: float
    lidar_median_m: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "valid_pixels": self.valid_pixels,
            "abs_rel": self.abs_rel,
            "rmse_m": self.rmse_m,
            "mae_m": self.mae_m,
            "delta1": self.delta1,
            "dff_median_m": self.dff_median_m,
            "lidar_median_m": self.lidar_median_m,
        }


def run_dff_inference(
    bundle_dir: str | Path,
    lut: CalibrationLUT | str | Path,
    *,
    output_path: str | Path | None = None,
    reg_config: RegistrationConfig | None = None,
    cv_config: CostVolumeConfig | None = None,
    focus_scale: int = 2,
) -> DffInferenceOutput:
    """Run standalone metric DfF inference without reading lidar_depth.bin."""
    resolved_lut = lut if isinstance(lut, CalibrationLUT) else CalibrationLUT.load(lut)

    # Critical: load_lidar=False guarantees lidar_depth.bin / lidar_confidence.bin are never opened
    bundle = load_scene_bundle(bundle_dir, load_lidar=False)

    base_rc = reg_config or RegistrationConfig(
        working_width=resolved_lut.working_resolution[0],
        working_height=resolved_lut.working_resolution[1],
        default_breathing_slope=resolved_lut.breathing_slope,
    )
    rc = base_rc.oriented_for(bundle.rgb_width, bundle.rgb_height)
    cc = cv_config or CostVolumeConfig(
        focus_operator=resolved_lut.focus_operator,  # type: ignore[arg-type]
        filter_mode=resolved_lut.filter_mode,  # type: ignore[arg-type]
    )

    registered = register_focal_stack(bundle, rc)
    raw_vol = compute_hires_raw_volume(bundle, registered, cc, focus_scale=focus_scale)
    cost_volume = build_focus_cost_volume(registered, cc, raw_volume=raw_vol)

    depth_working = resolved_lut.evaluate(cost_volume.lens_position_map)
    depth_full = cv2.resize(
        depth_working,
        (bundle.rgb_width, bundle.rgb_height),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float32, copy=False)

    dest = Path(output_path) if output_path is not None else Path(bundle_dir) / "dff_depth.bin"
    write_depth_bin(dest, depth_full)

    return DffInferenceOutput(
        scene_id=bundle.scene_id,
        dff_depth_m=depth_full,
        dff_depth_working_m=depth_working,
        lens_position_map=cost_volume.lens_position_map,
        confidence_map=cost_volume.confidence_map,
        output_path=dest,
        registered=registered,
        cost_volume=cost_volume,
    )


def evaluate_dff_against_lidar(
    bundle_dir: str | Path,
    dff_depth_m: np.ndarray | str | Path | None = None,
    *,
    min_lidar_confidence: int = 2,
    min_depth_m: float = 0.25,
    max_depth_m: float = 5.0,
) -> EvaluationMetrics:
    """Evaluate `dff_depth.bin` against paired high-confidence LiDAR pixels."""
    bundle = load_scene_bundle(bundle_dir, load_lidar=True)
    if bundle.lidar is None:
        raise ValueError(f"Bundle {bundle.scene_id} does not contain LiDAR data")

    if dff_depth_m is None:
        pred = read_depth_bin(Path(bundle_dir) / "dff_depth.bin", bundle.rgb_width, bundle.rgb_height)
    elif isinstance(dff_depth_m, (str, Path)):
        pred = read_depth_bin(dff_depth_m, bundle.rgb_width, bundle.rgb_height)
    else:
        pred = np.asarray(dff_depth_m, dtype=np.float32)

    h, w = pred.shape
    ld, lc = project_lidar_to_grid(
        bundle.lidar,
        bundle.lidar_intrinsics,
        bundle.rgb_intrinsics,
        target_width=w,
        target_height=h,
    )

    valid = (
        (lc >= min_lidar_confidence)
        & np.isfinite(ld)
        & (ld >= min_depth_m)
        & (ld <= max_depth_m)
        & np.isfinite(pred)
        & (pred > 0.0)
    )
    count = int(np.sum(valid))
    if count == 0:
        raise ValueError(f"No valid high-confidence LiDAR pixels for {bundle.scene_id}")

    p = pred[valid].astype(np.float64)
    g = ld[valid].astype(np.float64)

    abs_rel = float(np.mean(np.abs(p - g) / g))
    rmse_m = float(np.sqrt(np.mean((p - g) ** 2)))
    mae_m = float(np.mean(np.abs(p - g)))
    ratio = np.maximum(p / g, g / p)
    delta1 = float(np.mean(ratio < 1.25))

    return EvaluationMetrics(
        scene_id=bundle.scene_id,
        valid_pixels=count,
        abs_rel=abs_rel,
        rmse_m=rmse_m,
        mae_m=mae_m,
        delta1=delta1,
        dff_median_m=float(np.median(p)),
        lidar_median_m=float(np.median(g)),
    )


def save_side_by_side_plot(
    bundle_dir: str | Path,
    inference: DffInferenceOutput,
    metrics: EvaluationMetrics | None,
    output_path: str | Path,
) -> Path:
    """Render side-by-side RGB, DfF depth, LiDAR depth (shared colorbar), and confidence map."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bundle = load_scene_bundle(bundle_dir, load_lidar=True)
    w, h = inference.registered.working_width, inference.registered.working_height
    dff = inference.dff_depth_working_m

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), constrained_layout=True)

    axes[0].imshow(inference.registered.reference_rgb)
    axes[0].set_title(f"{bundle.scene_id}\nReference RGB")
    axes[0].axis("off")

    if bundle.lidar is not None:
        ld, lc = project_lidar_to_grid(
            bundle.lidar,
            bundle.lidar_intrinsics,
            bundle.rgb_intrinsics,
            target_width=w,
            target_height=h,
        )
        valid_ld = ld[(lc >= 1) & np.isfinite(ld) & (ld > 0)]
        vmin = float(np.percentile(np.concatenate([dff.ravel(), valid_ld]), 2)) if valid_ld.size else float(np.min(dff))
        vmax = float(np.percentile(np.concatenate([dff.ravel(), valid_ld]), 98)) if valid_ld.size else float(np.max(dff))
        vmax = max(vmax, vmin + 0.1)
    else:
        ld, lc = None, None
        vmin = float(np.percentile(dff, 2))
        vmax = max(float(np.percentile(dff, 98)), vmin + 0.1)

    im_dff = axes[1].imshow(dff, cmap="turbo", vmin=vmin, vmax=vmax)
    title_dff = "Classical DfF (m)"
    if metrics is not None:
        title_dff += f"\nAbsRel={metrics.abs_rel:.3f}, RMSE={metrics.rmse_m:.3f}m"
    axes[1].set_title(title_dff)
    axes[1].axis("off")

    if ld is not None and lc is not None:
        ld_vis = np.where((lc >= 1) & np.isfinite(ld) & (ld > 0), ld, np.nan)
        cmap = plt.get_cmap("turbo").with_extremes(bad="black")
        axes[2].imshow(ld_vis, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[2].set_title("LiDAR Depth (m)\n(conf >= 1)")
    else:
        axes[2].text(0.5, 0.5, "No LiDAR", ha="center", va="center")
    axes[2].axis("off")

    fig.colorbar(im_dff, ax=[axes[1], axes[2]], shrink=0.85, label="Depth (m)")

    im_conf = axes[3].imshow(inference.confidence_map, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[3].set_title("DfF Peak Confidence")
    axes[3].axis("off")
    fig.colorbar(im_conf, ax=axes[3], shrink=0.85)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_evaluation_report(
    metrics_list: list[EvaluationMetrics],
    lut: CalibrationLUT,
    output_path: str | Path,
) -> Path:
    """Save JSON evaluation report across scenes."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "lut": lut.to_dict(),
        "scenes": [m.to_dict() for m in metrics_list],
        "summary": {
            "scene_count": len(metrics_list),
            "mean_abs_rel": float(np.mean([m.abs_rel for m in metrics_list])) if metrics_list else None,
            "mean_rmse_m": float(np.mean([m.rmse_m for m in metrics_list])) if metrics_list else None,
            "mean_delta1": float(np.mean([m.delta1 for m in metrics_list])) if metrics_list else None,
        },
    }
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out
