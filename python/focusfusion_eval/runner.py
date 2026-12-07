"""Multi-scene Depth & 3D Benchmark runner orchestrating adapters, metrics, PLY, and exports."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .adapters import AdapterUnavailableError, DepthAdapter, DepthPrediction, NeuralDfFAdapter
from .bundle_loader import LoadedBenchmarkScene, discover_and_validate_scenes
from .exporter import export_mono_fm_depth
from .metrics_2d import compute_stratified_2d_metrics
from .metrics_3d import (
    backproject_depth_to_point_cloud,
    backproject_lidar_to_point_cloud,
    compute_chamfer_and_fscore,
    write_ply,
)
from .profiling import build_systems_comparison, load_device_profile_records
from .reporting import (
    aggregate_benchmark_rows,
    plot_method_comparison_2d,
    plot_method_comparison_3d,
    plot_scene_panels,
    plot_stratum_breakdown,
    write_csv_rows,
    write_json_payload,
)


@dataclass(frozen=True)
class BenchmarkConfig:
    """Configuration for multi-scene Depth & 3D Benchmark evaluation and depth export."""

    track_a_backend: str = "depth_pro"
    export_mono_fm: bool = True
    export_ply: bool = True
    ply_binary: bool = True
    ply_max_points: int = 50_000
    voxel_size_m: float | None = 0.01
    chamfer_thresholds_m: tuple[float, ...] = (0.02, 0.05)
    min_stratum_pixels: int = 100
    min_depth_m: float = 0.05
    max_depth_m: float = 10.0
    save_scene_plots: bool = True
    require_dff: bool = True
    strict_adapters: bool = False
    device_profile_paths: tuple[Path, ...] = ()


@dataclass(frozen=True)
class BenchmarkRunResult:
    output_dir: Path
    scene_count: int
    validation_error_count: int
    exported_mono_fm_scenes: tuple[str, ...]
    per_scene_csv: Path
    per_scene_json: Path
    aggregate_csv: Path
    aggregate_json: Path
    validation_errors_json: Path
    systems_comparison_csv: Path | None
    systems_comparison_json: Path | None
    plot_paths: tuple[Path, ...]
    skipped_adapters: dict[str, list[str]]


def _lidar_gt_clouds(
    scene: LoadedBenchmarkScene,
    config: BenchmarkConfig,
) -> dict[int, Any]:
    return {
        1: backproject_lidar_to_point_cloud(
            scene,
            min_confidence=1,
            min_depth_m=config.min_depth_m,
            max_depth_m=config.max_depth_m,
            voxel_size_m=config.voxel_size_m,
            max_points=config.ply_max_points,
        ),
        2: backproject_lidar_to_point_cloud(
            scene,
            min_confidence=2,
            min_depth_m=config.min_depth_m,
            max_depth_m=config.max_depth_m,
            voxel_size_m=config.voxel_size_m,
            max_points=config.ply_max_points,
        ),
    }


def _restrict_cloud_to_rgb_fov(
    scene: LoadedBenchmarkScene,
    min_confidence: int,
    config: BenchmarkConfig,
) -> Any:
    """Back-project native LiDAR points filtered to rays falling inside the RGB camera FOV."""
    import numpy as np

    lidar = scene.bundle.lidar
    assert lidar is not None
    kl = scene.lidar_intrinsics_px
    kr = scene.rgb_intrinsics_px
    fx_l, fy_l, cx_l, cy_l = float(kl[0, 0]), float(kl[1, 1]), float(kl[0, 2]), float(kl[1, 2])
    fx_r, fy_r, cx_r, cy_r = float(kr[0, 0]), float(kr[1, 1]), float(kr[0, 2]), float(kr[1, 2])

    us = np.arange(lidar.width, dtype=np.float64)[None, :]
    vs = np.arange(lidar.height, dtype=np.float64)[:, None]
    u_r = fx_r * (us - cx_l) / fx_l + cx_r
    v_r = fy_r * (vs - cy_l) / fy_l + cy_r
    in_rgb = (u_r >= 0.0) & (u_r <= scene.bundle.rgb_width - 1.0) & (v_r >= 0.0) & (v_r <= scene.bundle.rgb_height - 1.0)

    cloud = backproject_lidar_to_point_cloud(
        scene,
        min_confidence=min_confidence,
        min_depth_m=config.min_depth_m,
        max_depth_m=config.max_depth_m,
        voxel_size_m=None,
        max_points=None,
    )
    # Recompute with FOV mask directly if any LiDAR edge falls outside RGB FOV
    if np.all(in_rgb):
        return _lidar_gt_clouds(scene, config)[min_confidence]

    from focusfusion_dff.bundle import LidarData
    from .bundle_loader import LoadedBenchmarkScene as _LBS

    masked_conf = np.where(in_rgb, lidar.confidence, 0).astype(np.uint8)
    masked_lidar = LidarData(
        depth_m=lidar.depth_m,
        confidence=masked_conf,
        width=lidar.width,
        height=lidar.height,
        depth_quality=lidar.depth_quality,
        depth_accuracy=lidar.depth_accuracy,
        is_filtered=lidar.is_filtered,
        timestamp_ns=lidar.timestamp_ns,
    )
    from dataclasses import replace

    masked_bundle = replace(scene.bundle, lidar=masked_lidar)
    masked_scene = _LBS(
        bundle=masked_bundle,
        dff_depth_m=scene.dff_depth_m,
        lidar_projected_depth_m=scene.lidar_projected_depth_m,
        lidar_projected_conf=scene.lidar_projected_conf,
        masks=scene.masks,
        rgb_intrinsics_px=scene.rgb_intrinsics_px,
        lidar_intrinsics_px=scene.lidar_intrinsics_px,
        attributes=scene.attributes,
    )
    return backproject_lidar_to_point_cloud(
        masked_scene,
        min_confidence=min_confidence,
        min_depth_m=config.min_depth_m,
        max_depth_m=config.max_depth_m,
        voxel_size_m=config.voxel_size_m,
        max_points=config.ply_max_points,
    )


def _downsample_for_plot(depth_m: np.ndarray, max_dim: int = 384) -> np.ndarray:
    """Downsample a depth map for compact panel plotting without retaining full-res buffers."""
    h, w = depth_m.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_dim:
        return depth_m.astype(np.float32, copy=True)
    scale = float(max_dim) / float(long_edge)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(depth_m.astype(np.float32, copy=False), (new_w, new_h), interpolation=cv2.INTER_AREA)


def run_benchmark(
    bundle_inputs: Sequence[str | Path],
    output_dir: str | Path,
    *,
    adapters: Sequence[DepthAdapter],
    config: BenchmarkConfig | None = None,
) -> BenchmarkRunResult:
    """Execute Depth & 3D Benchmark 2D/3D evaluation, PLY export, and depth-binary export."""
    cfg = config or BenchmarkConfig()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    needs_focal_frames = any(isinstance(a, NeuralDfFAdapter) for a in adapters)
    scenes, val_errors = discover_and_validate_scenes(
        bundle_inputs,
        require_dff=cfg.require_dff,
        min_depth_m=cfg.min_depth_m,
        max_depth_m=cfg.max_depth_m,
        min_stratum_pixels=cfg.min_stratum_pixels,
        keep_frames=needs_focal_frames,
    )
    val_err_path = write_json_payload(
        out_root / "validation_errors.json",
        [e.to_dict() for e in val_errors],
    )

    per_scene_rows: list[dict[str, Any]] = []
    exported_scenes: list[str] = []
    skipped_adapters: dict[str, list[str]] = {}
    plot_paths: list[Path] = []

    gt_clouds_ge1: dict[str, Any] = {}
    gt_clouds_eq2: dict[str, Any] = {}
    scene_preds_map: dict[str, list[tuple[str, Any, float | None]]] = {s.scene_id: [] for s in scenes}

    for scene in scenes:
        gt_ge1 = _restrict_cloud_to_rgb_fov(scene, 1, cfg)
        gt_eq2 = _restrict_cloud_to_rgb_fov(scene, 2, cfg)
        gt_clouds_ge1[scene.scene_id] = gt_ge1
        gt_clouds_eq2[scene.scene_id] = gt_eq2
        if cfg.export_ply:
            write_ply(
                out_root / "ply" / scene.scene_id / "lidar_conf_ge1.ply",
                gt_ge1,
                binary=cfg.ply_binary,
            )

    # Execute adapter-by-adapter and unload between models to keep peak RAM bounded
    for adapter in adapters:
        try:
            for scene in scenes:
                try:
                    preds: list[DepthPrediction] = adapter.predict(scene)
                except AdapterUnavailableError as exc:
                    if cfg.strict_adapters:
                        raise
                    skipped_adapters.setdefault(adapter.name, []).append(f"{scene.scene_id}: {exc}")
                    continue

                gt_cloud_ge1 = gt_clouds_ge1[scene.scene_id]
                gt_cloud_eq2 = gt_clouds_eq2[scene.scene_id]

                for pred in preds:
                    strat_2d = compute_stratified_2d_metrics(
                        scene,
                        pred.depth_m,
                        min_stratum_pixels=cfg.min_stratum_pixels,
                    )

                    cloud_ge1 = backproject_depth_to_point_cloud(
                        pred.depth_m,
                        scene.rgb_intrinsics_px,
                        rgb=scene.bundle.rgb_reference,
                        mask=scene.masks.conf_ge1,
                        min_depth_m=cfg.min_depth_m,
                        max_depth_m=cfg.max_depth_m,
                        voxel_size_m=cfg.voxel_size_m,
                        max_points=cfg.ply_max_points,
                    )
                    cloud_eq2 = backproject_depth_to_point_cloud(
                        pred.depth_m,
                        scene.rgb_intrinsics_px,
                        rgb=scene.bundle.rgb_reference,
                        mask=scene.masks.conf_eq2,
                        min_depth_m=cfg.min_depth_m,
                        max_depth_m=cfg.max_depth_m,
                        voxel_size_m=cfg.voxel_size_m,
                        max_points=cfg.ply_max_points,
                    )

                    m3d_ge1 = compute_chamfer_and_fscore(
                        cloud_ge1.points_xyz,
                        gt_cloud_ge1.points_xyz,
                        thresholds_m=cfg.chamfer_thresholds_m,
                        confidence_level="conf>=1",
                    )
                    m3d_eq2 = compute_chamfer_and_fscore(
                        cloud_eq2.points_xyz,
                        gt_cloud_eq2.points_xyz,
                        thresholds_m=cfg.chamfer_thresholds_m,
                        confidence_level="conf==2",
                    )

                    if cfg.export_ply:
                        write_ply(
                            out_root / "ply" / scene.scene_id / f"{pred.method}.ply",
                            cloud_ge1,
                            binary=cfg.ply_binary,
                        )

                    if cfg.export_mono_fm and pred.method == cfg.track_a_backend:
                        export_mono_fm_depth(
                            scene.bundle_dir,
                            pred.depth_m,
                            expected_shape=scene.rgb_shape,
                            min_depth_m=cfg.min_depth_m,
                            max_depth_m=max(cfg.max_depth_m, 50.0),
                            is_oracle_aligned=pred.is_oracle_aligned,
                        )
                        exported_scenes.append(scene.scene_id)

                    all_ge1_metrics = strat_2d["conf_ge1_all"]
                    if cfg.save_scene_plots:
                        scene_preds_map[scene.scene_id].append(
                            (pred.method, _downsample_for_plot(pred.depth_m), all_ge1_metrics.abs_rel)
                        )

                    for _stratum_name, m2d in strat_2d.items():
                        m3d = m3d_eq2 if m2d.confidence_level == "conf==2" else m3d_ge1
                        row: dict[str, Any] = {
                            "scene_id": scene.scene_id,
                            "method": pred.method,
                            "family": pred.family,
                            "is_oracle_aligned": pred.is_oracle_aligned,
                            "latency_ms": pred.latency_ms,
                            **scene.attributes.to_dict(),
                            **m2d.to_dict(),
                        }
                        # Attach 3D metrics on full-range strata for clean aggregation
                        if m2d.depth_range == "all":
                            row.update(m3d.to_dict())
                        per_scene_rows.append(row)
        finally:
            if hasattr(adapter, "unload"):
                adapter.unload()
            gc.collect()

    for scene in scenes:
        scene_preds = scene_preds_map[scene.scene_id]
        if cfg.save_scene_plots and scene_preds:
            p_path = plot_scene_panels(
                scene.bundle.rgb_reference,
                scene.lidar_projected_depth_m,
                scene.lidar_projected_conf,
                scene_preds,
                scene.scene_id,
                out_root / "plots" / f"{scene.scene_id}_methods.png",
            )
            plot_paths.append(p_path)

    agg_rows = aggregate_benchmark_rows(per_scene_rows)
    per_scene_csv = write_csv_rows(out_root / "per_scene_metrics.csv", per_scene_rows)
    per_scene_json = write_json_payload(out_root / "per_scene_metrics.json", per_scene_rows)
    aggregate_csv = write_csv_rows(out_root / "aggregate_summary.csv", agg_rows)
    aggregate_json = write_json_payload(out_root / "aggregate_summary.json", agg_rows)

    for fn, fname in (
        (plot_method_comparison_2d, "method_comparison_2d.png"),
        (plot_stratum_breakdown, "stratum_breakdown.png"),
        (plot_method_comparison_3d, "method_comparison_3d.png"),
    ):
        generated = fn(agg_rows, out_root / "plots" / fname)
        if generated is not None:
            plot_paths.append(generated)

    sys_csv: Path | None = None
    sys_json: Path | None = None
    if cfg.device_profile_paths:
        records = load_device_profile_records(cfg.device_profile_paths)
        sys_rows = build_systems_comparison(records, aggregate_rows=agg_rows)
        sys_csv = write_csv_rows(out_root / "systems_comparison.csv", sys_rows)
        sys_json = write_json_payload(out_root / "systems_comparison.json", sys_rows)

    return BenchmarkRunResult(
        output_dir=out_root,
        scene_count=len(scenes),
        validation_error_count=len(val_errors),
        exported_mono_fm_scenes=tuple(exported_scenes),
        per_scene_csv=per_scene_csv,
        per_scene_json=per_scene_json,
        aggregate_csv=aggregate_csv,
        aggregate_json=aggregate_json,
        validation_errors_json=val_err_path,
        systems_comparison_csv=sys_csv,
        systems_comparison_json=sys_json,
        plot_paths=tuple(plot_paths),
        skipped_adapters=skipped_adapters,
    )
