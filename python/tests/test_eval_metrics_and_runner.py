"""Tests for 2D/3D metrics, PLY export, CoreML profile ingestion, and full CLI benchmark (Tasks 4.1-5.1)."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from focusfusion_eval.adapters import ClassicalDfFAdapter, MetricMonoFMAdapter, RelativeMonoFMAdapter
from focusfusion_eval.bundle_loader import load_and_validate_scene
from focusfusion_eval.exporter import validate_mono_fm_depth_bin
from focusfusion_eval.metrics_2d import compute_depth_2d_metrics, compute_stratified_2d_metrics
from focusfusion_eval.metrics_3d import (
    backproject_depth_to_point_cloud,
    compute_chamfer_and_fscore,
    read_ply,
    write_ply,
)
from focusfusion_eval.profiling import CoreMLProfileRecord, build_systems_comparison, load_device_profile_records
from focusfusion_eval.runner import BenchmarkConfig, run_benchmark
from tests.test_eval_bundle_loader import make_trackb_bundle


def test_2d_metrics_analytical_values() -> None:
    # Two pixels: gt = [1.0, 2.0], pred = [1.2, 1.5]
    gt = np.array([[1.0, 2.0]], dtype=np.float32)
    pred = np.array([[1.2, 1.5]], dtype=np.float32)
    mask = np.array([[True, True]])

    m = compute_depth_2d_metrics(pred, gt, mask, min_stratum_pixels=1)
    assert m.valid_pixels == 2
    assert m.sparse_coverage is False
    # AbsRel: mean([0.2/1.0, 0.5/2.0]) = mean([0.2, 0.25]) = 0.225
    assert m.abs_rel == pytest.approx(0.225, rel=1e-5)
    # SqRel: mean([0.04/1.0, 0.25/2.0]) = mean([0.04, 0.125]) = 0.0825
    assert m.sq_rel == pytest.approx(0.0825, rel=1e-5)
    # RMSE: sqrt(mean([0.04, 0.25])) = sqrt(0.145)
    assert m.rmse == pytest.approx(math.sqrt(0.145), rel=1e-5)
    # RMSE_log: sqrt(mean([ln(1.2)^2, ln(0.75)^2]))
    expected_rmse_log = math.sqrt(0.5 * (math.log(1.2) ** 2 + math.log(0.75) ** 2))
    assert m.rmse_log == pytest.approx(expected_rmse_log, rel=1e-5)
    # Ratios: [1.2, 2.0/1.5=1.3333] -> delta1 (<1.25) = 0.5, delta2 (<1.5625) = 1.0
    assert m.delta1 == pytest.approx(0.5, rel=1e-5)
    assert m.delta2 == pytest.approx(1.0, rel=1e-5)
    assert m.delta3 == pytest.approx(1.0, rel=1e-5)


def test_stratified_2d_metrics_near_vs_mid_and_confidence(tmp_path: Path) -> None:
    bdir = make_trackb_bundle(tmp_path, rgb_size=(80, 60), lidar_size=(80, 60), near_depth_m=0.40, far_depth_m=1.60)
    scene = load_and_validate_scene(bdir)
    # Near half exact, far half +0.16m (+10%)
    pred = np.where(scene.lidar_projected_depth_m < 0.5, 0.40, 1.76).astype(np.float32)

    strat = compute_stratified_2d_metrics(scene, pred, min_stratum_pixels=10)
    assert strat["conf_ge1_near_lt_0_5m"].abs_rel == pytest.approx(0.0, abs=1e-6)
    assert strat["conf_ge1_mid_0_5_3_0m"].abs_rel == pytest.approx(0.10, abs=1e-5)
    assert strat["conf_eq2_all"].valid_pixels == (80 * 60) // 2


def test_3d_backprojection_chamfer_fscore_and_ply_roundtrip(tmp_path: Path) -> None:
    h, w = 20, 20
    k = np.array([[100.0, 0.0, 10.0], [0.0, 100.0, 10.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255
    rgb[:, :, 2] = 64

    gt_depth = np.full((h, w), 1.0, dtype=np.float32)
    gt_cloud = backproject_depth_to_point_cloud(gt_depth, k, rgb=rgb, voxel_size_m=None, max_points=None)
    assert gt_cloud.point_count == h * w

    # Identity zero-error cloud
    m_zero = compute_chamfer_and_fscore(gt_cloud.points_xyz, gt_cloud.points_xyz, thresholds_m=(0.02, 0.05))
    assert m_zero.chamfer_l1_m == pytest.approx(0.0, abs=1e-7)
    assert m_zero.chamfer_l2_m2 == pytest.approx(0.0, abs=1e-7)
    assert m_zero.fscores["0.020m"] == pytest.approx(1.0)
    assert m_zero.fscores["0.050m"] == pytest.approx(1.0)

    # Shifted plane in Z by +0.03m: every point's nearest neighbor is ~0.03m away
    # (for interior points shifted along Z, orthogonal distance is 0.03m)
    shifted_pts = gt_cloud.points_xyz.copy()
    shifted_pts[:, 2] += 0.03
    m_shift = compute_chamfer_and_fscore(shifted_pts, gt_cloud.points_xyz, thresholds_m=(0.02, 0.05))
    assert m_shift.chamfer_l1_m == pytest.approx(0.03, abs=1e-5)
    assert m_shift.fscores["0.020m"] == pytest.approx(0.0)
    assert m_shift.fscores["0.050m"] == pytest.approx(1.0)

    # PLY write/read roundtrip (binary and ASCII)
    ply_bin = write_ply(tmp_path / "cloud_bin.ply", gt_cloud, binary=True)
    ply_asc = write_ply(tmp_path / "cloud_asc.ply", gt_cloud, binary=False)
    assert ply_bin.read_bytes().startswith(b"ply\nformat binary_little_endian 1.0\n")
    assert ply_asc.read_text(encoding="ascii").startswith("ply\nformat ascii 1.0\n")

    re_bin = read_ply(ply_bin)
    re_asc = read_ply(ply_asc)
    assert np.allclose(re_bin.points_xyz, gt_cloud.points_xyz, atol=1e-5)
    assert np.array_equal(re_bin.colors_rgb, gt_cloud.colors_rgb)
    assert np.allclose(re_asc.points_xyz, gt_cloud.points_xyz, atol=1e-5)
    assert np.array_equal(re_asc.colors_rgb, gt_cloud.colors_rgb)


def test_coreml_profile_schema_ingestion(tmp_path: Path) -> None:
    prof_path = tmp_path / "iphone13pro_profiles.json"
    prof_path.write_text(
        json.dumps(
            [
                {
                    "schema_version": "1.0",
                    "device_model": "iPhone 13 Pro",
                    "method": "classical_dff",
                    "model_name": "MetalDfF_ModifiedLaplacian",
                    "input_width": 640,
                    "input_height": 480,
                    "median_latency_ms": 212.5,
                    "p95_latency_ms": 248.0,
                    "peak_ram_mb": 340.0,
                    "thermal_state": "nominal",
                    "compute_units": "GPU",
                    "runs": 10,
                },
                {
                    "schema_version": "1.0",
                    "device_model": "iPhone 13 Pro",
                    "method": "depth_anything_v2_small_coreml",
                    "model_name": "Depth-Anything-V2-Small-FP16",
                    "input_width": 518,
                    "input_height": 518,
                    "median_latency_ms": 68.4,
                    "p95_latency_ms": 79.1,
                    "peak_ram_mb": 520.0,
                    "thermal_state": "fair",
                    "compute_units": "ALL",
                    "runs": 20,
                },
            ]
        ),
        encoding="utf-8",
    )
    records = load_device_profile_records([prof_path])
    assert len(records) == 2
    assert records[1].thermal_state == "fair"

    sys_rows = build_systems_comparison(
        records,
        aggregate_rows=[
            {
                "method": "classical_dff",
                "stratum": "conf_ge1_all",
                "tag_group": "all",
                "abs_rel_mean": 0.14,
                "rmse_mean": 0.22,
                "delta1_mean": 0.85,
                "chamfer_l1_m_mean": 0.04,
            }
        ],
    )
    assert sys_rows[0]["abs_rel_mean"] == pytest.approx(0.14)
    assert sys_rows[1]["median_latency_ms"] == pytest.approx(68.4)

    with pytest.raises(ValueError, match="thermal_state"):
        CoreMLProfileRecord.from_dict(
            {
                "device_model": "iPhone 13 Pro",
                "method": "x",
                "model_name": "y",
                "input_width": 518,
                "input_height": 518,
                "median_latency_ms": 10.0,
                "p95_latency_ms": 12.0,
                "peak_ram_mb": 100.0,
                "thermal_state": "molten",
            }
        )


def test_end_to_end_multi_scene_benchmark_runner_and_cli(tmp_path: Path) -> None:
    scenes_root = tmp_path / "bundles"
    b1 = make_trackb_bundle(scenes_root, "scene_20261205_000101_a", rgb_size=(80, 60), lidar_size=(40, 30), textured=True, shift_px=0.0)
    b2 = make_trackb_bundle(scenes_root, "scene_20261205_000102_b", rgb_size=(80, 60), lidar_size=(40, 30), textured=False, shift_px=0.0)
    bad = scenes_root / "scene_20261205_000103_corrupt"
    bad.mkdir(parents=True)

    prof_path = tmp_path / "device_profiles.json"
    prof_path.write_text(
        json.dumps(
            {
                "device_model": "iPhone 13 Pro",
                "method": "classical_dff",
                "model_name": "MetalDfF",
                "input_width": 640,
                "input_height": 480,
                "median_latency_ms": 225.0,
                "p95_latency_ms": 260.0,
                "peak_ram_mb": 350.0,
                "thermal_state": "nominal",
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_bench"
    adapters = [
        ClassicalDfFAdapter(),
        RelativeMonoFMAdapter(
            variant="small",
            alignment_modes=("median_scaled", "affine_aligned"),
            predictor_callable=lambda rgb: np.full(rgb.shape[:2], 1.0, dtype=np.float32),
        ),
        MetricMonoFMAdapter(
            predictor_callable=lambda rgb, _fx: np.full(rgb.shape[:2], 1.15, dtype=np.float32),
        ),
    ]
    cfg = BenchmarkConfig(
        track_a_backend="depth_pro",
        min_stratum_pixels=10,
        device_profile_paths=(prof_path,),
    )
    res = run_benchmark([scenes_root], out_dir, adapters=adapters, config=cfg)

    assert res.scene_count == 2
    assert res.validation_error_count == 1
    assert set(res.exported_mono_fm_scenes) == {"scene_20261205_000101_a", "scene_20261205_000102_b"}

    for bdir in (b1, b2):
        arr = validate_mono_fm_depth_bin(bdir, expected_shape=(60, 80))
        assert np.allclose(arr, 1.15)

    assert res.per_scene_csv.is_file()
    assert res.per_scene_json.is_file()
    assert res.aggregate_csv.is_file()
    assert res.aggregate_json.is_file()
    assert res.systems_comparison_csv is not None and res.systems_comparison_csv.is_file()
    assert (out_dir / "ply" / "scene_20261205_000101_a" / "depth_pro.ply").is_file()
    assert (out_dir / "plots" / "method_comparison_2d.png").is_file()
    assert (out_dir / "plots" / "stratum_breakdown.png").is_file()
    assert (out_dir / "plots" / "method_comparison_3d.png").is_file()
    assert (out_dir / "plots" / "scene_20261205_000101_a_methods.png").is_file()

    with res.aggregate_csv.open(encoding="utf-8") as f:
        agg_rows = list(csv.DictReader(f))
    methods_seen = {r["method"] for r in agg_rows}
    assert {"classical_dff", "depth_anything_v2_small_median_scaled", "depth_anything_v2_small_affine_aligned", "depth_pro"} <= methods_seen

    # Also smoke-test CLI invocation with classical_dff
    cli_out = tmp_path / "cli_out"
    python_root = Path(__file__).resolve().parents[1]
    env = {"PYTHONPATH": str(python_root), "PATH": "/usr/bin:/bin:/opt/homebrew/bin"}
    cli_help = subprocess.run(
        [sys.executable, "-m", "focusfusion_eval.cli", "--help"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert "FocusFusion Depth & 3D Benchmark CLI" in cli_help.stdout
    subprocess.run(
        [
            sys.executable,
            "-m",
            "focusfusion_eval.cli",
            str(b1),
            "--out-dir",
            str(cli_out),
            "--methods",
            "classical_dff",
            "--no-export-mono-fm",
        ],
        check=True,
        env=env,
    )
    assert (cli_out / "aggregate_summary.json").is_file()
