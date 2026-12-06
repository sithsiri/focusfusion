"""Unit and CLI integration tests for 1/d calibration and standalone inference (Tasks 2.1 & 2.2)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from focusfusion_dff.bundle import load_scene_bundle, read_depth_bin
from focusfusion_dff.calibration import (
    CalibrationLUT,
    CalibrationSamplingConfig,
    filter_calibration_outliers,
    fit_calibration_lut,
    is_valid_monotonic_quadratic,
    sample_paired_calibration_pixels,
)
from focusfusion_dff.cost_volume import CostVolumeConfig, build_focus_cost_volume
from focusfusion_dff.pipeline import (
    evaluate_dff_against_lidar,
    run_dff_inference,
    save_side_by_side_plot,
)
from focusfusion_dff.registration import RegistrationConfig, register_focal_stack


def _make_calibrated_synthetic_bundle(
    root: Path,
    scene_id: str,
    *,
    near_depth_m: float,
    far_depth_m: float,
    a_true: float = -15.0,
    b_true: float = 12.5,
    corrupt_edge_lidar: bool = False,
) -> Path:
    bundle_dir = root / scene_id
    frames_dir = bundle_dir / "rgb_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    w, h = 160, 120
    lw, lh = 40, 30
    rng = np.random.default_rng(abs(hash(scene_id)) % 10000)

    yy, xx = np.mgrid[0:h, 0:w]
    tex_l = (0.35 + 0.25 * np.sin(xx * 0.45) * np.cos(yy * 0.45)).astype(np.float32)
    tex_r = (0.65 + 0.25 * np.sin(xx * 0.50 + 0.8) * np.cos(yy * 0.40)).astype(np.float32)
    tex_l += rng.normal(0, 0.008, (h, w)).astype(np.float32)
    tex_r += rng.normal(0, 0.008, (h, w)).astype(np.float32)

    mid_x = w // 2
    ref_luma = np.clip(np.where(xx < mid_x, tex_l, tex_r), 0.0, 1.0)
    ref_rgb = np.repeat((ref_luma * 255.0).astype(np.uint8)[..., None], 3, axis=2)
    cv2.imwrite(str(bundle_dir / "rgb_reference.png"), cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2BGR))

    u_near = (1.0 / near_depth_m - b_true) / a_true
    u_far = (1.0 / far_depth_m - b_true) / a_true

    n_frames = 12
    lens_grid = np.linspace(0.55, 0.90, n_frames)
    frames_meta = []
    for idx, u in enumerate(lens_grid):
        sigma_l = 0.05 + 45.0 * abs(u - u_near)
        sigma_r = 0.05 + 45.0 * abs(u - u_far)
        bl = cv2.GaussianBlur(tex_l, (0, 0), sigmaX=sigma_l) if sigma_l > 0.2 else tex_l
        br = cv2.GaussianBlur(tex_r, (0, 0), sigmaX=sigma_r) if sigma_r > 0.2 else tex_r
        img_luma = np.clip(np.where(xx < mid_x, bl, br), 0.0, 1.0)
        img_rgb = np.repeat((img_luma * 255.0).astype(np.uint8)[..., None], 3, axis=2)
        rel = f"rgb_frames/frame_{idx:02d}.png"
        cv2.imwrite(str(bundle_dir / rel), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        frames_meta.append(
            {
                "frame_index": idx,
                "file": rel,
                "lens_position": float(u),
                "actual_lens_position": float(u),
                "target_diopter": 4.0 - 3.8 * (idx / (n_frames - 1)),
                "timestamp_ns": 1_000_000_000 + idx * 30_000_000,
                "exposure_duration_seconds": 0.016,
                "iso": 100.0,
                "white_balance_gains": {"red_gain": 1.4, "green_gain": 1.0, "blue_gain": 1.8},
            }
        )

    l_mid = lw // 2
    lx = np.arange(lw)[None, :]
    lidar_depth = np.where(lx < l_mid, near_depth_m, far_depth_m).astype("<f4")
    lidar_depth = np.broadcast_to(lidar_depth, (lh, lw)).copy()
    if corrupt_edge_lidar:
        # Inject edge bleed right at the discontinuity column
        lidar_depth[:, l_mid - 1 : l_mid + 1] = 4.9
    lidar_conf = np.full((lh, lw), 2, dtype=np.uint8)
    lidar_depth.tofile(bundle_dir / "lidar_depth.bin")
    lidar_conf.tofile(bundle_dir / "lidar_confidence.bin")

    metadata = {
        "schema_version": "1.0",
        "scene_id": scene_id,
        "created_at_iso8601": "2026-12-04T00:02:00.000Z",
        "device": {"model": "iPhone 13 Pro", "machine_id": "iPhone14,2", "os_version": "17.0", "ram_bytes": 6_000_000_000},
        "probe": {"lidar_device_supports_locked_focus": True, "lidar_lens_position_moved": True, "concurrent_depth_active": True, "notes": "syn"},
        "capture_mode": "single_session",
        "handoff_duration_ms": None,
        "intrinsics": {
            "rgb": {"width": w, "height": h, "matrix_3x3_row_major": [160.0, 0.0, 80.0, 0.0, 160.0, 60.0, 0.0, 0.0, 1.0], "reference_dimensions": [w, h]},
            "lidar": {"width": lw, "height": lh, "matrix_3x3_row_major": [160.0, 0.0, 80.0, 0.0, 160.0, 60.0, 0.0, 0.0, 1.0], "reference_dimensions": [w, h]},
        },
        "locked_exposure": {"duration_seconds": 0.016, "iso": 100.0},
        "locked_white_balance": {"red_gain": 1.4, "green_gain": 1.0, "blue_gain": 1.8},
        "focal_sweep": {"frame_count": n_frames, "diopter_range": [4.0, 0.2], "frames": frames_meta},
        "lidar": {
            "depth_file": "lidar_depth.bin",
            "confidence_file": "lidar_confidence.bin",
            "reference_rgb_file": "rgb_reference.png",
            "width": lw,
            "height": lh,
            "depth_dtype": "float32_le",
            "depth_unit": "meters",
            "confidence_dtype": "uint8",
            "confidence_values": [0, 1, 2],
            "confidence_source": "depth_data_quality_mapped",
            "depth_quality": "high",
            "depth_accuracy": "absolute",
            "is_filtered": False,
            "timestamp_ns": 2_000_000_000,
        },
    }
    (bundle_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return bundle_dir


def test_lidar_edge_erosion_excludes_boundary_bleed(tmp_path: Path) -> None:
    bdir = _make_calibrated_synthetic_bundle(
        tmp_path, "scene_20261204_000201_edge01", near_depth_m=0.70, far_depth_m=2.00, corrupt_edge_lidar=True
    )
    bundle = load_scene_bundle(bdir)
    rc = RegistrationConfig(working_width=160, working_height=120)
    cc = CostVolumeConfig(guided_radius=6, refine_lens_with_confidence=False)
    reg = register_focal_stack(bundle, rc)
    cv_res = build_focus_cost_volume(reg, cc)

    u_s, inv_d = sample_paired_calibration_pixels(
        bundle, reg, cv_res, CalibrationSamplingConfig(edge_erosion_kernel=5)
    )
    assert u_s.size > 1000
    # Corrupted 4.9m edge bleed (1/d = 0.204 D) must be excluded by erosion + gradient filter
    assert float(np.min(inv_d)) > 0.40


def test_calibration_fit_heldout_and_standalone_inference(tmp_path: Path) -> None:
    train_a = _make_calibrated_synthetic_bundle(
        tmp_path, "scene_20261204_000202_tr01", near_depth_m=0.60, far_depth_m=1.40
    )
    train_b = _make_calibrated_synthetic_bundle(
        tmp_path, "scene_20261204_000203_tr02", near_depth_m=0.90, far_depth_m=2.50
    )
    heldout = _make_calibrated_synthetic_bundle(
        tmp_path, "scene_20261204_000204_val1", near_depth_m=0.75, far_depth_m=1.80
    )

    rc = RegistrationConfig(working_width=160, working_height=120)
    cc = CostVolumeConfig(guided_radius=8, refine_lens_with_confidence=False)
    lut = fit_calibration_lut([train_a, train_b], reg_config=rc, cv_config=cc)

    lut_path = lut.save(tmp_path / "calibration_lut.json")
    lut_reloaded = CalibrationLUT.load(lut_path)
    assert lut_reloaded.a == pytest.approx(lut.a, rel=1e-6)
    assert lut_reloaded.b == pytest.approx(lut.b, rel=1e-6)
    assert lut.fit_diagnostics["r2_diopter"] > 0.90
    assert lut.fit_diagnostics["rmse_diopter"] < 0.20

    # Evaluate on heldout capture AFTER removing LiDAR files to prove standalone inference
    # First keep copies of lidar files for post-inference evaluation
    lidar_depth_bytes = (heldout / "lidar_depth.bin").read_bytes()
    lidar_conf_bytes = (heldout / "lidar_confidence.bin").read_bytes()
    (heldout / "lidar_depth.bin").unlink()
    (heldout / "lidar_confidence.bin").unlink()

    inf = run_dff_inference(heldout, lut_reloaded, reg_config=rc, cv_config=cc)
    assert inf.output_path.is_file()
    disk_depth = read_depth_bin(inf.output_path, width=160, height=120)
    assert np.allclose(disk_depth, inf.dff_depth_m)

    # Restore LiDAR strictly for post-hoc metric check
    (heldout / "lidar_depth.bin").write_bytes(lidar_depth_bytes)
    (heldout / "lidar_confidence.bin").write_bytes(lidar_conf_bytes)
    metrics = evaluate_dff_against_lidar(heldout, inf.output_path)
    assert metrics.abs_rel < 0.15
    assert metrics.rmse_m < 0.25

    plot_path = save_side_by_side_plot(heldout, inf, metrics, tmp_path / "heldout_plot.png")
    assert plot_path.is_file() and plot_path.stat().st_size > 0


def test_cli_end_to_end_on_real_captures_if_present(tmp_path: Path) -> None:
    captures_root = Path(__file__).resolve().parents[2] / "data" / "captures"
    if not captures_root.is_dir():
        pytest.skip("No captured Scene Bundle v1 directories in data/captures/")
    bundles = sorted(p for p in captures_root.iterdir() if p.is_dir() and p.name.startswith("scene_"))
    if len(bundles) < 2:
        pytest.skip("Need at least 2 real captures for calibration + held-out evaluation")

    python_root = Path(__file__).resolve().parents[1]
    lut_path = tmp_path / "calibration_lut.json"
    report_dir = tmp_path / "report"

    env = {"PYTHONPATH": str(python_root), "PATH": "/usr/bin:/bin:/opt/homebrew/bin"}
    subprocess.run(
        [sys.executable, "-m", "focusfusion_dff.cli", "calibrate", *[str(b) for b in bundles], "--out", str(lut_path)],
        check=True,
        env=env,
    )
    assert lut_path.is_file()

    subprocess.run(
        [sys.executable, "-m", "focusfusion_dff.cli", "evaluate", *[str(b) for b in bundles], "--lut", str(lut_path), "--report-dir", str(report_dir)],
        check=True,
        env=env,
    )
    report_json = report_dir / "evaluation_report.json"
    assert report_json.is_file()
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert len(report["scenes"]) == len(bundles)
    for b in bundles:
        assert (report_dir / f"{b.name}_comparison.png").is_file()



def test_quadratic_monotonicity_full_domain_validation() -> None:
    assert not is_valid_monotonic_quadratic(-20.0, 15.0, 11.0, u_min=0.0, u_max=1.0)
    assert is_valid_monotonic_quadratic(-22.33, 13.01, 8.50, u_min=0.0, u_max=1.0)

    bad_lut = CalibrationLUT(
        schema_version="1.0",
        device_model="iPhone 13 Pro",
        machine_id="iPhone14,2",
        camera_position="back_wide",
        focus_operator="modified_laplacian",
        filter_mode="guided",
        working_resolution=(640, 480),
        model_type="quadratic_inv_depth",
        a=-20.0,
        b=15.0,
        c=11.0,
        u_min=0.0,
        u_max=1.0,
        min_depth_m=0.25,
        max_depth_m=5.0,
        min_diopter=0.2,
        max_diopter=4.0,
        breathing_slope=-0.082,
        breathing_intercept=1.058,
        fit_diagnostics={},
        created_at_iso8601="",
    )
    assert bad_lut.calibrated_diopter_range() is None


def test_filter_calibration_outliers_rejects_flat_wall_extremes() -> None:
    rng = np.random.default_rng(7)
    v_in = rng.uniform(0.3, 3.0, size=400)
    u_in = (v_in - 12.5) / (-15.0) + rng.normal(0.0, 0.004, size=400)
    u_out = np.concatenate([np.full(40, 0.56), np.full(40, 0.89)])
    v_out = np.concatenate([np.full(40, 0.35), np.full(40, 2.8)])

    u_clean, v_clean = filter_calibration_outliers(
        np.concatenate([u_in, u_out]),
        np.concatenate([v_in, v_out]),
    )
    assert u_clean.size <= 410
    assert u_clean.size >= 380
    assert np.max(np.abs(v_clean - (-15.0 * u_clean + 12.5))) < 0.6


def test_run_dff_inference_hires_focus_path(tmp_path: Path) -> None:
    bdir = _make_calibrated_synthetic_bundle(
        tmp_path, "scene_20261204_000205_hi01", near_depth_m=0.70, far_depth_m=1.80
    )
    lut = CalibrationLUT(
        schema_version="1.0",
        device_model="iPhone 13 Pro",
        machine_id="iPhone14,2",
        camera_position="back_wide",
        focus_operator="modified_laplacian",
        filter_mode="guided",
        working_resolution=(80, 60),
        model_type="affine_inv_depth",
        a=-15.0,
        b=12.5,
        c=0.0,
        u_min=0.0,
        u_max=1.0,
        min_depth_m=0.25,
        max_depth_m=5.0,
        min_diopter=0.2,
        max_diopter=4.0,
        breathing_slope=-0.082,
        breathing_intercept=1.058,
        fit_diagnostics={},
        created_at_iso8601="",
    )
    cc = CostVolumeConfig(guided_radius=6, refinement_radius=8)
    out = run_dff_inference(bdir, lut, cv_config=cc, focus_scale=2)
    assert out.dff_depth_working_m.shape == (60, 80)
    assert out.dff_depth_m.shape == (120, 160)
    metrics = evaluate_dff_against_lidar(bdir, out.output_path)
    assert metrics.abs_rel < 0.15
