"""Unit and integration tests for focal-stack registration (Task 1.2)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from focusfusion_dff.bundle import load_scene_bundle
from focusfusion_dff.registration import (
    RegistrationConfig,
    register_focal_stack,
    save_registration_diagnostics,
)


def _make_textured_scene(width: int = 320, height: int = 240) -> np.ndarray:
    rng = np.random.default_rng(42)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Multi-frequency checkerboard + circles + noise for strong ECC features
    yy, xx = np.mgrid[0:height, 0:width]
    pattern = (
        80
        + 45 * np.sin(xx * 0.12) * np.cos(yy * 0.12)
        + 35 * np.sin(xx * 0.31 + yy * 0.19)
    )
    img[..., 0] = np.clip(pattern + rng.normal(0, 8, (height, width)), 0, 255).astype(np.uint8)
    img[..., 1] = np.clip(pattern + rng.normal(0, 8, (height, width)), 0, 255).astype(np.uint8)
    img[..., 2] = np.clip(pattern + rng.normal(0, 8, (height, width)), 0, 255).astype(np.uint8)
    cv2.rectangle(img, (40, 40), (130, 120), (220, 60, 40), thickness=3)
    cv2.circle(img, (220, 160), 42, (40, 200, 220), thickness=-1)
    cv2.putText(img, "FF-DFF", (140, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2)
    return img


def _build_warped_bundle(tmp_path: Path, *, inject_blank_frame: int | None = None) -> Path:
    bundle_dir = tmp_path / "scene_20261204_000100_reg01"
    frames_dir = bundle_dir / "rgb_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    w, h = 320, 240
    ref = _make_textured_scene(w, h)
    cv2.imwrite(str(bundle_dir / "rgb_reference.png"), cv2.cvtColor(ref, cv2.COLOR_RGB2BGR))

    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    n_frames = 10
    frames_meta = []

    for i in range(n_frames):
        u = 0.10 + 0.85 * (i / (n_frames - 1))
        if inject_blank_frame == i:
            warped = np.full((h, w, 3), fill_value=128, dtype=np.uint8)
        else:
            true_scale = 1.0 + (-0.08) * (u - 0.70)
            angle = 1.2 * np.sin(i * 0.6)
            tx = 3.5 * np.cos(i * 0.8)
            ty = -2.5 * np.sin(i * 0.5)
            mat = cv2.getRotationMatrix2D((cx, cy), angle, true_scale)
            mat[0, 2] += tx
            mat[1, 2] += ty
            warped = cv2.warpAffine(ref, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        rel = f"rgb_frames/frame_{i:02d}.png"
        cv2.imwrite(str(bundle_dir / rel), cv2.cvtColor(warped, cv2.COLOR_RGB2BGR))
        frames_meta.append(
            {
                "frame_index": i,
                "file": rel,
                "lens_position": u,
                "actual_lens_position": u,
                "target_diopter": 4.0 - 3.8 * (i / (n_frames - 1)),
                "timestamp_ns": 1_000_000_000 + i * 30_000_000,
                "exposure_duration_seconds": 0.016,
                "iso": 100.0,
                "white_balance_gains": {"red_gain": 1.4, "green_gain": 1.0, "blue_gain": 1.8},
            }
        )

    metadata = {
        "schema_version": "1.0",
        "scene_id": bundle_dir.name,
        "created_at_iso8601": "2026-12-04T00:01:00.000Z",
        "device": {"model": "iPhone 13 Pro", "machine_id": "iPhone14,2", "os_version": "17.0", "ram_bytes": 6_000_000_000},
        "probe": {"lidar_device_supports_locked_focus": True, "lidar_lens_position_moved": True, "concurrent_depth_active": True, "notes": "syn"},
        "capture_mode": "single_session",
        "handoff_duration_ms": None,
        "intrinsics": {
            "rgb": {"width": w, "height": h, "matrix_3x3_row_major": [320.0, 0.0, 160.0, 0.0, 320.0, 120.0, 0.0, 0.0, 1.0], "reference_dimensions": [w, h]},
            "lidar": {"width": 32, "height": 24, "matrix_3x3_row_major": [320.0, 0.0, 160.0, 0.0, 320.0, 120.0, 0.0, 0.0, 1.0], "reference_dimensions": [w, h]},
        },
        "locked_exposure": {"duration_seconds": 0.016, "iso": 100.0},
        "locked_white_balance": {"red_gain": 1.4, "green_gain": 1.0, "blue_gain": 1.8},
        "focal_sweep": {"frame_count": n_frames, "diopter_range": [4.0, 0.2], "frames": frames_meta},
        "lidar": {
            "depth_file": "lidar_depth.bin",
            "confidence_file": "lidar_confidence.bin",
            "reference_rgb_file": "rgb_reference.png",
            "width": 32,
            "height": 24,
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


def test_registration_reduces_error_and_recovers_breathing(tmp_path: Path) -> None:
    bundle_dir = _build_warped_bundle(tmp_path)
    bundle = load_scene_bundle(bundle_dir, load_lidar=False)
    cfg = RegistrationConfig(working_width=320, working_height=240)
    reg = register_focal_stack(bundle, cfg)

    assert reg.aligned_luma.shape == (10, 240, 320)
    for res in reg.frame_results:
        assert not res.used_fallback
        assert res.registered_mae < res.raw_mae * 0.5
        assert res.ecc_score > 0.95

    slope, _ = reg.breathing_model
    assert -0.15 < slope < -0.02


def test_registration_low_texture_fallback(tmp_path: Path) -> None:
    bundle_dir = _build_warped_bundle(tmp_path, inject_blank_frame=3)
    bundle = load_scene_bundle(bundle_dir, load_lidar=False)
    cfg = RegistrationConfig(working_width=320, working_height=240)
    reg = register_focal_stack(bundle, cfg)

    assert reg.frame_results[3].used_fallback is True
    assert "low texture" in (reg.frame_results[3].fallback_reason or "")
    assert np.isfinite(reg.aligned_luma[3]).all()
    # Non-blank frames still aligned cleanly
    assert not reg.frame_results[0].used_fallback
    assert not reg.frame_results[8].used_fallback


def test_real_handheld_bundle_registration_and_diagnostics() -> None:
    captures_root = Path(__file__).resolve().parents[2] / "data" / "captures"
    if not captures_root.is_dir():
        pytest.skip("No captured Scene Bundle v1 directories in data/captures/")
    bundles = sorted(p for p in captures_root.iterdir() if p.is_dir() and p.name.startswith("scene_"))
    if not bundles:
        pytest.skip("No scene_* directories found")

    diag_dir = Path(__file__).resolve().parents[2] / "outputs" / "diagnostics"
    for bundle_dir in bundles:
        bundle = load_scene_bundle(bundle_dir, load_lidar=False)
        reg = register_focal_stack(bundle)
        # Sharpest half of stack should reduce MAE substantially
        mean_raw = np.mean([r.raw_mae for r in reg.frame_results])
        mean_reg = np.mean([r.registered_mae for r in reg.frame_results])
        assert mean_reg < mean_raw * 0.80
        assert all(r.ecc_score > 0.90 for r in reg.frame_results if not r.used_fallback)

        overlay_path, gif_path = save_registration_diagnostics(bundle, reg, diag_dir)
        assert overlay_path.is_file() and overlay_path.stat().st_size > 0
        assert gif_path.is_file() and gif_path.stat().st_size > 0


def test_registration_config_orients_to_portrait() -> None:
    cfg = RegistrationConfig(working_width=640, working_height=480)
    assert cfg.oriented_for(1560, 1170) == cfg
    portrait = cfg.oriented_for(1170, 1560)
    assert (portrait.working_width, portrait.working_height) == (480, 640)
