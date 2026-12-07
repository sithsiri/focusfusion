"""Unit tests for the Depth & 3D Benchmark Scene Bundle loader, validation, and failure-mode tags (Tasks 1.1 & 1.2)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from focusfusion_eval.bundle_loader import (
    BundleValidationError,
    discover_and_validate_scenes,
    load_and_validate_scene,
)


def make_trackb_bundle(
    root: Path,
    scene_id: str = "scene_20261205_000001_tb01",
    *,
    rgb_size: tuple[int, int] = (160, 120),
    lidar_size: tuple[int, int] = (40, 30),
    textured: bool = True,
    shift_px: float = 0.0,
    near_depth_m: float = 0.40,
    far_depth_m: float = 1.60,
    write_dff: bool = True,
    tags: list[str] | None = None,
) -> Path:
    bundle_dir = root / scene_id
    frames_dir = bundle_dir / "rgb_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    w, h = rgb_size
    lw, lh = lidar_size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if textured:
        # Multi-frequency non-periodic pattern so optical flow doesn't alias on shifts
        base_luma = (
            0.5
            + 0.22 * np.sin(xx * 0.23 + 0.3) * np.cos(yy * 0.19)
            + 0.18 * np.sin(xx * 0.07 + yy * 0.11)
        )
    else:
        base_luma = np.full((h, w), 0.52, dtype=np.float32)

    ref_rgb = np.repeat(np.clip(base_luma * 255.0, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    cv2.imwrite(str(bundle_dir / "rgb_reference.png"), cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2BGR))

    n_frames = 10
    frames_meta = []
    for idx in range(n_frames):
        dx = shift_px * ((idx - n_frames // 2) / max(n_frames // 2, 1))
        dy = 0.5 * dx
        if textured and abs(shift_px) > 1e-6:
            shifted = (
                0.5
                + 0.22 * np.sin((xx - dx) * 0.23 + 0.3) * np.cos((yy - dy) * 0.19)
                + 0.18 * np.sin((xx - dx) * 0.07 + (yy - dy) * 0.11)
            )
        else:
            shifted = base_luma
        img_rgb = np.repeat(np.clip(shifted * 255.0, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        rel = f"rgb_frames/frame_{idx:02d}.png"
        cv2.imwrite(str(bundle_dir / rel), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        lens_pos = 0.1 + 0.8 * (idx / (n_frames - 1))
        frames_meta.append(
            {
                "frame_index": idx,
                "file": rel,
                "lens_position": lens_pos,
                "actual_lens_position": lens_pos,
                "target_diopter": 4.0 - 3.8 * (idx / (n_frames - 1)),
                "timestamp_ns": 1_000_000_000 + idx * 30_000_000,
                "exposure_duration_seconds": 0.016,
                "iso": 100.0,
                "white_balance_gains": {"red_gain": 1.4, "green_gain": 1.0, "blue_gain": 1.8},
            }
        )

    lx = np.arange(lw)[None, :]
    lidar_depth = np.where(lx < lw // 2, near_depth_m, far_depth_m).astype("<f4")
    lidar_depth = np.broadcast_to(lidar_depth, (lh, lw)).copy()
    lidar_conf = np.where(np.arange(lh)[:, None] < lh // 2, 2, 1).astype(np.uint8)
    lidar_conf = np.broadcast_to(lidar_conf, (lh, lw)).copy()
    lidar_depth.tofile(bundle_dir / "lidar_depth.bin")
    lidar_conf.tofile(bundle_dir / "lidar_confidence.bin")

    if write_dff:
        rx = np.arange(w)[None, :]
        dff_depth = np.where(rx < w // 2, near_depth_m + 0.02, far_depth_m - 0.03).astype("<f4")
        dff_depth = np.broadcast_to(dff_depth, (h, w)).copy()
        dff_depth.tofile(bundle_dir / "dff_depth.bin")

    metadata: dict[str, object] = {
        "schema_version": "1.0",
        "scene_id": scene_id,
        "created_at_iso8601": "2026-12-05T00:00:00.000Z",
        "device": {"model": "iPhone 13 Pro", "machine_id": "iPhone14,2", "os_version": "17.2", "ram_bytes": 6_000_000_000},
        "probe": {"lidar_device_supports_locked_focus": True, "lidar_lens_position_moved": True, "concurrent_depth_active": True, "notes": "syn"},
        "capture_mode": "single_session",
        "handoff_duration_ms": None,
        "intrinsics": {
            "rgb": {"width": w, "height": h, "matrix_3x3_row_major": [float(w), 0.0, w / 2.0, 0.0, float(w), h / 2.0, 0.0, 0.0, 1.0], "reference_dimensions": [w, h]},
            "lidar": {"width": lw, "height": lh, "matrix_3x3_row_major": [float(w), 0.0, w / 2.0, 0.0, float(w), h / 2.0, 0.0, 0.0, 1.0], "reference_dimensions": [w, h]},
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
    if tags is not None:
        metadata["tags"] = tags
    (bundle_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return bundle_dir


def test_load_and_validate_scene_masks_and_dtypes(tmp_path: Path) -> None:
    bdir = make_trackb_bundle(tmp_path, rgb_size=(160, 120), lidar_size=(40, 30))
    scene = load_and_validate_scene(bdir)

    assert scene.rgb_shape == (120, 160)
    assert scene.dff_depth_m is not None
    assert scene.dff_depth_m.shape == (120, 160)
    assert scene.dff_depth_m.dtype == np.float32
    assert scene.lidar_projected_depth_m.shape == (120, 160)
    assert scene.lidar_projected_conf.shape == (120, 160)
    assert scene.rgb_intrinsics_px.shape == (3, 3)
    assert scene.lidar_intrinsics_px.shape == (3, 3)
    # Scaled LiDAR fx should be (40/160) * 160 = 40.0
    assert scene.lidar_intrinsics_px[0, 0] == pytest.approx(40.0)

    # Half the image has conf=2, all in-bounds projected pixels have conf>=1
    assert scene.masks.counts["conf_ge1_all"] == 159 * 119
    assert scene.masks.counts["conf_eq2_all"] == int(np.sum(scene.lidar_projected_conf == 2)) == 159 * 59
    assert scene.masks.counts["conf_ge1_near_lt_0_5m"] > 7000
    assert scene.masks.counts["conf_ge1_mid_0_5_3_0m"] > 7000


def test_validation_error_isolation_for_corrupt_bundles(tmp_path: Path) -> None:
    valid = make_trackb_bundle(tmp_path, "scene_20261205_000001_ok")
    missing_meta = tmp_path / "scene_20261205_000002_nometa"
    missing_meta.mkdir()

    bad_dff = make_trackb_bundle(tmp_path, "scene_20261205_000003_baddff")
    (bad_dff / "dff_depth.bin").write_bytes(b"\x00" * 16)

    missing_intr = make_trackb_bundle(tmp_path, "scene_20261205_000004_nointr")
    meta = json.loads((missing_intr / "metadata.json").read_text(encoding="utf-8"))
    del meta["intrinsics"]
    (missing_intr / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    scenes, errors = discover_and_validate_scenes([valid, missing_meta, bad_dff, missing_intr])
    assert len(scenes) == 1
    assert scenes[0].scene_id == "scene_20261205_000001_ok"
    assert len(errors) == 3
    assert all(isinstance(e, BundleValidationError) and len(e.errors) >= 1 for e in errors)


def test_failure_mode_low_texture_and_handheld_motion_tags(tmp_path: Path) -> None:
    flat_dir = make_trackb_bundle(tmp_path, "scene_20261205_000005_flat", textured=False, shift_px=0.0)
    static_tex_dir = make_trackb_bundle(tmp_path, "scene_20261205_000006_static", textured=True, shift_px=0.0)
    shaky_dir = make_trackb_bundle(tmp_path, "scene_20261205_000007_shaky", textured=True, shift_px=12.0)

    flat = load_and_validate_scene(flat_dir)
    static_tex = load_and_validate_scene(static_tex_dir)
    shaky = load_and_validate_scene(shaky_dir)

    assert flat.attributes.is_low_texture is True
    assert flat.attributes.low_texture_score > 0.9
    assert "low_texture" in flat.attributes.tags

    assert static_tex.attributes.is_low_texture is False
    assert static_tex.attributes.is_handheld_motion is False
    assert static_tex.attributes.handheld_motion_px < 1.0

    assert shaky.attributes.is_handheld_motion is True
    assert shaky.attributes.handheld_motion_px > 8.0
    assert "handheld_motion" in shaky.attributes.tags


def test_real_captured_bundles_load_in_track_b() -> None:
    captures_root = Path(__file__).resolve().parents[2] / "data" / "captures"
    if not captures_root.is_dir():
        pytest.skip("No captured bundles in data/captures")
    scenes, errors = discover_and_validate_scenes([captures_root])
    if not scenes:
        pytest.skip("No valid captured bundles found")
    assert len(errors) == 0
    for s in scenes:
        assert s.rgb_shape in {(1170, 1560), (1560, 1170)}
        assert s.dff_depth_m is not None and s.dff_depth_m.shape == s.rgb_shape
        assert s.masks.counts["conf_ge1_all"] > 0
