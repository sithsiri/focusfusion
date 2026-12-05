"""Unit tests for Scene Bundle v1 Python loader (Task 1.1)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from focusfusion_dff.bundle import (
    load_scene_bundle,
    project_lidar_to_grid,
    read_depth_bin,
    rgb_to_luma,
    write_depth_bin,
)


def make_synthetic_bundle(
    root: Path,
    *,
    frame_count: int = 10,
    rgb_size: tuple[int, int] = (80, 60),
    lidar_size: tuple[int, int] = (20, 15),
    reverse_order: bool = False,
) -> Path:
    bundle_dir = root / "scene_20261204_000000_syn001"
    frames_dir = bundle_dir / "rgb_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    w, h = rgb_size
    lw, lh = lidar_size

    ref_img = np.zeros((h, w, 3), dtype=np.uint8)
    ref_img[:, :, 1] = 128
    cv2.imwrite(str(bundle_dir / "rgb_reference.png"), cv2.cvtColor(ref_img, cv2.COLOR_RGB2BGR))

    indices = list(range(frame_count))
    if reverse_order:
        indices = list(reversed(indices))

    frames_meta = []
    for pos_in_list, idx in enumerate(indices):
        lens_pos = 0.1 + 0.85 * (idx / max(frame_count - 1, 1))
        actual_pos = lens_pos + 0.002
        diopter = 4.0 - 3.8 * (idx / max(frame_count - 1, 1))
        img = np.full((h, w, 3), fill_value=int(20 + idx * 15) % 255, dtype=np.uint8)
        rel_path = f"rgb_frames/frame_{pos_in_list:02d}.png"
        cv2.imwrite(str(bundle_dir / rel_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        frames_meta.append(
            {
                "frame_index": pos_in_list,
                "file": rel_path,
                "lens_position": lens_pos,
                "actual_lens_position": actual_pos,
                "target_diopter": diopter,
                "timestamp_ns": 1_000_000_000 + pos_in_list * 30_000_000,
                "exposure_duration_seconds": 0.016,
                "iso": 100.0,
                "white_balance_gains": {"red_gain": 1.4, "green_gain": 1.0, "blue_gain": 1.8},
            }
        )

    depth = np.full((lh, lw), fill_value=1.25, dtype="<f4")
    conf = np.full((lh, lw), fill_value=2, dtype=np.uint8)
    depth.tofile(bundle_dir / "lidar_depth.bin")
    conf.tofile(bundle_dir / "lidar_confidence.bin")

    metadata = {
        "schema_version": "1.0",
        "scene_id": bundle_dir.name,
        "created_at_iso8601": "2026-12-04T00:00:00.000Z",
        "device": {
            "model": "iPhone 13 Pro",
            "machine_id": "iPhone14,2",
            "os_version": "17.0",
            "ram_bytes": 6_000_000_000,
        },
        "probe": {
            "lidar_device_supports_locked_focus": True,
            "lidar_lens_position_moved": True,
            "concurrent_depth_active": True,
            "notes": "synthetic",
        },
        "capture_mode": "single_session",
        "handoff_duration_ms": None,
        "intrinsics": {
            "rgb": {
                "width": w,
                "height": h,
                "matrix_3x3_row_major": [float(w), 0.0, w / 2.0, 0.0, float(w), h / 2.0, 0.0, 0.0, 1.0],
                "reference_dimensions": [w, h],
            },
            "lidar": {
                "width": lw,
                "height": lh,
                "matrix_3x3_row_major": [float(w), 0.0, w / 2.0, 0.0, float(w), h / 2.0, 0.0, 0.0, 1.0],
                "reference_dimensions": [w, h],
            },
        },
        "locked_exposure": {"duration_seconds": 0.016, "iso": 100.0},
        "locked_white_balance": {"red_gain": 1.4, "green_gain": 1.0, "blue_gain": 1.8},
        "focal_sweep": {
            "frame_count": frame_count,
            "diopter_range": [4.0, 0.2],
            "frames": frames_meta,
        },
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


def test_loader_parses_synthetic_bundle_and_sorts_lens_position(tmp_path: Path) -> None:
    bundle_dir = make_synthetic_bundle(tmp_path, frame_count=12, reverse_order=True)
    bundle = load_scene_bundle(bundle_dir)

    assert bundle.scene_id == "scene_20261204_000000_syn001"
    assert len(bundle.frames) == 12
    assert bundle.rgb_reference.shape == (60, 80, 3)
    assert bundle.rgb_reference.dtype == np.uint8

    # Verify ascending lens_position sorting even when metadata was reversed
    lens_positions = bundle.lens_positions
    assert np.all(np.diff(lens_positions) > 0)
    assert bundle.frames[0].image_rgb.shape == (60, 80, 3)
    assert bundle.frames[0].image_rgb.dtype == np.uint8

    assert bundle.lidar is not None
    assert bundle.lidar.depth_m.shape == (15, 20)
    assert bundle.lidar.depth_m.dtype == np.float32
    assert bundle.lidar.confidence.shape == (15, 20)
    assert bundle.lidar.confidence.dtype == np.uint8
    assert np.allclose(bundle.lidar.depth_m, 1.25)

    luma = rgb_to_luma(bundle.rgb_reference)
    assert luma.shape == (60, 80)
    assert luma.dtype == np.float32
    assert np.allclose(luma, 0.7152 * (128.0 / 255.0), atol=1e-5)


def test_loader_inference_mode_ignores_lidar_files(tmp_path: Path) -> None:
    bundle_dir = make_synthetic_bundle(tmp_path, frame_count=10)
    (bundle_dir / "lidar_depth.bin").unlink()
    (bundle_dir / "lidar_confidence.bin").unlink()

    bundle = load_scene_bundle(bundle_dir, load_lidar=False)
    assert bundle.lidar is None
    assert len(bundle.frames) == 10


def test_project_lidar_and_depth_bin_roundtrip(tmp_path: Path) -> None:
    bundle_dir = make_synthetic_bundle(tmp_path, rgb_size=(80, 60), lidar_size=(20, 15))
    bundle = load_scene_bundle(bundle_dir)
    assert bundle.lidar is not None

    proj_depth, proj_conf = project_lidar_to_grid(
        bundle.lidar,
        bundle.lidar_intrinsics,
        bundle.rgb_intrinsics,
        target_width=40,
        target_height=30,
    )
    assert proj_depth.shape == (30, 40)
    assert proj_depth.dtype == np.float32
    assert proj_conf.shape == (30, 40)
    assert proj_conf.dtype == np.uint8
    assert np.allclose(proj_depth, 1.25)
    assert np.all(proj_conf == 2)

    out_path = write_depth_bin(tmp_path / "dff_depth.bin", proj_depth)
    loaded = read_depth_bin(out_path, width=40, height=30)
    assert np.array_equal(loaded, proj_depth)


def test_real_captured_bundles_if_present() -> None:
    captures_root = Path(__file__).resolve().parents[2] / "data" / "captures"
    if not captures_root.is_dir():
        pytest.skip("No captured Scene Bundle v1 directories in data/captures/")
    bundles = sorted(p for p in captures_root.iterdir() if p.is_dir() and p.name.startswith("scene_"))
    if not bundles:
        pytest.skip("No scene_* directories found")

    for bundle_dir in bundles:
        bundle = load_scene_bundle(bundle_dir)
        assert 10 <= len(bundle.frames) <= 15
        assert np.all(np.diff(bundle.lens_positions) > 0)
        assert bundle.rgb_reference.shape == (bundle.rgb_height, bundle.rgb_width, 3)
        assert bundle.lidar is not None
        assert bundle.lidar.depth_m.shape == (bundle.lidar.height, bundle.lidar.width)
        assert bundle.lidar.confidence.shape == (bundle.lidar.height, bundle.lidar.width)
