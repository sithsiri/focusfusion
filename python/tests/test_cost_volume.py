"""Unit tests for 3D focus cost-volume construction and peak interpolation (Task 1.3)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from focusfusion_dff.bundle import load_scene_bundle
from focusfusion_dff.cost_volume import CostVolumeConfig, build_focus_cost_volume
from focusfusion_dff.registration import RegisteredStack, register_focal_stack


def _make_synthetic_two_plane_stack(
    *,
    n_slices: int = 11,
    width: int = 128,
    height: int = 96,
    left_peak: float = 3.25,
    right_peak: float = 6.75,
) -> RegisteredStack:
    """Create a synthetic registered focal stack with two textured depth planes and sharp edge."""
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:height, 0:width]
    tex_left = (0.35 + 0.25 * np.sin(xx * 0.45) * np.cos(yy * 0.45)).astype(np.float32)
    tex_right = (0.65 + 0.25 * np.sin(xx * 0.50 + 1.0) * np.cos(yy * 0.40)).astype(np.float32)
    tex_left += rng.normal(0, 0.01, (height, width)).astype(np.float32)
    tex_right += rng.normal(0, 0.01, (height, width)).astype(np.float32)

    mid_x = width // 2
    ref_luma = np.where(xx < mid_x, tex_left, tex_right)
    ref_luma = np.clip(ref_luma, 0.0, 1.0).astype(np.float32)
    ref_rgb = np.repeat((ref_luma * 255.0).astype(np.uint8)[..., None], 3, axis=2)

    lens_positions = np.linspace(0.1, 0.9, n_slices, dtype=np.float64)
    aligned = np.empty((n_slices, height, width), dtype=np.float32)

    for k in range(n_slices):
        sigma_l = 0.1 + 1.4 * abs(k - left_peak)
        sigma_r = 0.1 + 1.4 * abs(k - right_peak)
        blur_l = cv2.GaussianBlur(tex_left, (0, 0), sigmaX=sigma_l) if sigma_l > 0.2 else tex_left
        blur_r = cv2.GaussianBlur(tex_right, (0, 0), sigmaX=sigma_r) if sigma_r > 0.2 else tex_right
        aligned[k] = np.clip(np.where(xx < mid_x, blur_l, blur_r), 0.0, 1.0)

    return RegisteredStack(
        reference_rgb=ref_rgb,
        reference_luma=ref_luma,
        aligned_luma=aligned,
        lens_positions=lens_positions,
        working_width=width,
        working_height=height,
        frame_results=(),
        breathing_model=(0.0, 1.0),
    )


@pytest.mark.parametrize("operator", ["modified_laplacian", "tenengrad"])
@pytest.mark.parametrize("filter_mode", ["guided", "joint_bilateral"])
def test_subframe_peak_interpolation_and_edge_preservation(operator: str, filter_mode: str) -> None:
    stack = _make_synthetic_two_plane_stack(left_peak=3.3, right_peak=6.7)
    cfg = CostVolumeConfig(
        focus_operator=operator,  # type: ignore[arg-type]
        filter_mode=filter_mode,  # type: ignore[arg-type]
        guided_radius=8,
        bilateral_radius=5,
        refine_lens_with_confidence=False,
    )
    res = build_focus_cost_volume(stack, cfg)

    assert res.raw_volume.shape == stack.aligned_luma.shape
    assert res.filtered_volume.shape == stack.aligned_luma.shape
    assert res.lens_position_map.shape == (96, 128)
    assert res.confidence_map.shape == (96, 128)

    # Interior masks well away from the central step edge and image border
    left_region = res.continuous_indices[15:-15, 15:48]
    right_region = res.continuous_indices[15:-15, 80:113]
    assert abs(float(np.median(left_region)) - 3.3) < 0.35
    assert abs(float(np.median(right_region)) - 6.7) < 0.35

    # Verify sub-frame precision (not quantized to integers)
    assert abs(float(np.median(left_region)) - 3.0) > 0.1
    assert abs(float(np.median(right_region)) - 7.0) > 0.1

    # Verify sharp edge transition across x=64 (narrow transition zone)
    left_edge = float(np.median(res.continuous_indices[20:-20, 56]))
    right_edge = float(np.median(res.continuous_indices[20:-20, 72]))
    assert right_edge - left_edge > 2.0


def test_boundary_peaks_clamped_with_reduced_confidence() -> None:
    stack = _make_synthetic_two_plane_stack(left_peak=0.0, right_peak=10.0)
    cfg = CostVolumeConfig(
        guided_radius=6,
        refine_lens_with_confidence=False,
        boundary_confidence_scale=0.25,
    )
    res = build_focus_cost_volume(stack, cfg)

    left_interior = res.is_boundary_peak[15:-15, 15:48]
    right_interior = res.is_boundary_peak[15:-15, 80:113]
    assert np.mean(left_interior) > 0.85
    assert np.mean(right_interior) > 0.85

    left_idx = res.continuous_indices[15:-15, 15:48]
    right_idx = res.continuous_indices[15:-15, 80:113]
    assert np.all(left_idx >= 0.0)
    assert np.all(right_idx <= 10.0)
    assert np.median(res.confidence_map[res.is_boundary_peak]) <= 0.25


def test_low_texture_noise_does_not_create_confident_boundary_peaks() -> None:
    rng = np.random.default_rng(42)
    height, width, n_slices = 64, 96, 24
    reference = np.full((height, width), 0.5, dtype=np.float32)
    aligned = np.stack(
        [
            reference + rng.normal(0.0, 1e-6, (height, width)).astype(np.float32)
            for _ in range(n_slices)
        ]
    )
    stack = RegisteredStack(
        reference_rgb=np.full((height, width, 3), 128, dtype=np.uint8),
        reference_luma=reference,
        aligned_luma=aligned,
        lens_positions=np.linspace(0.58, 0.82, n_slices, dtype=np.float64),
        working_width=width,
        working_height=height,
        frame_results=(),
        breathing_model=(0.0, 1.0),
    )

    res = build_focus_cost_volume(stack, CostVolumeConfig(guided_radius=4, refinement_radius=32))

    assert float(np.median(res.confidence_map)) < 0.02
    assert float(np.quantile(res.confidence_map, 0.99)) < 0.02
    assert np.isfinite(res.lens_position_map).all()


def test_confidence_refinement_preserves_synthetic_depth_edge() -> None:
    stack = _make_synthetic_two_plane_stack(n_slices=24, left_peak=6.0, right_peak=17.0)
    res = build_focus_cost_volume(
        stack,
        CostVolumeConfig(guided_radius=8, refinement_radius=32),
    )

    left = float(np.median(res.lens_position_map[15:-15, 15:48]))
    right = float(np.median(res.lens_position_map[15:-15, 80:113]))
    assert right - left > 0.15


def test_real_bundle_cost_volume_smoothness() -> None:
    captures_root = Path(__file__).resolve().parents[2] / "data" / "captures"
    if not captures_root.is_dir():
        pytest.skip("No captured Scene Bundle v1 directories in data/captures/")
    bundles = sorted(p for p in captures_root.iterdir() if p.is_dir() and p.name.startswith("scene_"))
    if not bundles:
        pytest.skip("No scene_* directories found")

    bundle = load_scene_bundle(bundles[0], load_lidar=False)
    reg = register_focal_stack(bundle)
    res = build_focus_cost_volume(reg)
    assert np.isfinite(res.lens_position_map).all()
    assert np.isfinite(res.confidence_map).all()
    assert float(np.median(res.confidence_map)) > 0.3
