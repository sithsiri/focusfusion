"""Unit tests for depth adapters and atomic mono_fm_depth.bin exporter (Tasks 2.1, 2.2, 3.1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from focusfusion_eval.adapters import (
    AdapterUnavailableError,
    ClassicalDfFAdapter,
    MetricMonoFMAdapter,
    NeuralDfFAdapter,
    RelativeMonoFMAdapter,
)
from focusfusion_eval.bundle_loader import load_and_validate_scene
from focusfusion_eval.exporter import export_mono_fm_depth, validate_mono_fm_depth_bin
from tests.test_eval_bundle_loader import make_trackb_bundle


def test_classical_and_neural_dff_adapters_with_torchscript_mock(tmp_path: Path) -> None:
    bdir = make_trackb_bundle(tmp_path, rgb_size=(80, 60), lidar_size=(20, 15))
    scene = load_and_validate_scene(bdir)

    classical = ClassicalDfFAdapter()
    c_preds = classical.predict(scene)
    assert len(c_preds) == 1
    assert c_preds[0].depth_m.shape == (60, 80)
    assert c_preds[0].depth_m.dtype == np.float32
    assert c_preds[0].is_oracle_aligned is False

    # Build and save a real TorchScript neural DfF mock checkpoint
    class MockNeuralDfF(torch.nn.Module):
        def forward(self, stack: torch.Tensor, focus_dists: torch.Tensor) -> torch.Tensor:
            # Return spatial mean depth weighted by focus_dists shape (B, H, W)
            b, _n, _c, h, w = stack.shape
            mean_d = focus_dists.mean(dim=1, keepdim=True).unsqueeze(-1)
            return mean_d.expand(b, h, w)

    ckpt_path = tmp_path / "mock_dfv.pt"
    scripted = torch.jit.script(MockNeuralDfF())
    scripted.save(str(ckpt_path))

    neural = NeuralDfFAdapter(
        backend="dfv",
        checkpoint_path=ckpt_path,
        device="cpu",
        input_size=(30, 40),
        align_stack=True,
    )
    n_preds = neural.predict(scene)
    assert len(n_preds) == 1
    pred = n_preds[0]
    assert pred.depth_m.shape == (60, 80)
    assert pred.depth_m.dtype == np.float32
    assert np.all(np.isfinite(pred.depth_m))
    assert float(pred.depth_m.min()) > 0.0
    assert pred.is_oracle_aligned is False

    # Missing checkpoint raises AdapterUnavailableError
    bad_neural = NeuralDfFAdapter(backend="dfv", checkpoint_path=tmp_path / "does_not_exist.pt")
    with pytest.raises(AdapterUnavailableError):
        bad_neural.predict(scene)


def test_relative_mono_fm_exact_scale_and_affine_recovery(tmp_path: Path) -> None:
    bdir = make_trackb_bundle(
        tmp_path, rgb_size=(80, 60), lidar_size=(80, 60), near_depth_m=0.80, far_depth_m=2.40
    )
    scene = load_and_validate_scene(bdir)
    gt = scene.lidar_projected_depth_m

    # Case 1: Pure multiplicative scale on depth -> disparity = 1 / (gt / 2.5)
    scale_only = RelativeMonoFMAdapter(
        variant="small",
        alignment_modes=("median_scaled", "affine_aligned"),
        predictor_callable=lambda _rgb: (2.5 / gt).astype(np.float32),
    )
    preds_scale = {p.method: p for p in scale_only.predict(scene)}
    assert np.allclose(preds_scale["depth_anything_v2_small_median_scaled"].depth_m, gt, atol=1e-4)
    assert np.allclose(preds_scale["depth_anything_v2_small_affine_aligned"].depth_m, gt, atol=1e-4)
    assert preds_scale["depth_anything_v2_small_median_scaled"].is_oracle_aligned is True
    assert preds_scale["depth_anything_v2_small_affine_aligned"].is_oracle_aligned is True

    # Case 2: Affine transform depth_gt = 1.75 * d_rel + 0.35 -> d_rel = (gt - 0.35) / 1.75
    d_rel_true = (gt - 0.35) / 1.75
    affine_only = RelativeMonoFMAdapter(
        variant="large",
        alignment_modes=("affine_aligned",),
        predictor_callable=lambda _rgb: (1.0 / d_rel_true).astype(np.float32),
    )
    preds_aff = affine_only.predict(scene)
    assert len(preds_aff) == 1
    assert preds_aff[0].method == "depth_anything_v2_large_affine_aligned"
    assert np.allclose(preds_aff[0].depth_m, gt, atol=1e-4)


def test_metric_mono_fm_uses_intrinsics_without_lidar_leakage(tmp_path: Path) -> None:
    bdir = make_trackb_bundle(tmp_path, rgb_size=(80, 60), lidar_size=(20, 15))
    scene = load_and_validate_scene(bdir)

    observed_fx: list[float] = []

    def mock_depth_pro(rgb: np.ndarray, fx_px: float) -> np.ndarray:
        observed_fx.append(fx_px)
        # Predict metric depth independent of LiDAR values
        return np.full((rgb.shape[0] // 2, rgb.shape[1] // 2), fill_value=1.50 * (fx_px / 80.0), dtype=np.float32)

    adapter = MetricMonoFMAdapter(predictor_callable=mock_depth_pro)
    preds = adapter.predict(scene)
    assert len(preds) == 1
    p = preds[0]
    assert p.method == "depth_pro"
    assert p.is_oracle_aligned is False
    assert p.depth_m.shape == (60, 80)
    assert observed_fx == [pytest.approx(80.0)]
    assert np.allclose(p.depth_m, 1.50, atol=1e-5)

    # Corrupt LiDAR in-memory and verify DepthPro output is identical (zero LiDAR leakage)
    scene_corrupt = scene
    scene_corrupt.lidar_projected_depth_m[:] = 9.99
    preds_after = adapter.predict(scene_corrupt)
    assert np.array_equal(p.depth_m, preds_after[0].depth_m)


def test_mono_fm_depth_exporter_roundtrip_and_rejection(tmp_path: Path) -> None:
    bdir = make_trackb_bundle(tmp_path, rgb_size=(80, 60), lidar_size=(20, 15))
    valid_depth = np.full((60, 80), 1.42, dtype=np.float32)

    out_path = export_mono_fm_depth(bdir, valid_depth, expected_shape=(60, 80))
    assert out_path == bdir / "mono_fm_depth.bin"
    assert out_path.stat().st_size == 80 * 60 * 4
    reloaded = validate_mono_fm_depth_bin(bdir, expected_shape=(60, 80))
    assert np.allclose(reloaded, valid_depth)

    # Reject NaN
    bad_nan = valid_depth.copy()
    bad_nan[3, 4] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        export_mono_fm_depth(bdir, bad_nan, expected_shape=(60, 80))

    # Reject shape mismatch
    with pytest.raises(ValueError, match="does not match"):
        export_mono_fm_depth(bdir, np.ones((30, 40), dtype=np.float32), expected_shape=(60, 80))

    # Reject negative/out-of-range depth
    with pytest.raises(ValueError, match="outside allowed"):
        export_mono_fm_depth(bdir, np.full((60, 80), -0.5, dtype=np.float32), expected_shape=(60, 80))

    # Reject oracle-aligned map
    with pytest.raises(ValueError, match="oracle-aligned"):
        export_mono_fm_depth(bdir, valid_depth, expected_shape=(60, 80), is_oracle_aligned=True)
