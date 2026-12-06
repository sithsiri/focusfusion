"""Focal-stack frame registration compensating for handheld tremor and focus breathing."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

from .bundle import SceneBundle, rgb_to_luma


@dataclass(frozen=True)
class RegistrationConfig:
    working_width: int = 640
    working_height: int = 480
    motion_model: str = "affine"  # "affine" or "homography"
    ecc_iterations: int = 60
    ecc_eps: float = 1e-4
    pyramid_levels: int = 2
    min_gradient_energy: float = 0.0025
    min_ecc_score: float = 0.75
    max_rotation_deg: float = 8.0
    max_anisotropy: float = 0.06
    min_scale: float = 0.85
    max_scale: float = 1.20
    max_translation_frac: float = 0.15
    default_breathing_slope: float = -0.082  # empirical iPhone 13 Pro wide ds/du

    def oriented_for(self, width: int, height: int) -> "RegistrationConfig":
        """Return a copy whose working dimensions match the portrait/landscape orientation of `width x height`."""
        if width <= 0 or height <= 0 or self.working_width <= 0 or self.working_height <= 0:
            return self
        if (height > width) != (self.working_height > self.working_width):
            return replace(
                self,
                working_width=self.working_height,
                working_height=self.working_width,
            )
        return self


@dataclass(frozen=True)
class FrameRegistrationResult:
    frame_index: int
    lens_position: float
    warp_matrix: np.ndarray  # 2x3 (or 3x3) float32 inverse map (ref -> frame)
    scale: float
    rotation_deg: float
    translation_xy: tuple[float, float]  # center-referenced (dx, dy) in working pixels
    ecc_score: float
    raw_mae: float
    registered_mae: float
    used_fallback: bool
    fallback_reason: str | None


@dataclass(frozen=True)
class RegisteredStack:
    reference_rgb: np.ndarray  # (H_w, W_w, 3) uint8
    reference_luma: np.ndarray  # (H_w, W_w) float32 [0, 1]
    aligned_luma: np.ndarray  # (N, H_w, W_w) float32 [0, 1]
    lens_positions: np.ndarray  # (N,) float64
    working_width: int
    working_height: int
    frame_results: tuple[FrameRegistrationResult, ...]
    breathing_model: tuple[float, float]  # (slope, intercept) for scale(u) = slope*u + intercept


def _center_scale_warp(scale: float, cx: float, cy: float) -> np.ndarray:
    """Return 2x3 inverse warp matrix (ref -> frame) scaling around (cx, cy)."""
    return np.array(
        [
            [scale, 0.0, (1.0 - scale) * cx],
            [0.0, scale, (1.0 - scale) * cy],
        ],
        dtype=np.float32,
    )


def _decompose_affine_2x3(warp: np.ndarray, cx: float, cy: float) -> tuple[float, float, float, tuple[float, float]]:
    """Return (scale, anisotropy, rotation_deg, center_translation_xy) for a 2x3 warp."""
    a = warp[:, :2].astype(np.float64)
    det = float(np.linalg.det(a))
    scale = float(np.sqrt(max(det, 1e-12))) if det > 0 else 0.0
    s_vals = np.linalg.svd(a, compute_uv=False)
    anisotropy = float(abs(s_vals[0] / max(s_vals[1], 1e-8) - 1.0)) if s_vals[1] > 1e-8 else 999.0
    rot_deg = float(np.degrees(np.arctan2(a[1, 0], a[0, 0])))
    center = np.array([cx, cy], dtype=np.float64)
    t_ctr = a @ center + warp[:, 2].astype(np.float64) - center
    return scale, anisotropy, rot_deg, (float(t_ctr[0]), float(t_ctr[1]))


def _is_valid_affine(
    warp: np.ndarray,
    cx: float,
    cy: float,
    width: int,
    height: int,
    config: RegistrationConfig,
) -> tuple[bool, str | None, float, float, tuple[float, float]]:
    scale, anisotropy, rot_deg, t_ctr = _decompose_affine_2x3(warp, cx, cy)
    if not np.all(np.isfinite(warp)):
        return False, "non-finite warp", scale, rot_deg, t_ctr
    if not (config.min_scale <= scale <= config.max_scale):
        return False, f"scale out of range ({scale:.3f})", scale, rot_deg, t_ctr
    if anisotropy > config.max_anisotropy:
        return False, f"excessive shear/anisotropy ({anisotropy:.3f})", scale, rot_deg, t_ctr
    if abs(rot_deg) > config.max_rotation_deg:
        return False, f"excessive rotation ({rot_deg:.2f} deg)", scale, rot_deg, t_ctr
    max_t = config.max_translation_frac * float(max(width, height))
    if abs(t_ctr[0]) > max_t or abs(t_ctr[1]) > max_t:
        return False, f"excessive translation ({t_ctr[0]:.1f}, {t_ctr[1]:.1f})", scale, rot_deg, t_ctr
    return True, None, scale, rot_deg, t_ctr


def _resize_to_working(img: np.ndarray, width: int, height: int) -> np.ndarray:
    interp = cv2.INTER_AREA if (img.shape[1] >= width and img.shape[0] >= height) else cv2.INTER_LINEAR
    return cv2.resize(img, (width, height), interpolation=interp)


def _estimate_ecc_pyramidal(
    ref_luma: np.ndarray,
    src_luma: np.ndarray,
    init_warp: np.ndarray,
    config: RegistrationConfig,
) -> tuple[float, np.ndarray]:
    """Run coarse-to-fine ECC registration returning (ecc_score, 2x3 warp)."""
    h, w = ref_luma.shape
    levels = max(1, config.pyramid_levels)
    warp = init_warp.copy().astype(np.float32)

    # Mild Gaussian smoothing helps cross-focus blur matching
    ref_pyr = [cv2.GaussianBlur(ref_luma, (0, 0), sigmaX=1.0)]
    src_pyr = [cv2.GaussianBlur(src_luma, (0, 0), sigmaX=1.0)]
    for _ in range(1, levels):
        ref_pyr.append(cv2.pyrDown(ref_pyr[-1]))
        src_pyr.append(cv2.pyrDown(src_pyr[-1]))

    # Scale translation down to coarsest level
    scale_factor = float(2 ** (levels - 1))
    warp[:, 2] /= np.float32(scale_factor)

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, config.ecc_iterations, config.ecc_eps)
    ecc_score = 0.0

    for lvl in range(levels - 1, -1, -1):
        r_lvl = ref_pyr[lvl]
        s_lvl = src_pyr[lvl]
        iters = max(20, config.ecc_iterations // (2 if lvl > 0 else 1))
        lvl_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, config.ecc_eps)
        ecc_score, warp = cv2.findTransformECC(
            r_lvl,
            s_lvl,
            warp,
            cv2.MOTION_AFFINE,
            lvl_criteria,
            None,
            3,
        )
        if lvl > 0:
            warp[:, 2] *= np.float32(2.0)

    return float(ecc_score), warp


def _fit_breathing_model(
    lens_positions: np.ndarray,
    scales: Sequence[float],
    valid_mask: Sequence[bool],
    default_slope: float,
) -> tuple[float, float]:
    """Fit linear focus-breathing scale model s(u) = slope * u + intercept."""
    valid_idx = [i for i, ok in enumerate(valid_mask) if ok]
    if len(valid_idx) >= 3:
        u = lens_positions[valid_idx]
        s = np.array([scales[i] for i in valid_idx], dtype=np.float64)
        if np.ptp(u) > 1e-3:
            slope, intercept = np.polyfit(u, s, deg=1)
            if -0.25 <= slope <= 0.10:
                return float(slope), float(intercept)
    if len(valid_idx) >= 1:
        u0 = float(np.median(lens_positions[valid_idx]))
        s0 = float(np.median([scales[i] for i in valid_idx]))
        return float(default_slope), float(s0 - default_slope * u0)
    u_mid = float(np.median(lens_positions))
    return float(default_slope), float(1.0 - default_slope * u_mid)


def register_focal_stack(
    bundle: SceneBundle,
    config: RegistrationConfig | None = None,
    *,
    breathing_model: tuple[float, float] | None = None,
) -> RegisteredStack:
    """Register all focal-stack frames to `bundle.rgb_reference` at working resolution."""
    cfg = config or RegistrationConfig()
    w, h = cfg.working_width, cfg.working_height
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5

    ref_rgb = _resize_to_working(bundle.rgb_reference, w, h)
    ref_luma = rgb_to_luma(ref_rgb)

    lens_positions = bundle.lens_positions
    n_frames = len(bundle.frames)
    src_lumas = [_resize_to_working(rgb_to_luma(f.image_rgb), w, h) for f in bundle.frames]

    # Reference gradient check for global low-texture detection
    ref_gx = cv2.Sobel(ref_luma, cv2.CV_32F, 1, 0, ksize=3)
    ref_gy = cv2.Sobel(ref_luma, cv2.CV_32F, 0, 1, ksize=3)
    ref_grad = float(np.mean(np.hypot(ref_gx, ref_gy)))

    if breathing_model is not None:
        slope, intercept = breathing_model
    else:
        # Anchor initial prior around s=1.0 at mid-upper lens position (~0.75) or median
        u_anchor = float(np.median(lens_positions))
        slope = cfg.default_breathing_slope
        intercept = 1.0 - slope * u_anchor

    raw_warps: list[np.ndarray | None] = [None] * n_frames
    raw_scores: list[float] = [0.0] * n_frames
    raw_scales: list[float] = [1.0] * n_frames
    valid_flags: list[bool] = [False] * n_frames
    reasons: list[str | None] = [None] * n_frames

    for idx, src in enumerate(src_lumas):
        u = float(lens_positions[idx])
        prior_scale = float(np.clip(slope * u + intercept, cfg.min_scale, cfg.max_scale))
        init_warp = _center_scale_warp(prior_scale, cx, cy)

        gx = cv2.Sobel(src, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(src, cv2.CV_32F, 0, 1, ksize=3)
        grad_energy = float(np.mean(np.hypot(gx, gy)))

        if grad_energy < cfg.min_gradient_energy or ref_grad < cfg.min_gradient_energy:
            reasons[idx] = f"low texture (grad={grad_energy:.5f})"
            continue

        try:
            ecc, warp = _estimate_ecc_pyramidal(ref_luma, src, init_warp, cfg)
            ok, reason, scale, _rot, _t = _is_valid_affine(warp, cx, cy, w, h, cfg)
            if not ok:
                reasons[idx] = reason
                continue
            if ecc < cfg.min_ecc_score:
                reasons[idx] = f"low ECC score ({ecc:.3f} < {cfg.min_ecc_score:.3f})"
                continue

            raw_warps[idx] = warp
            raw_scores[idx] = ecc
            raw_scales[idx] = scale
            valid_flags[idx] = True
        except cv2.error as exc:
            reasons[idx] = f"ECC failed ({exc.__class__.__name__})"

    fitted_model = breathing_model or _fit_breathing_model(
        lens_positions, raw_scales, valid_flags, cfg.default_breathing_slope
    )
    fit_slope, fit_intercept = fitted_model

    aligned_stack = np.empty((n_frames, h, w), dtype=np.float32)
    results: list[FrameRegistrationResult] = []

    for idx, src in enumerate(src_lumas):
        u = float(lens_positions[idx])
        raw_mae = float(np.mean(np.abs(ref_luma - src)))

        if valid_flags[idx] and raw_warps[idx] is not None:
            warp = raw_warps[idx]
            used_fallback = False
            fallback_reason = None
            ecc_score = raw_scores[idx]
        else:
            fallback_scale = float(np.clip(fit_slope * u + fit_intercept, cfg.min_scale, cfg.max_scale))
            warp = _center_scale_warp(fallback_scale, cx, cy)
            used_fallback = True
            fallback_reason = reasons[idx] or "fallback to scale prior"
            ecc_score = 0.0

        aligned = cv2.warpAffine(
            src,
            warp,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32, copy=False)

        reg_mae = float(np.mean(np.abs(ref_luma - aligned)))

        # If a non-fallback warp actually worsened photometric MAE substantially, revert to scale prior
        if not used_fallback and reg_mae > raw_mae * 1.15 and reg_mae > 0.025:
            bad_mae = reg_mae
            fallback_scale = float(np.clip(fit_slope * u + fit_intercept, cfg.min_scale, cfg.max_scale))
            warp = _center_scale_warp(fallback_scale, cx, cy)
            aligned = cv2.warpAffine(
                src,
                warp,
                (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32, copy=False)
            reg_mae = float(np.mean(np.abs(ref_luma - aligned)))
            used_fallback = True
            fallback_reason = f"residual worsened (reg_mae={bad_mae:.4f})"

        aligned_stack[idx] = aligned
        scale, _aniso, rot_deg, t_ctr = _decompose_affine_2x3(warp, cx, cy)
        results.append(
            FrameRegistrationResult(
                frame_index=bundle.frames[idx].frame_index,
                lens_position=u,
                warp_matrix=warp,
                scale=scale,
                rotation_deg=rot_deg,
                translation_xy=t_ctr,
                ecc_score=ecc_score,
                raw_mae=raw_mae,
                registered_mae=reg_mae,
                used_fallback=used_fallback,
                fallback_reason=fallback_reason,
            )
        )

    return RegisteredStack(
        reference_rgb=ref_rgb,
        reference_luma=ref_luma,
        aligned_luma=aligned_stack,
        lens_positions=lens_positions,
        working_width=w,
        working_height=h,
        frame_results=tuple(results),
        breathing_model=fitted_model,
    )


def save_registration_diagnostics(
    bundle: SceneBundle,
    registered: RegisteredStack,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Save an aligned vs. unaligned overlay image and animated sweep GIF for visual inspection."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    w, h = registered.working_width, registered.working_height
    ref = registered.reference_luma

    # Pick frame with sharpest/closest scale ~1.0 and far-offset frame (index 0) for residual strip
    idx_near = 0
    idx_mid = len(registered.frame_results) // 2

    def _overlay(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # Red = ref, Cyan = frame -> aligned features appear grayscale, misaligned edges show red/cyan fringes
        rgb = np.stack([a, b, b], axis=-1)
        return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

    raw_0 = _resize_to_working(rgb_to_luma(bundle.frames[idx_near].image_rgb), w, h)
    reg_0 = registered.aligned_luma[idx_near]
    raw_m = _resize_to_working(rgb_to_luma(bundle.frames[idx_mid].image_rgb), w, h)
    reg_m = registered.aligned_luma[idx_mid]

    top = np.concatenate([_overlay(ref, raw_0), _overlay(ref, reg_0)], axis=1)
    bot = np.concatenate([_overlay(ref, raw_m), _overlay(ref, reg_m)], axis=1)
    grid = np.concatenate([top, bot], axis=0)

    overlay_path = out / f"{bundle.scene_id}_reg_overlay.png"
    cv2.imwrite(str(overlay_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    gif_frames: list[Image.Image] = []
    for idx in range(registered.aligned_luma.shape[0]):
        raw_i = _resize_to_working(rgb_to_luma(bundle.frames[idx].image_rgb), w, h)
        reg_i = registered.aligned_luma[idx]
        pair = np.concatenate([_overlay(ref, raw_i), _overlay(ref, reg_i)], axis=1)
        gif_frames.append(Image.fromarray(pair))

    gif_path = out / f"{bundle.scene_id}_reg_sweep.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=220,
        loop=0,
    )
    return overlay_path, gif_path
