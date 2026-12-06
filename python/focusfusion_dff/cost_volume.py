"""3D focus cost-volume construction, edge-aware filtering, and sub-frame peak estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from .bundle import SceneBundle, rgb_to_luma
from .registration import RegisteredStack


FocusOperator = Literal["modified_laplacian", "tenengrad"]
FilterMode = Literal["guided", "joint_bilateral", "none"]


@dataclass(frozen=True)
class CostVolumeConfig:
    focus_operator: FocusOperator = "modified_laplacian"
    laplacian_step: int = 1
    filter_mode: FilterMode = "guided"
    guided_radius: int = 16
    guided_eps: float = 2e-4
    bilateral_radius: int = 9
    bilateral_sigma_space: float = 6.0
    bilateral_sigma_color: float = 0.08
    noise_floor: float = 4e-3
    boundary_confidence_scale: float = 0.25
    refine_lens_with_confidence: bool = True
    refinement_radius: int = 40
    refinement_min_weight: float = 1e-4


@dataclass(frozen=True)
class CostVolumeResult:
    raw_volume: np.ndarray  # (N, H, W) float32
    filtered_volume: np.ndarray  # (N, H, W) float32
    peak_indices: np.ndarray  # (H, W) int32
    continuous_indices: np.ndarray  # (H, W) float32
    lens_position_map: np.ndarray  # (H, W) float32
    confidence_map: np.ndarray  # (H, W) float32 in [0, 1]
    is_boundary_peak: np.ndarray  # (H, W) bool


def compute_focus_slice(
    luma: np.ndarray,
    *,
    operator: FocusOperator = "modified_laplacian",
    laplacian_step: int = 1,
) -> np.ndarray:
    """Compute per-pixel spatial focus measure for a single (H, W) float32 luminance image."""
    img = np.asarray(luma, dtype=np.float32)
    if operator == "modified_laplacian":
        s = max(1, int(laplacian_step))
        padded = np.pad(img, ((s, s), (s, s)), mode="edge")
        center = padded[s:-s, s:-s]
        dxx = np.abs(2.0 * center - padded[s:-s, : -2 * s] - padded[s:-s, 2 * s :])
        dyy = np.abs(2.0 * center - padded[: -2 * s, s:-s] - padded[2 * s :, s:-s])
        return (dxx + dyy).astype(np.float32, copy=False)

    if operator == "tenengrad":
        # Normalized 3x3 Sobel so values stay well-scaled for float16 Metal textures
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3, scale=0.25)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3, scale=0.25)
        return (gx * gx + gy * gy).astype(np.float32, copy=False)

    raise ValueError(f"Unsupported focus operator: {operator!r}")


def guided_filter_gray(
    guide: np.ndarray,
    src: np.ndarray,
    *,
    radius: int = 14,
    eps: float = 1e-3,
    _precomputed_guide: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Fast O(1) grayscale guided filter matching separable box-filter Metal shader."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    g = guide.astype(np.float32, copy=False)
    p = src.astype(np.float32, copy=False)

    if _precomputed_guide is None:
        mean_g = cv2.boxFilter(g, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
        mean_gg = cv2.boxFilter(g * g, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
        var_g = np.maximum(mean_gg - mean_g * mean_g, 0.0)
    else:
        mean_g, var_g = _precomputed_guide

    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    mean_gp = cv2.boxFilter(g * p, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    cov_gp = mean_gp - mean_g * mean_p

    a = cov_gp / (var_g + np.float32(eps))
    b = mean_p - a * mean_g

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    q = mean_a * g + mean_b
    return np.maximum(q, np.float32(0.0)).astype(np.float32, copy=False)


def joint_bilateral_filter_gray(
    guide: np.ndarray,
    src: np.ndarray,
    *,
    radius: int = 9,
    sigma_space: float = 6.0,
    sigma_color: float = 0.08,
) -> np.ndarray:
    """Edge-aware joint bilateral filter guided by `guide` luminance."""
    g = guide.astype(np.float32, copy=False)
    p = src.astype(np.float32, copy=False)
    h, w = g.shape
    g_pad = np.pad(g, ((radius, radius), (radius, radius)), mode="reflect")
    p_pad = np.pad(p, ((radius, radius), (radius, radius)), mode="reflect")

    inv_2_ss = np.float32(-0.5 / max(sigma_space * sigma_space, 1e-6))
    inv_2_sc = np.float32(-0.5 / max(sigma_color * sigma_color, 1e-6))

    accum = np.zeros((h, w), dtype=np.float32)
    w_sum = np.zeros((h, w), dtype=np.float32)

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            spatial_w = np.exp(np.float32((dx * dx + dy * dy)) * inv_2_ss)
            y0 = radius + dy
            x0 = radius + dx
            g_nb = g_pad[y0 : y0 + h, x0 : x0 + w]
            p_nb = p_pad[y0 : y0 + h, x0 : x0 + w]
            dg = g_nb - g
            weight = spatial_w * np.exp(dg * dg * inv_2_sc)
            accum += weight * p_nb
            w_sum += weight

    return np.maximum(accum / np.maximum(w_sum, np.float32(1e-8)), np.float32(0.0)).astype(
        np.float32, copy=False
    )


def compute_hires_raw_volume(
    bundle: SceneBundle,
    registered: RegisteredStack,
    config: CostVolumeConfig | None = None,
    *,
    focus_scale: int = 2,
) -> np.ndarray | None:
    """Compute raw focus volume at `focus_scale`x working resolution and INTER_AREA downsample.

    Returns `None` when `focus_scale <= 1`, input RGB resolution is below
    `focus_scale * working_resolution`, or per-frame registration warps are unavailable.
    """
    scale = int(focus_scale)
    if scale <= 1:
        return None
    w, h = registered.working_width, registered.working_height
    hi_w, hi_h = w * scale, h * scale
    if bundle.rgb_width < hi_w or bundle.rgb_height < hi_h:
        return None
    n_slices = len(bundle.frames)
    if len(registered.frame_results) != n_slices:
        return None

    cfg = config or CostVolumeConfig()
    s_f = float(scale)
    raw_volume = np.empty((n_slices, h, w), dtype=np.float32)

    for k, (frame, fres) in enumerate(zip(bundle.frames, registered.frame_results)):
        src_hi = cv2.resize(
            rgb_to_luma(frame.image_rgb),
            (hi_w, hi_h),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32, copy=False)

        warp_hi = fres.warp_matrix.astype(np.float32, copy=True)
        m00, m01, m02 = float(warp_hi[0, 0]), float(warp_hi[0, 1]), float(warp_hi[0, 2])
        m10, m11, m12 = float(warp_hi[1, 0]), float(warp_hi[1, 1]), float(warp_hi[1, 2])
        warp_hi[0, 2] = np.float32(s_f * m02 + 0.5 * (s_f - 1.0) * (1.0 - m00 - m01))
        warp_hi[1, 2] = np.float32(s_f * m12 + 0.5 * (s_f - 1.0) * (1.0 - m10 - m11))

        aligned_hi = cv2.warpAffine(
            src_hi,
            warp_hi,
            (hi_w, hi_h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32, copy=False)
        focus_hi = compute_focus_slice(
            aligned_hi,
            operator=cfg.focus_operator,
            laplacian_step=cfg.laplacian_step,
        )
        raw_volume[k] = cv2.resize(
            focus_hi,
            (w, h),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32, copy=False)

    return raw_volume


def _refine_lens_pass(
    guide: np.ndarray,
    lens_map: np.ndarray,
    weights: np.ndarray,
    *,
    radius: int,
    eps: float,
    u_min: float,
    u_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one confidence-weighted guided normalization pass on `lens_map`."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_g = cv2.boxFilter(guide, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    mean_gg = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    var_g = np.maximum(mean_gg - mean_g * mean_g, 0.0)
    precomp = (mean_g, var_g)
    num = guided_filter_gray(
        guide,
        weights * lens_map,
        radius=radius,
        eps=eps,
        _precomputed_guide=precomp,
    )
    den = guided_filter_gray(
        guide,
        weights,
        radius=radius,
        eps=eps,
        _precomputed_guide=precomp,
    )
    refined = np.clip(num / np.maximum(den, np.float32(1e-5)), u_min, u_max).astype(np.float32)
    return refined, den


def build_focus_cost_volume(
    registered: RegisteredStack,
    config: CostVolumeConfig | None = None,
    *,
    raw_volume: np.ndarray | None = None,
) -> CostVolumeResult:
    """Construct, edge-aware filter, and sub-frame interpolate a 3D focus cost volume."""
    cfg = config or CostVolumeConfig()
    aligned = registered.aligned_luma
    n_slices, height, width = aligned.shape
    if n_slices < 3:
        raise ValueError(f"Need at least 3 slices for quadratic interpolation, got {n_slices}")

    if raw_volume is None:
        raw_vol = np.empty((n_slices, height, width), dtype=np.float32)
        for k in range(n_slices):
            raw_vol[k] = compute_focus_slice(
                aligned[k],
                operator=cfg.focus_operator,
                laplacian_step=cfg.laplacian_step,
            )
    else:
        raw_vol = np.asarray(raw_volume, dtype=np.float32)
        if raw_vol.shape != (n_slices, height, width):
            raise ValueError(
                f"raw_volume shape {raw_vol.shape} does not match expected {(n_slices, height, width)}"
            )

    guide = registered.reference_luma.astype(np.float32, copy=False)
    filtered_volume = np.empty_like(raw_vol)

    if cfg.filter_mode == "guided":
        ksize = (2 * cfg.guided_radius + 1, 2 * cfg.guided_radius + 1)
        mean_g = cv2.boxFilter(guide, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
        mean_gg = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
        var_g = np.maximum(mean_gg - mean_g * mean_g, 0.0)
        precomp = (mean_g, var_g)
        for k in range(n_slices):
            filtered_volume[k] = guided_filter_gray(
                guide,
                raw_vol[k],
                radius=cfg.guided_radius,
                eps=cfg.guided_eps,
                _precomputed_guide=precomp,
            )
    elif cfg.filter_mode == "joint_bilateral":
        for k in range(n_slices):
            filtered_volume[k] = joint_bilateral_filter_gray(
                guide,
                raw_vol[k],
                radius=cfg.bilateral_radius,
                sigma_space=cfg.bilateral_sigma_space,
                sigma_color=cfg.bilateral_sigma_color,
            )
    elif cfg.filter_mode == "none":
        filtered_volume[:] = raw_vol
    else:
        raise ValueError(f"Unsupported filter_mode: {cfg.filter_mode!r}")

    # Winner-Take-All + 3-point quadratic sub-frame peak interpolation
    peak_idx = np.argmax(filtered_volume, axis=0).astype(np.int32)
    is_boundary = (peak_idx == 0) | (peak_idx == n_slices - 1)

    yy, xx = np.mgrid[0:height, 0:width]
    k_safe = np.clip(peak_idx, 1, n_slices - 2)
    y_m = filtered_volume[k_safe - 1, yy, xx]
    y_0 = filtered_volume[peak_idx, yy, xx]
    y_0_safe = filtered_volume[k_safe, yy, xx]
    y_p = filtered_volume[k_safe + 1, yy, xx]

    denom = y_m - np.float32(2.0) * y_0_safe + y_p
    valid_parabola = (~is_boundary) & (denom < np.float32(-1e-12))
    delta = np.zeros((height, width), dtype=np.float32)
    delta[valid_parabola] = np.clip(
        np.float32(0.5) * (y_m[valid_parabola] - y_p[valid_parabola]) / denom[valid_parabola],
        np.float32(-0.5),
        np.float32(0.5),
    )

    continuous_idx = peak_idx.astype(np.float32) + delta
    continuous_idx = np.clip(continuous_idx, np.float32(0.0), np.float32(n_slices - 1))

    lens_arr = np.asarray(registered.lens_positions, dtype=np.float32)
    idx_grid = np.arange(n_slices, dtype=np.float32)
    lens_position_map = np.interp(continuous_idx.ravel(), idx_grid, lens_arr).reshape(height, width).astype(
        np.float32
    )

    # Peak sharpness confidence: unimodal contrast over stack median * magnitude above noise floor
    med_val = np.median(filtered_volume, axis=0)
    contrast_ratio = np.clip((y_0 - med_val) / (y_0 + med_val + np.float32(1e-6)), 0.0, 1.0)
    mag_term = y_0 / (y_0 + np.float32(cfg.noise_floor))
    boundary_scale = np.where(is_boundary, np.float32(cfg.boundary_confidence_scale), np.float32(1.0))
    confidence_map = np.clip(contrast_ratio * mag_term * boundary_scale, 0.0, 1.0).astype(np.float32)

    if cfg.refine_lens_with_confidence and cfg.filter_mode != "none":
        weights = np.maximum(confidence_map**3, np.float32(cfg.refinement_min_weight))
        u_min = float(np.min(lens_arr))
        u_max = float(np.max(lens_arr))
        if cfg.refinement_radius >= 24:
            pass1_radius = max(8, cfg.refinement_radius // 2)
            lens_position_map, den1 = _refine_lens_pass(
                guide,
                lens_position_map,
                weights,
                radius=pass1_radius,
                eps=cfg.guided_eps,
                u_min=u_min,
                u_max=u_max,
            )
            weights2 = np.maximum(
                weights,
                np.clip(den1, np.float32(cfg.refinement_min_weight), np.float32(1.0)),
            )
            lens_position_map, _ = _refine_lens_pass(
                guide,
                lens_position_map,
                weights2,
                radius=cfg.refinement_radius,
                eps=cfg.guided_eps,
                u_min=u_min,
                u_max=u_max,
            )
        else:
            lens_position_map, _ = _refine_lens_pass(
                guide,
                lens_position_map,
                weights,
                radius=cfg.refinement_radius,
                eps=cfg.guided_eps,
                u_min=u_min,
                u_max=u_max,
            )

    return CostVolumeResult(
        raw_volume=raw_vol,
        filtered_volume=filtered_volume,
        peak_indices=peak_idx,
        continuous_indices=continuous_idx,
        lens_position_map=lens_position_map,
        confidence_map=confidence_map,
        is_boundary_peak=is_boundary,
    )
