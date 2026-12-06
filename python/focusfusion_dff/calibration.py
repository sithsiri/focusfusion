"""Metric 1/d lensPosition -> meters calibration from paired high-confidence LiDAR."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

import cv2
import numpy as np
from sklearn.linear_model import HuberRegressor, RANSACRegressor, Ridge

from .bundle import SceneBundle, load_scene_bundle, project_lidar_to_grid
from .cost_volume import (
    CostVolumeConfig,
    CostVolumeResult,
    build_focus_cost_volume,
    compute_hires_raw_volume,
)
from .registration import RegistrationConfig, RegisteredStack, register_focal_stack


FitMethod = Literal["huber_unbiased", "ransac_unbiased"]


@dataclass(frozen=True)
class CalibrationSamplingConfig:
    min_lidar_confidence: int = 2
    min_depth_m: float = 0.25
    max_depth_m: float = 5.0
    edge_erosion_kernel: int = 5
    max_lidar_gradient_m: float = 0.08
    min_dff_confidence: float = 0.45
    boundary_u_margin: float = 1e-3
    diopter_bin_width: float = 0.10
    max_samples_per_bin: int = 1000
    ransac_residual_u: float = 0.025
    fit_method: FitMethod = "huber_unbiased"
    random_seed: int = 42


@dataclass(frozen=True)
class CalibrationLUT:
    schema_version: str
    device_model: str
    machine_id: str
    camera_position: str
    focus_operator: str
    filter_mode: str
    working_resolution: tuple[int, int]
    model_type: str  # "affine_inv_depth" or "quadratic_inv_depth"
    a: float
    b: float
    c: float
    u_min: float
    u_max: float
    min_depth_m: float
    max_depth_m: float
    min_diopter: float
    max_diopter: float
    breathing_slope: float
    breathing_intercept: float
    fit_diagnostics: dict[str, Any]
    created_at_iso8601: str

    def evaluate(self, lens_position: np.ndarray | float) -> np.ndarray:
        """Map continuous lensPosition `u` to metric depth in meters via clamped 1/d curve."""
        u = np.asarray(lens_position, dtype=np.float32)
        u_clamped = np.clip(u, np.float32(self.u_min), np.float32(self.u_max))
        inv_d = (
            np.float32(self.a) * u_clamped
            + np.float32(self.b)
            + np.float32(self.c) * u_clamped * u_clamped
        )
        inv_d = np.clip(inv_d, np.float32(self.min_diopter), np.float32(self.max_diopter))
        return (np.float32(1.0) / inv_d).astype(np.float32, copy=False)

    def oriented_working_resolution(self, width: int, height: int) -> tuple[int, int]:
        """Return `(working_width, working_height)` oriented to match `width x height`."""
        base_w, base_h = int(self.working_resolution[0]), int(self.working_resolution[1])
        if width <= 0 or height <= 0 or base_w <= 0 or base_h <= 0:
            return (base_w, base_h)
        if (height > width) != (base_h > base_w):
            return (base_h, base_w)
        return (base_w, base_h)

    def calibrated_diopter_range(self) -> tuple[float, float] | None:
        """Mirror Swift `CalibrationLUT.calibratedDiopterRange` validity and coverage."""
        if not (
            np.isfinite(self.u_min)
            and np.isfinite(self.u_max)
            and 0.0 <= self.u_min < self.u_max <= 1.0
            and np.isfinite(self.a)
            and np.isfinite(self.b)
            and np.isfinite(self.c)
        ):
            return None

        deriv_min = self.a + 2.0 * self.c * self.u_min
        deriv_max = self.a + 2.0 * self.c * self.u_max
        if not (
            np.isfinite(deriv_min)
            and np.isfinite(deriv_max)
            and abs(deriv_min) > 1e-10
            and abs(deriv_max) > 1e-10
            and (deriv_min < 0.0) == (deriv_max < 0.0)
        ):
            return None

        inv_d_min = self.a * self.u_min + self.b + self.c * self.u_min * self.u_min
        inv_d_max = self.a * self.u_max + self.b + self.c * self.u_max * self.u_max
        lo_d = max(self.min_diopter, min(inv_d_min, inv_d_max))
        hi_d = min(self.max_diopter, max(inv_d_min, inv_d_max))
        if not (np.isfinite(lo_d) and np.isfinite(hi_d) and lo_d > 0.0 and lo_d < hi_d):
            return None
        return (float(lo_d), float(hi_d))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "device_model": self.device_model,
            "machine_id": self.machine_id,
            "camera_position": self.camera_position,
            "focus_operator": self.focus_operator,
            "filter_mode": self.filter_mode,
            "working_resolution": [self.working_resolution[0], self.working_resolution[1]],
            "model_type": self.model_type,
            "coefficients": {
                "a": float(self.a),
                "b": float(self.b),
                "c": float(self.c),
            },
            "domain": {
                "u_min": float(self.u_min),
                "u_max": float(self.u_max),
                "min_depth_m": float(self.min_depth_m),
                "max_depth_m": float(self.max_depth_m),
                "min_diopter": float(self.min_diopter),
                "max_diopter": float(self.max_diopter),
            },
            "breathing_prior": {
                "slope": float(self.breathing_slope),
                "intercept": float(self.breathing_intercept),
            },
            "fit_diagnostics": self.fit_diagnostics,
            "created_at_iso8601": self.created_at_iso8601,
        }

    def save(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return dest

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CalibrationLUT":
        if str(raw.get("schema_version", "")) != "1.0":
            raise ValueError(f"Unsupported calibration LUT schema_version: {raw.get('schema_version')!r}")
        coeffs = raw["coefficients"]
        domain = raw["domain"]
        breathing = raw.get("breathing_prior", {})
        res = raw.get("working_resolution", [640, 480])
        return cls(
            schema_version=str(raw["schema_version"]),
            device_model=str(raw.get("device_model", "iPhone 13 Pro")),
            machine_id=str(raw.get("machine_id", "iPhone14,2")),
            camera_position=str(raw.get("camera_position", "back_wide")),
            focus_operator=str(raw.get("focus_operator", "modified_laplacian")),
            filter_mode=str(raw.get("filter_mode", "guided")),
            working_resolution=(int(res[0]), int(res[1])),
            model_type=str(raw.get("model_type", "affine_inv_depth")),
            a=float(coeffs["a"]),
            b=float(coeffs["b"]),
            c=float(coeffs.get("c", 0.0)),
            u_min=float(domain.get("u_min", 0.0)),
            u_max=float(domain.get("u_max", 1.0)),
            min_depth_m=float(domain.get("min_depth_m", 0.25)),
            max_depth_m=float(domain.get("max_depth_m", 5.0)),
            min_diopter=float(domain.get("min_diopter", 0.2)),
            max_diopter=float(domain.get("max_diopter", 4.0)),
            breathing_slope=float(breathing.get("slope", -0.082)),
            breathing_intercept=float(breathing.get("intercept", 1.058)),
            fit_diagnostics=dict(raw.get("fit_diagnostics", {})),
            created_at_iso8601=str(raw.get("created_at_iso8601", "")),
        )

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationLUT":
        src = Path(path)
        return cls.from_dict(json.loads(src.read_text(encoding="utf-8")))


def sample_paired_calibration_pixels(
    bundle: SceneBundle,
    registered: RegisteredStack,
    cost_volume: CostVolumeResult,
    cfg: CalibrationSamplingConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return paired (lens_position, inv_depth_diopters) after eroding LiDAR edges and filtering."""
    if bundle.lidar is None:
        raise ValueError(f"Bundle {bundle.scene_id} has no LiDAR data for calibration")

    sc = cfg or CalibrationSamplingConfig()

    # Erode validity and depth-discontinuity edges in native LiDAR pixel space first
    native_ld = bundle.lidar.depth_m
    native_lc = bundle.lidar.confidence
    native_valid = (
        (native_lc >= sc.min_lidar_confidence)
        & np.isfinite(native_ld)
        & (native_ld >= sc.min_depth_m)
        & (native_ld <= sc.max_depth_m)
    )
    native_filled = np.where(np.isfinite(native_ld), native_ld, 0.0).astype(np.float32)
    gx = cv2.Sobel(native_filled, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(native_filled, cv2.CV_32F, 0, 1, ksize=3)
    native_smooth = np.hypot(gx, gy) < np.float32(sc.max_lidar_gradient_m)
    native_safe = (native_valid & native_smooth).astype(np.uint8)
    if sc.edge_erosion_kernel >= 3:
        k_native = max(3, sc.edge_erosion_kernel // 2 * 2 + 1)
        native_safe = cv2.erode(native_safe, np.ones((k_native, k_native), dtype=np.uint8))

    # Project eroded confidence mask + depth onto working RGB grid
    from .bundle import LidarData

    eroded_lidar = LidarData(
        depth_m=bundle.lidar.depth_m,
        confidence=np.where(native_safe > 0, native_lc, 0).astype(np.uint8),
        width=bundle.lidar.width,
        height=bundle.lidar.height,
        depth_quality=bundle.lidar.depth_quality,
        depth_accuracy=bundle.lidar.depth_accuracy,
        is_filtered=bundle.lidar.is_filtered,
        timestamp_ns=bundle.lidar.timestamp_ns,
    )
    ld, lc = project_lidar_to_grid(
        eroded_lidar,
        bundle.lidar_intrinsics,
        bundle.rgb_intrinsics,
        registered.working_width,
        registered.working_height,
    )

    base_mask = (
        (lc >= sc.min_lidar_confidence)
        & np.isfinite(ld)
        & (ld >= sc.min_depth_m)
        & (ld <= sc.max_depth_m)
        & (~cost_volume.is_boundary_peak)
    )
    if registered.lens_positions.size >= 3 and sc.boundary_u_margin > 0.0:
        u_lo = float(np.min(registered.lens_positions))
        u_hi = float(np.max(registered.lens_positions))
        margin = min(float(sc.boundary_u_margin), 0.01 * max(u_hi - u_lo, 0.0))
        if margin > 0.0:
            base_mask = base_mask & (
                (cost_volume.lens_position_map > np.float32(u_lo + margin))
                & (cost_volume.lens_position_map < np.float32(u_hi - margin))
            )

    mask = base_mask & (cost_volume.confidence_map >= np.float32(sc.min_dff_confidence))

    # Relax DfF confidence slightly only if strict threshold yielded very few samples,
    # keeping a >= 0.25 floor so flat-wall noise does not flood calibration.
    if int(np.sum(mask)) < 200:
        fallback_conf = min(float(sc.min_dff_confidence), 0.25)
        mask = base_mask & (cost_volume.confidence_map >= np.float32(fallback_conf))

    u_vals = cost_volume.lens_position_map[mask].astype(np.float64)
    inv_d = (1.0 / ld[mask]).astype(np.float64)
    return u_vals, inv_d


def filter_calibration_outliers(
    u: np.ndarray,
    inv_d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reject extreme flat-wall / boundary-peak outliers via an initial Huber forward fit."""
    if u.size < 20:
        return u, inv_d
    huber_init = HuberRegressor().fit(inv_d[:, None], u)
    alpha = float(huber_init.coef_[0])
    beta = float(huber_init.intercept_)
    if abs(alpha) < 1e-6 or alpha >= 0.0:
        return u, inv_d

    res_u = np.abs(u - (alpha * inv_d + beta))
    mad_u = float(np.median(res_u)) * 1.4826
    a_init = 1.0 / alpha
    b_init = -beta / alpha
    res_d = np.abs(inv_d - (a_init * u + b_init))
    mad_d = float(np.median(res_d)) * 1.4826

    inliers = (res_u <= max(0.05, 4.0 * mad_u)) & (res_d <= max(0.60, 4.0 * mad_d))
    if int(np.sum(inliers)) >= max(20, int(0.5 * u.size)):
        return u[inliers], inv_d[inliers]
    return u, inv_d


def is_valid_monotonic_quadratic(
    a: float,
    b: float,
    c: float,
    *,
    u_min: float = 0.0,
    u_max: float = 1.0,
    min_diopter: float = 0.2,
    max_diopter: float = 4.0,
) -> bool:
    """Return True iff `a*u + b + c*u^2` is strictly decreasing across `[u_min, u_max]` with valid diopter range."""
    if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c)):
        return False
    if not (np.isfinite(u_min) and np.isfinite(u_max) and 0.0 <= u_min < u_max <= 1.0):
        return False
    deriv_min = a + 2.0 * c * u_min
    deriv_max = a + 2.0 * c * u_max
    if not (deriv_min < -1e-10 and deriv_max < -1e-10):
        return False
    inv_d_min = a * u_min + b + c * u_min * u_min
    inv_d_max = a * u_max + b + c * u_max * u_max
    lo_d = max(min_diopter, min(inv_d_min, inv_d_max))
    hi_d = min(max_diopter, max(inv_d_min, inv_d_max))
    return bool(np.isfinite(lo_d) and np.isfinite(hi_d) and lo_d > 0.0 and lo_d < hi_d)


def _balance_samples_by_diopter(
    u_all: np.ndarray,
    v_all: np.ndarray,
    *,
    bin_width: float,
    max_per_bin: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if u_all.size == 0:
        return u_all, v_all
    rng = np.random.default_rng(seed)
    bins = np.floor(v_all / max(bin_width, 1e-3)).astype(np.int64)
    u_parts, v_parts = [], []
    for bin_id in np.unique(bins):
        idx = np.where(bins == bin_id)[0]
        if idx.size > max_per_bin:
            idx = rng.choice(idx, size=max_per_bin, replace=False)
        u_parts.append(u_all[idx])
        v_parts.append(v_all[idx])
    return np.concatenate(u_parts), np.concatenate(v_parts)


def compute_fit_metrics(
    u: np.ndarray,
    inv_d_true: np.ndarray,
    a: float,
    b: float,
    c: float = 0.0,
    min_diopter: float = 0.2,
    max_diopter: float = 4.0,
) -> dict[str, float]:
    """Compute diopter and meter fit diagnostics (R^2, RMSE_D, RMSE_m, AbsRel)."""
    inv_d_pred_raw = a * u + b + c * u * u
    ss_res = float(np.sum((inv_d_true - inv_d_pred_raw) ** 2))
    ss_tot = float(np.sum((inv_d_true - np.mean(inv_d_true)) ** 2))
    r2_diopter = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    rmse_diopter = float(np.sqrt(np.mean((inv_d_true - inv_d_pred_raw) ** 2)))

    inv_d_clamped = np.clip(inv_d_pred_raw, min_diopter, max_diopter)
    d_pred = 1.0 / inv_d_clamped
    d_true = 1.0 / inv_d_true
    rmse_meters = float(np.sqrt(np.mean((d_pred - d_true) ** 2)))
    abs_rel = float(np.mean(np.abs(d_pred - d_true) / d_true))
    return {
        "r2_diopter": float(r2_diopter),
        "rmse_diopter": rmse_diopter,
        "rmse_meters": rmse_meters,
        "abs_rel": abs_rel,
    }


def fit_calibration_lut(
    bundles: Sequence[SceneBundle | str | Path],
    *,
    reg_config: RegistrationConfig | None = None,
    cv_config: CostVolumeConfig | None = None,
    sample_config: CalibrationSamplingConfig | None = None,
    use_quadratic_if_better: bool = True,
    focus_scale: int = 2,
) -> CalibrationLUT:
    """Fit a robust 1/d calibration curve across one or more Scene Bundle v1 captures."""
    if not bundles:
        raise ValueError("At least one Scene Bundle is required for calibration")

    rc = reg_config or RegistrationConfig()
    cc = cv_config or CostVolumeConfig()
    sc = sample_config or CalibrationSamplingConfig()

    loaded_bundles: list[SceneBundle] = [
        b if isinstance(b, SceneBundle) else load_scene_bundle(b, load_lidar=True)
        for b in bundles
    ]

    u_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    breathing_slopes: list[float] = []
    breathing_intercepts: list[float] = []
    scene_ids: list[str] = []

    for bundle in loaded_bundles:
        bundle_rc = rc.oriented_for(bundle.rgb_width, bundle.rgb_height)
        reg = register_focal_stack(bundle, bundle_rc)
        raw_vol = compute_hires_raw_volume(bundle, reg, cc, focus_scale=focus_scale)
        cv_res = build_focus_cost_volume(reg, cc, raw_volume=raw_vol)
        u_s, v_s = sample_paired_calibration_pixels(bundle, reg, cv_res, sc)
        if u_s.size > 0:
            u_list.append(u_s)
            v_list.append(v_s)
        breathing_slopes.append(reg.breathing_model[0])
        breathing_intercepts.append(reg.breathing_model[1])
        scene_ids.append(bundle.scene_id)

    if not u_list:
        raise ValueError("No valid paired LiDAR + DfF samples collected across calibration bundles")

    u_all = np.concatenate(u_list)
    v_all = np.concatenate(v_list)
    u_bal, v_bal = _balance_samples_by_diopter(
        u_all,
        v_all,
        bin_width=sc.diopter_bin_width,
        max_per_bin=sc.max_samples_per_bin,
        seed=sc.random_seed,
    )
    u_fit, v_fit = filter_calibration_outliers(u_bal, v_bal)

    # Fit forward model u = alpha * (1/d) + beta so noisy DfF peaks on u don't attenuate slope
    v_col = v_fit[:, None]
    huber_fwd = HuberRegressor().fit(v_col, u_fit)
    huber_alpha = float(huber_fwd.coef_[0])
    huber_beta = float(huber_fwd.intercept_)

    ransac_fwd = RANSACRegressor(
        residual_threshold=sc.ransac_residual_u,
        random_state=sc.random_seed,
    ).fit(v_col, u_fit)
    ransac_alpha = float(ransac_fwd.estimator_.coef_[0])
    ransac_beta = float(ransac_fwd.estimator_.intercept_)

    def _invert_affine(alpha: float, beta: float) -> tuple[float, float]:
        if abs(alpha) < 1e-6:
            raise ValueError(f"Degenerate calibration slope alpha={alpha}")
        a_inv = 1.0 / alpha
        b_inv = -beta / alpha
        return a_inv, b_inv

    a_huber, b_huber = _invert_affine(huber_alpha, huber_beta)
    a_ransac, b_ransac = _invert_affine(ransac_alpha, ransac_beta)

    min_diopter = 1.0 / sc.max_depth_m
    max_diopter = 1.0 / sc.min_depth_m

    huber_metrics = compute_fit_metrics(
        u_fit, v_fit, a_huber, b_huber, 0.0, min_diopter, max_diopter
    )
    ransac_metrics = compute_fit_metrics(
        u_fit, v_fit, a_ransac, b_ransac, 0.0, min_diopter, max_diopter
    )

    # Physical constraint: higher lensPosition corresponds to farther focus -> smaller 1/d (a < 0)
    if sc.fit_method == "ransac_unbiased" and a_ransac < 0:
        chosen_method = "ransac_unbiased"
        a_sel, b_sel, c_sel = a_ransac, b_ransac, 0.0
        sel_metrics = ransac_metrics
    else:
        chosen_method = "huber_unbiased"
        a_sel, b_sel, c_sel = a_huber, b_huber, 0.0
        sel_metrics = huber_metrics

    # Optional regularized quadratic comparison on 1/d vs u (only adopted if requested and physically monotonic)
    quad_X = np.column_stack([u_fit, u_fit * u_fit])

    def _fit_quad(reg_alpha: float) -> tuple[float, float, float, dict[str, float], str]:
        try:
            q_reg = HuberRegressor(alpha=reg_alpha, max_iter=1000).fit(quad_X, v_fit)
            q_name = "huber_quadratic"
        except Exception:
            q_reg = Ridge(alpha=reg_alpha).fit(quad_X, v_fit)
            q_name = "ridge_quadratic"
        ca = float(q_reg.coef_[0])
        cc_coef = float(q_reg.coef_[1])
        cb = float(q_reg.intercept_)
        qm = compute_fit_metrics(u_fit, v_fit, ca, cb, cc_coef, min_diopter, max_diopter)
        return ca, cb, cc_coef, qm, q_name

    qa, qb, qc, quad_metrics, quad_name = _fit_quad(1e-2)
    quad_valid = is_valid_monotonic_quadratic(
        qa, qb, qc, u_min=0.0, u_max=1.0, min_diopter=min_diopter, max_diopter=max_diopter
    )

    model_type = "affine_inv_depth"
    if use_quadratic_if_better:
        for reg_alpha in (1e-2, 5e-2, 2e-1, 1.0):
            ca, cb, cc_coef, qm, q_name = (
                (qa, qb, qc, quad_metrics, quad_name) if reg_alpha == 1e-2 else _fit_quad(reg_alpha)
            )
            if (
                qm["rmse_diopter"] < sel_metrics["rmse_diopter"] * 0.90
                and is_valid_monotonic_quadratic(
                    ca, cb, cc_coef, u_min=0.0, u_max=1.0, min_diopter=min_diopter, max_diopter=max_diopter
                )
            ):
                model_type = "quadratic_inv_depth"
                a_sel, b_sel, c_sel = ca, cb, cc_coef
                sel_metrics = qm
                chosen_method = q_name
                qa, qb, qc, quad_metrics = ca, cb, cc_coef, qm
                quad_valid = True
                break

    ref_bundle = loaded_bundles[0]
    diagnostics: dict[str, Any] = {
        "method": chosen_method,
        "sample_count_raw": int(u_all.size),
        "sample_count_balanced": int(u_bal.size),
        "sample_count_filtered": int(u_fit.size),
        "scenes_used": scene_ids,
        "r2_diopter": sel_metrics["r2_diopter"],
        "rmse_diopter": sel_metrics["rmse_diopter"],
        "rmse_meters": sel_metrics["rmse_meters"],
        "abs_rel": sel_metrics["abs_rel"],
        "quadratic_monotonic_full_domain": bool(quad_valid),
        "huber_affine": {"a": a_huber, "b": b_huber, **huber_metrics},
        "ransac_affine": {"a": a_ransac, "b": b_ransac, **ransac_metrics},
        "quadratic_comparison": {"a": qa, "b": qb, "c": qc, **quad_metrics},
    }

    return CalibrationLUT(
        schema_version="1.0",
        device_model=ref_bundle.device_model,
        machine_id=ref_bundle.machine_id,
        camera_position="back_wide",
        focus_operator=cc.focus_operator,
        filter_mode=cc.filter_mode,
        working_resolution=(rc.working_width, rc.working_height),
        model_type=model_type,
        a=a_sel,
        b=b_sel,
        c=c_sel,
        u_min=0.0,
        u_max=1.0,
        min_depth_m=sc.min_depth_m,
        max_depth_m=sc.max_depth_m,
        min_diopter=min_diopter,
        max_diopter=max_diopter,
        breathing_slope=float(np.median(breathing_slopes)),
        breathing_intercept=float(np.median(breathing_intercepts)),
        fit_diagnostics=diagnostics,
        created_at_iso8601=datetime.now(timezone.utc).isoformat(),
    )
