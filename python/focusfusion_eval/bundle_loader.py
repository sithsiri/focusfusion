"""Scene Bundle v1 validation, LiDAR projection, stratified masks, and failure-mode tagging."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from focusfusion_dff.bundle import (
    CameraIntrinsics,
    SceneBundle,
    load_scene_bundle,
    project_lidar_to_grid,
    read_depth_bin,
    rgb_to_luma,
)


@dataclass
class BundleValidationError(Exception):
    """Structured error emitted when a Scene Bundle v1 directory fails validation."""

    scene_id: str
    bundle_dir: Path
    errors: tuple[str, ...]

    def __post_init__(self) -> None:
        super().__init__(str(self))

    def __str__(self) -> str:
        joined = "; ".join(self.errors)
        return f"Validation failed for {self.scene_id} ({self.bundle_dir}): {joined}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "bundle_dir": str(self.bundle_dir),
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class StratifiedMasks:
    """Boolean validity masks on the canonical (H_rgb, W_rgb) reference grid."""

    conf_ge1: np.ndarray
    conf_eq2: np.ndarray
    near_lt_0_5_conf_ge1: np.ndarray
    near_lt_0_5_conf_eq2: np.ndarray
    mid_0_5_to_3_0_conf_ge1: np.ndarray
    mid_0_5_to_3_0_conf_eq2: np.ndarray
    counts: dict[str, int]
    sparse_near_coverage: bool

    def by_name(self) -> dict[str, np.ndarray]:
        return {
            "conf_ge1_all": self.conf_ge1,
            "conf_eq2_all": self.conf_eq2,
            "conf_ge1_near_lt_0_5m": self.near_lt_0_5_conf_ge1,
            "conf_eq2_near_lt_0_5m": self.near_lt_0_5_conf_eq2,
            "conf_ge1_mid_0_5_3_0m": self.mid_0_5_to_3_0_conf_ge1,
            "conf_eq2_mid_0_5_3_0m": self.mid_0_5_to_3_0_conf_eq2,
        }


@dataclass(frozen=True)
class FailureModeAttributes:
    """Automated and metadata-derived failure-mode diagnostics for a scene."""

    low_texture_score: float  # [0, 1], higher means lower texture
    texture_gradient_mean: float
    texture_laplacian_var: float
    is_low_texture: bool
    handheld_motion_px: float
    handheld_rotation_deg: float
    is_handheld_motion: bool
    scene_category: str
    tags: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "low_texture_score": float(self.low_texture_score),
            "texture_gradient_mean": float(self.texture_gradient_mean),
            "texture_laplacian_var": float(self.texture_laplacian_var),
            "is_low_texture": bool(self.is_low_texture),
            "handheld_motion_px": float(self.handheld_motion_px),
            "handheld_rotation_deg": float(self.handheld_rotation_deg),
            "is_handheld_motion": bool(self.is_handheld_motion),
            "scene_category": self.scene_category,
            "tags": list(self.tags),
        }


@dataclass(frozen=True)
class LoadedBenchmarkScene:
    """Validated Scene Bundle v1 ready for Depth & 3D Benchmark multi-method evaluation."""

    bundle: SceneBundle
    dff_depth_m: np.ndarray | None
    lidar_projected_depth_m: np.ndarray
    lidar_projected_conf: np.ndarray
    masks: StratifiedMasks
    rgb_intrinsics_px: np.ndarray
    lidar_intrinsics_px: np.ndarray
    attributes: FailureModeAttributes

    @property
    def scene_id(self) -> str:
        return self.bundle.scene_id

    @property
    def bundle_dir(self) -> Path:
        return self.bundle.bundle_dir

    @property
    def rgb_shape(self) -> tuple[int, int]:
        return (self.bundle.rgb_height, self.bundle.rgb_width)


def _validate_intrinsics_block(
    intr: CameraIntrinsics,
    label: str,
    expected_aspect: float | None,
    errors: list[str],
) -> None:
    if intr.width <= 0 or intr.height <= 0:
        errors.append(f"intrinsics.{label} has non-positive dimensions {(intr.width, intr.height)}")
        return
    ref_w, ref_h = intr.reference_dimensions
    if ref_w <= 0 or ref_h <= 0:
        errors.append(f"intrinsics.{label} has non-positive reference_dimensions {(ref_w, ref_h)}")
        return
    if not np.all(np.isfinite(intr.matrix)):
        errors.append(f"intrinsics.{label}.matrix contains non-finite values")
        return
    if intr.matrix[0, 0] <= 0.0 or intr.matrix[1, 1] <= 0.0:
        errors.append(
            f"intrinsics.{label} focal lengths must be positive, got fx={intr.matrix[0, 0]}, fy={intr.matrix[1, 1]}"
        )
    if expected_aspect is not None:
        intr_aspect = float(intr.width) / float(intr.height)
        ref_aspect = float(ref_w) / float(ref_h)
        if abs(intr_aspect - expected_aspect) > 0.02 or abs(ref_aspect - expected_aspect) > 0.02:
            errors.append(
                f"intrinsics.{label} aspect ratio mismatch: image={expected_aspect:.4f}, "
                f"dims={intr_aspect:.4f}, ref={ref_aspect:.4f}"
            )


def _preflight_validate_metadata_and_files(
    root: Path,
    *,
    require_dff: bool,
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    if not root.is_dir():
        return None, [f"Bundle directory does not exist: {root}"]

    meta_path = root / "metadata.json"
    if not meta_path.is_file():
        return None, [f"Missing metadata.json in {root}"]

    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, [f"Failed to parse metadata.json: {exc}"]

    if str(metadata.get("schema_version", "")) != "1.0":
        errors.append(f"Unsupported schema_version {metadata.get('schema_version')!r}; expected '1.0'")

    for key in ("scene_id", "capture_mode", "intrinsics", "focal_sweep", "lidar"):
        if key not in metadata:
            errors.append(f"Missing required metadata key '{key}'")

    intr = metadata.get("intrinsics", {})
    if not isinstance(intr, dict) or "rgb" not in intr or "lidar" not in intr:
        errors.append("metadata.intrinsics must contain both 'rgb' and 'lidar'")
    else:
        for sensor in ("rgb", "lidar"):
            block = intr.get(sensor, {})
            if not isinstance(block, dict):
                errors.append(f"intrinsics.{sensor} must be an object")
                continue
            for req in ("width", "height", "matrix_3x3_row_major"):
                if req not in block:
                    errors.append(f"intrinsics.{sensor} missing '{req}'")

    lidar_meta = metadata.get("lidar", {})
    if isinstance(lidar_meta, dict):
        ref_path = root / str(lidar_meta.get("reference_rgb_file", "rgb_reference.png"))
        if not ref_path.is_file():
            errors.append(f"Missing reference RGB image: {ref_path.name}")
        l_w = lidar_meta.get("width")
        l_h = lidar_meta.get("height")
        depth_file = root / str(lidar_meta.get("depth_file", "lidar_depth.bin"))
        conf_file = root / str(lidar_meta.get("confidence_file", "lidar_confidence.bin"))
        if not depth_file.is_file():
            errors.append(f"Missing {depth_file.name}")
        elif isinstance(l_w, int) and isinstance(l_h, int) and l_w > 0 and l_h > 0:
            expected = l_w * l_h * 4
            if depth_file.stat().st_size != expected:
                errors.append(
                    f"{depth_file.name} byte size {depth_file.stat().st_size} != expected {expected}"
                )
        if not conf_file.is_file():
            errors.append(f"Missing {conf_file.name}")
        elif isinstance(l_w, int) and isinstance(l_h, int) and l_w > 0 and l_h > 0:
            expected_c = l_w * l_h
            if conf_file.stat().st_size != expected_c:
                errors.append(
                    f"{conf_file.name} byte size {conf_file.stat().st_size} != expected {expected_c}"
                )

    rgb_meta = intr.get("rgb", {}) if isinstance(intr, dict) else {}
    dff_path = root / "dff_depth.bin"
    if not dff_path.is_file():
        if require_dff:
            errors.append("Missing dff_depth.bin")
    else:
        r_w = rgb_meta.get("width")
        r_h = rgb_meta.get("height")
        if isinstance(r_w, int) and isinstance(r_h, int) and r_w > 0 and r_h > 0:
            expected_dff = r_w * r_h * 4
            if dff_path.stat().st_size != expected_dff:
                errors.append(
                    f"dff_depth.bin byte size {dff_path.stat().st_size} != expected {expected_dff} ({r_w}x{r_h}x4)"
                )

    focal_sweep = metadata.get("focal_sweep", {})
    if isinstance(focal_sweep, dict):
        frames = focal_sweep.get("frames", [])
        if not isinstance(frames, list) or not frames:
            errors.append("focal_sweep.frames must be a non-empty list")
        else:
            for idx, frame in enumerate(frames):
                rel = frame.get("file") if isinstance(frame, dict) else None
                if not isinstance(rel, str) or not (root / rel).is_file():
                    errors.append(f"Missing focal stack frame[{idx}]: {rel!r}")

    return metadata, errors


def build_stratified_masks(
    lidar_depth_m: np.ndarray,
    lidar_conf: np.ndarray,
    *,
    min_depth_m: float = 0.05,
    max_depth_m: float = 10.0,
    near_cutoff_m: float = 0.5,
    mid_max_m: float = 3.0,
    min_stratum_pixels: int = 100,
) -> StratifiedMasks:
    """Build confidence and range masks on the canonical (H_rgb, W_rgb) grid."""
    finite_pos = np.isfinite(lidar_depth_m) & (lidar_depth_m >= min_depth_m) & (lidar_depth_m <= max_depth_m)
    conf_ge1 = (lidar_conf >= 1) & finite_pos
    conf_eq2 = (lidar_conf == 2) & finite_pos

    near_mask = finite_pos & (lidar_depth_m < near_cutoff_m)
    mid_mask = finite_pos & (lidar_depth_m >= near_cutoff_m) & (lidar_depth_m <= mid_max_m)

    near_ge1 = conf_ge1 & near_mask
    near_eq2 = conf_eq2 & near_mask
    mid_ge1 = conf_ge1 & mid_mask
    mid_eq2 = conf_eq2 & mid_mask

    counts = {
        "conf_ge1_all": int(np.sum(conf_ge1)),
        "conf_eq2_all": int(np.sum(conf_eq2)),
        "conf_ge1_near_lt_0_5m": int(np.sum(near_ge1)),
        "conf_eq2_near_lt_0_5m": int(np.sum(near_eq2)),
        "conf_ge1_mid_0_5_3_0m": int(np.sum(mid_ge1)),
        "conf_eq2_mid_0_5_3_0m": int(np.sum(mid_eq2)),
    }
    sparse_near = counts["conf_ge1_near_lt_0_5m"] < min_stratum_pixels
    return StratifiedMasks(
        conf_ge1=conf_ge1,
        conf_eq2=conf_eq2,
        near_lt_0_5_conf_ge1=near_ge1,
        near_lt_0_5_conf_eq2=near_eq2,
        mid_0_5_to_3_0_conf_ge1=mid_ge1,
        mid_0_5_to_3_0_conf_eq2=mid_eq2,
        counts=counts,
        sparse_near_coverage=sparse_near,
    )


def compute_texture_metrics(rgb_reference: np.ndarray) -> tuple[float, float, float]:
    """Return (mean_sobel_grad, laplacian_var, low_texture_score in [0, 1])."""
    luma = rgb_to_luma(rgb_reference)
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad_mag = np.hypot(gx, gy)
    mean_grad = float(np.mean(grad_mag))
    lap_var = float(np.var(cv2.Laplacian(luma, cv2.CV_32F)))
    # Normalized score: 1.0 is completely textureless, 0.0 is richly textured.
    low_texture_score = float(np.clip(1.0 - (mean_grad / 0.03), 0.0, 1.0))
    return mean_grad, lap_var, low_texture_score


def compute_handheld_motion_metrics(
    bundle: SceneBundle,
    *,
    working_max_width: int = 320,
) -> tuple[float, float]:
    """Estimate breathing-invariant inter-frame handheld motion (px at RGB scale, deg).

    Uses pairwise similarity transforms (translation + rotation + isotropic scale)
    so radial focus breathing around the image center does not inflate translation.
    """
    frames = bundle.frames
    if len(frames) < 2:
        return 0.0, 0.0

    ref_h, ref_w = bundle.rgb_height, bundle.rgb_width
    scale_down = min(1.0, float(working_max_width) / float(max(ref_w, 1)))
    w_w = max(32, int(round(ref_w * scale_down)))
    w_h = max(32, int(round(ref_h * scale_down)))
    px_scale = float(ref_w) / float(w_w)

    grays: list[np.ndarray] = []
    for f in frames:
        img = f.image_rgb
        if (img.shape[1], img.shape[0]) != (w_w, w_h):
            img = cv2.resize(img, (w_w, w_h), interpolation=cv2.INTER_AREA)
        gray = (rgb_to_luma(img) * 255.0).astype(np.uint8)
        grays.append(gray)

    mid_idx = len(grays) // 2
    anchor = grays[mid_idx]
    anchor_f = anchor.astype(np.float32)
    cx, cy = (w_w - 1) * 0.5, (w_h - 1) * 0.5
    center = np.array([cx, cy], dtype=np.float64)

    pts_anchor = cv2.goodFeaturesToTrack(
        anchor,
        maxCorners=250,
        qualityLevel=0.01,
        minDistance=max(4, min(w_w, w_h) // 32),
        blockSize=5,
    )

    hann = cv2.createHanningWindow((w_w, w_h), cv2.CV_32F)
    displacements_px: list[float] = []
    rotations_deg: list[float] = []

    for idx, cur in enumerate(grays):
        if idx == mid_idx:
            continue
        disp = None
        rot = 0.0
        if pts_anchor is not None and len(pts_anchor) >= 8:
            pts_cur, status, _err = cv2.calcOpticalFlowPyrLK(
                anchor,
                cur,
                pts_anchor,
                None,
                winSize=(21, 21),
                maxLevel=3,
            )
            if pts_cur is not None and status is not None:
                valid = status.reshape(-1) == 1
                if int(np.sum(valid)) >= 6:
                    src_pts = pts_anchor[valid].reshape(-1, 2)
                    dst_pts = pts_cur[valid].reshape(-1, 2)
                    mat, inliers = cv2.estimateAffinePartial2D(
                        src_pts,
                        dst_pts,
                        method=cv2.RANSAC,
                        ransacReprojThreshold=2.5,
                    )
                    if mat is not None and inliers is not None and int(np.sum(inliers)) >= 4:
                        a = mat[:, :2].astype(np.float64)
                        t_ctr = a @ center + mat[:, 2].astype(np.float64) - center
                        disp = float(np.hypot(t_ctr[0], t_ctr[1])) * px_scale
                        rot = float(abs(np.degrees(np.arctan2(a[1, 0], a[0, 0]))))

        if disp is None:
            shift, response = cv2.phaseCorrelate(anchor_f, cur.astype(np.float32), window=hann)
            if response >= 0.05 and np.all(np.isfinite(shift)):
                disp = float(np.hypot(shift[0], shift[1])) * px_scale
            else:
                disp = 0.0

        displacements_px.append(disp)
        rotations_deg.append(rot)

    if not displacements_px:
        return 0.0, 0.0
    return float(np.max(displacements_px)), float(np.max(rotations_deg))


def extract_failure_mode_attributes(
    bundle: SceneBundle,
    lidar_projected_depth_m: np.ndarray,
    masks: StratifiedMasks,
    *,
    low_texture_grad_threshold: float = 0.012,
    handheld_motion_threshold_px: float = 6.0,
) -> FailureModeAttributes:
    """Extract deterministic texture, motion, and scene-category tags."""
    mean_grad, lap_var, low_tex_score = compute_texture_metrics(bundle.rgb_reference)
    motion_px, rot_deg = compute_handheld_motion_metrics(bundle)

    meta = bundle.metadata
    raw_tags: list[str] = []
    for key in ("tags", "scene_tags", "failure_modes"):
        val = meta.get(key)
        if isinstance(val, list):
            raw_tags.extend(str(x).strip().lower() for x in val if str(x).strip())
        elif isinstance(val, dict):
            raw_tags.extend(str(k).strip().lower() for k, v in val.items() if v)

    is_low_texture = (mean_grad < low_texture_grad_threshold) or ("low_texture" in raw_tags)
    is_handheld_motion = (motion_px >= handheld_motion_threshold_px) or ("handheld_motion" in raw_tags)

    explicit_cat = meta.get("scene_category") or meta.get("scene_type")
    if isinstance(explicit_cat, str) and explicit_cat.strip():
        scene_category = explicit_cat.strip().lower()
    else:
        valid_depths = lidar_projected_depth_m[masks.conf_ge1]
        if valid_depths.size > 0:
            med_d = float(np.median(valid_depths))
            p90_d = float(np.percentile(valid_depths, 90))
            if med_d < 0.85 and masks.counts["conf_ge1_near_lt_0_5m"] > 0:
                scene_category = "tabletop_near"
            elif p90_d > 2.5:
                scene_category = "indoor_hallway"
            else:
                scene_category = "indoor_general"
        else:
            scene_category = "indoor_general"

    tags_set = set(raw_tags)
    tags_set.add(scene_category)
    if is_low_texture:
        tags_set.add("low_texture")
    if is_handheld_motion:
        tags_set.add("handheld_motion")

    return FailureModeAttributes(
        low_texture_score=low_tex_score,
        texture_gradient_mean=mean_grad,
        texture_laplacian_var=lap_var,
        is_low_texture=is_low_texture,
        handheld_motion_px=motion_px,
        handheld_rotation_deg=rot_deg,
        is_handheld_motion=is_handheld_motion,
        scene_category=scene_category,
        tags=tuple(sorted(tags_set)),
    )


def load_and_validate_scene(
    bundle_dir: str | Path,
    *,
    require_dff: bool = True,
    min_depth_m: float = 0.05,
    max_depth_m: float = 10.0,
    min_stratum_pixels: int = 100,
    low_texture_grad_threshold: float = 0.012,
    handheld_motion_threshold_px: float = 6.0,
    keep_frames: bool = True,
) -> LoadedBenchmarkScene:
    """Load and validate a Scene Bundle v1 directory onto the canonical (H_rgb, W_rgb) grid."""
    root = Path(bundle_dir)
    scene_id_hint = root.name
    metadata, errors = _preflight_validate_metadata_and_files(root, require_dff=require_dff)
    if metadata is not None and isinstance(metadata.get("scene_id"), str):
        scene_id_hint = metadata["scene_id"]
    if errors:
        raise BundleValidationError(scene_id=scene_id_hint, bundle_dir=root, errors=tuple(errors))

    try:
        bundle = load_scene_bundle(root, load_lidar=True)
    except Exception as exc:
        raise BundleValidationError(scene_id=scene_id_hint, bundle_dir=root, errors=(str(exc),)) from exc

    post_errors: list[str] = []
    if bundle.lidar is None:
        post_errors.append("LiDAR data failed to load")
    rgb_aspect = float(bundle.rgb_width) / float(max(bundle.rgb_height, 1))
    _validate_intrinsics_block(bundle.rgb_intrinsics, "rgb", rgb_aspect, post_errors)
    _validate_intrinsics_block(bundle.lidar_intrinsics, "lidar", None, post_errors)

    if (bundle.rgb_width, bundle.rgb_height) != (bundle.rgb_intrinsics.width, bundle.rgb_intrinsics.height):
        post_errors.append(
            f"rgb_reference.png {(bundle.rgb_width, bundle.rgb_height)} != "
            f"intrinsics.rgb {(bundle.rgb_intrinsics.width, bundle.rgb_intrinsics.height)}"
        )

    dff_depth: np.ndarray | None = None
    dff_path = root / "dff_depth.bin"
    if dff_path.is_file():
        try:
            dff_depth = read_depth_bin(dff_path, width=bundle.rgb_width, height=bundle.rgb_height)
            if not np.any(np.isfinite(dff_depth) & (dff_depth > 0)):
                post_errors.append("dff_depth.bin has no finite positive depth values")
        except Exception as exc:
            post_errors.append(f"Invalid dff_depth.bin: {exc}")
    elif require_dff:
        post_errors.append("Missing dff_depth.bin")

    if post_errors or bundle.lidar is None:
        raise BundleValidationError(
            scene_id=bundle.scene_id,
            bundle_dir=root,
            errors=tuple(post_errors or ["Unknown bundle validation error"]),
        )

    lidar_proj_depth, lidar_proj_conf = project_lidar_to_grid(
        bundle.lidar,
        bundle.lidar_intrinsics,
        bundle.rgb_intrinsics,
        target_width=bundle.rgb_width,
        target_height=bundle.rgb_height,
    )
    masks = build_stratified_masks(
        lidar_proj_depth,
        lidar_proj_conf,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        min_stratum_pixels=min_stratum_pixels,
    )
    if masks.counts["conf_ge1_all"] == 0:
        raise BundleValidationError(
            scene_id=bundle.scene_id,
            bundle_dir=root,
            errors=("Zero valid projected LiDAR pixels (conf >= 1) in depth range",),
        )

    rgb_k = bundle.rgb_intrinsics.scaled_to(bundle.rgb_width, bundle.rgb_height)
    lidar_k = bundle.lidar_intrinsics.scaled_to(bundle.lidar.width, bundle.lidar.height)
    attributes = extract_failure_mode_attributes(
        bundle,
        lidar_proj_depth,
        masks,
        low_texture_grad_threshold=low_texture_grad_threshold,
        handheld_motion_threshold_px=handheld_motion_threshold_px,
    )
    if not keep_frames:
        bundle = replace(bundle, frames=())

    return LoadedBenchmarkScene(
        bundle=bundle,
        dff_depth_m=dff_depth,
        lidar_projected_depth_m=lidar_proj_depth,
        lidar_projected_conf=lidar_proj_conf,
        masks=masks,
        rgb_intrinsics_px=rgb_k,
        lidar_intrinsics_px=lidar_k,
        attributes=attributes,
    )


def discover_bundle_dirs(inputs: Sequence[str | Path]) -> list[Path]:
    """Expand bundle directories or parent capture roots into sorted Scene Bundle paths."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        p = Path(raw).resolve()
        if (p / "metadata.json").is_file() or (p.is_dir() and p.name.startswith("scene_")):
            if p not in seen:
                seen.add(p)
                found.append(p)
        elif p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_dir() and (child.name.startswith("scene_") or (child / "metadata.json").is_file()):
                    rc = child.resolve()
                    if rc not in seen:
                        seen.add(rc)
                        found.append(rc)
        else:
            found.append(p)
    return found


def discover_and_validate_scenes(
    inputs: Sequence[str | Path],
    *,
    require_dff: bool = True,
    min_depth_m: float = 0.05,
    max_depth_m: float = 10.0,
    min_stratum_pixels: int = 100,
    low_texture_grad_threshold: float = 0.012,
    handheld_motion_threshold_px: float = 6.0,
    keep_frames: bool = True,
) -> tuple[list[LoadedBenchmarkScene], list[BundleValidationError]]:
    """Load all Scene Bundles, isolating per-scene validation failures instead of crashing."""
    scenes: list[LoadedBenchmarkScene] = []
    errors: list[BundleValidationError] = []
    for bundle_dir in discover_bundle_dirs(inputs):
        try:
            scenes.append(
                load_and_validate_scene(
                    bundle_dir,
                    require_dff=require_dff,
                    min_depth_m=min_depth_m,
                    max_depth_m=max_depth_m,
                    min_stratum_pixels=min_stratum_pixels,
                    low_texture_grad_threshold=low_texture_grad_threshold,
                    handheld_motion_threshold_px=handheld_motion_threshold_px,
                    keep_frames=keep_frames,
                )
            )
        except BundleValidationError as err:
            errors.append(err)
    return scenes, errors
