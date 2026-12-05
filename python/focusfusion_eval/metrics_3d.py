"""3D point-cloud back-projection, Chamfer Distance, F-score, and .ply export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from .bundle_loader import LoadedBenchmarkScene


@dataclass(frozen=True)
class ColoredPointCloud:
    """3D point cloud in camera coordinates (meters) with uint8 RGB colors."""

    points_xyz: np.ndarray  # (N, 3) float32
    colors_rgb: np.ndarray  # (N, 3) uint8

    @property
    def point_count(self) -> int:
        return int(self.points_xyz.shape[0])


@dataclass(frozen=True)
class Depth3DMetrics:
    """Symmetric Chamfer Distance and distance-threshold F-scores against LiDAR."""

    confidence_level: str
    pred_points: int
    gt_points: int
    chamfer_l1_m: float | None
    chamfer_l2_m2: float | None
    pred_to_gt_mean_m: float | None
    gt_to_pred_mean_m: float | None
    fscores: dict[str, float | None]
    precisions: dict[str, float | None]
    recalls: dict[str, float | None]

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "confidence_level": self.confidence_level,
            "pred_points": self.pred_points,
            "gt_points": self.gt_points,
            "chamfer_l1_m": self.chamfer_l1_m,
            "chamfer_l2_m2": self.chamfer_l2_m2,
            "pred_to_gt_mean_m": self.pred_to_gt_mean_m,
            "gt_to_pred_mean_m": self.gt_to_pred_mean_m,
        }
        for key, val in self.fscores.items():
            out[f"fscore_{key}"] = val
        for key, val in self.precisions.items():
            out[f"precision_{key}"] = val
        for key, val in self.recalls.items():
            out[f"recall_{key}"] = val
        return out


def _downsample_cloud(
    points_xyz: np.ndarray,
    colors_rgb: np.ndarray,
    *,
    voxel_size_m: float | None = None,
    max_points: int | None = 50_000,
) -> ColoredPointCloud:
    pts = points_xyz
    cols = colors_rgb

    if pts.shape[0] > 0 and voxel_size_m is not None and voxel_size_m > 0.0:
        voxel_coords = np.floor(pts.astype(np.float64) / float(voxel_size_m)).astype(np.int64)
        _, first_idx = np.unique(voxel_coords, axis=0, return_index=True)
        first_idx.sort()
        pts = pts[first_idx]
        cols = cols[first_idx]

    if max_points is not None and pts.shape[0] > max_points:
        indices = np.linspace(0, pts.shape[0] - 1, num=max_points, dtype=np.int64)
        pts = pts[indices]
        cols = cols[indices]

    return ColoredPointCloud(
        points_xyz=np.ascontiguousarray(pts, dtype=np.float32),
        colors_rgb=np.ascontiguousarray(cols, dtype=np.uint8),
    )


def backproject_depth_to_point_cloud(
    depth_m: np.ndarray,
    intrinsics_3x3: np.ndarray,
    *,
    rgb: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    min_depth_m: float = 0.05,
    max_depth_m: float = 10.0,
    voxel_size_m: float | None = None,
    max_points: int | None = 50_000,
) -> ColoredPointCloud:
    """Back-project a (H, W) metric depth map to 3D using 3x3 pixel intrinsics."""
    if depth_m.ndim != 2:
        raise ValueError(f"Expected 2D depth map, got shape {depth_m.shape}")
    if intrinsics_3x3.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) intrinsics, got {intrinsics_3x3.shape}")

    h, w = depth_m.shape
    fx = float(intrinsics_3x3[0, 0])
    fy = float(intrinsics_3x3[1, 1])
    cx = float(intrinsics_3x3[0, 2])
    cy = float(intrinsics_3x3[1, 2])
    if fx <= 0 or fy <= 0:
        raise ValueError(f"Invalid focal lengths fx={fx}, fy={fy}")

    valid = np.isfinite(depth_m) & (depth_m >= min_depth_m) & (depth_m <= max_depth_m)
    if mask is not None:
        if mask.shape != (h, w):
            raise ValueError(f"Mask shape {mask.shape} != depth shape {(h, w)}")
        valid = valid & mask

    vs, us = np.nonzero(valid)
    if vs.size == 0:
        return ColoredPointCloud(
            points_xyz=np.zeros((0, 3), dtype=np.float32),
            colors_rgb=np.zeros((0, 3), dtype=np.uint8),
        )

    z = depth_m[vs, us].astype(np.float64)
    x = (us.astype(np.float64) - cx) * z / fx
    y = (vs.astype(np.float64) - cy) * z / fy
    pts = np.column_stack([x, y, z]).astype(np.float32)

    if rgb is not None:
        if rgb.shape[:2] != (h, w):
            raise ValueError(f"RGB shape {rgb.shape[:2]} != depth shape {(h, w)}")
        cols = rgb[vs, us].astype(np.uint8, copy=False)
    else:
        cols = np.full((pts.shape[0], 3), 200, dtype=np.uint8)

    return _downsample_cloud(pts, cols, voxel_size_m=voxel_size_m, max_points=max_points)


def backproject_lidar_to_point_cloud(
    scene: LoadedBenchmarkScene,
    *,
    min_confidence: int = 1,
    min_depth_m: float = 0.05,
    max_depth_m: float = 10.0,
    voxel_size_m: float | None = None,
    max_points: int | None = 50_000,
) -> ColoredPointCloud:
    """Back-project native `lidar_depth.bin` via `intrinsics.lidar` and sample RGB colors."""
    lidar = scene.bundle.lidar
    if lidar is None:
        raise ValueError(f"Scene {scene.scene_id} has no LiDAR data")

    valid = (
        (lidar.confidence >= min_confidence)
        & np.isfinite(lidar.depth_m)
        & (lidar.depth_m >= min_depth_m)
        & (lidar.depth_m <= max_depth_m)
    )
    vs, us = np.nonzero(valid)
    if vs.size == 0:
        return ColoredPointCloud(
            points_xyz=np.zeros((0, 3), dtype=np.float32),
            colors_rgb=np.zeros((0, 3), dtype=np.uint8),
        )

    kl = scene.lidar_intrinsics_px
    kr = scene.rgb_intrinsics_px
    fx_l, fy_l, cx_l, cy_l = float(kl[0, 0]), float(kl[1, 1]), float(kl[0, 2]), float(kl[1, 2])
    fx_r, fy_r, cx_r, cy_r = float(kr[0, 0]), float(kr[1, 1]), float(kr[0, 2]), float(kr[1, 2])

    z = lidar.depth_m[vs, us].astype(np.float64)
    x = (us.astype(np.float64) - cx_l) * z / fx_l
    y = (vs.astype(np.float64) - cy_l) * z / fy_l
    pts = np.column_stack([x, y, z]).astype(np.float32)

    # Project LiDAR rays onto RGB frame to attach true RGB colors
    u_r = np.clip(np.rint(fx_r * (us - cx_l) / fx_l + cx_r).astype(np.int32), 0, scene.bundle.rgb_width - 1)
    v_r = np.clip(np.rint(fy_r * (vs - cy_l) / fy_l + cy_r).astype(np.int32), 0, scene.bundle.rgb_height - 1)
    cols = scene.bundle.rgb_reference[v_r, u_r].astype(np.uint8, copy=False)

    return _downsample_cloud(pts, cols, voxel_size_m=voxel_size_m, max_points=max_points)


def compute_chamfer_and_fscore(
    pred_points_xyz: np.ndarray,
    gt_points_xyz: np.ndarray,
    *,
    thresholds_m: Sequence[float] = (0.02, 0.05),
    confidence_level: str = "conf>=1",
) -> Depth3DMetrics:
    """Compute symmetric Chamfer Distance and F-score at configured distance thresholds."""
    n_pred = int(pred_points_xyz.shape[0])
    n_gt = int(gt_points_xyz.shape[0])
    if n_pred == 0 or n_gt == 0:
        empty_map = {f"{t:.3f}m": None for t in thresholds_m}
        return Depth3DMetrics(
            confidence_level=confidence_level,
            pred_points=n_pred,
            gt_points=n_gt,
            chamfer_l1_m=None,
            chamfer_l2_m2=None,
            pred_to_gt_mean_m=None,
            gt_to_pred_mean_m=None,
            fscores=empty_map,
            precisions=empty_map,
            recalls=empty_map,
        )

    tree_gt = cKDTree(gt_points_xyz)
    tree_pred = cKDTree(pred_points_xyz)
    d_p2g, _ = tree_gt.query(pred_points_xyz, workers=1)
    d_g2p, _ = tree_pred.query(gt_points_xyz, workers=1)

    p2g_mean = float(np.mean(d_p2g))
    g2p_mean = float(np.mean(d_g2p))
    chamfer_l1 = 0.5 * (p2g_mean + g2p_mean)
    chamfer_l2 = float(np.mean(d_p2g ** 2) + np.mean(d_g2p ** 2))

    fscores: dict[str, float | None] = {}
    precisions: dict[str, float | None] = {}
    recalls: dict[str, float | None] = {}
    for tau in thresholds_m:
        key = f"{tau:.3f}m"
        prec = float(np.mean(d_p2g <= tau))
        rec = float(np.mean(d_g2p <= tau))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        precisions[key] = prec
        recalls[key] = rec
        fscores[key] = f1

    return Depth3DMetrics(
        confidence_level=confidence_level,
        pred_points=n_pred,
        gt_points=n_gt,
        chamfer_l1_m=chamfer_l1,
        chamfer_l2_m2=chamfer_l2,
        pred_to_gt_mean_m=p2g_mean,
        gt_to_pred_mean_m=g2p_mean,
        fscores=fscores,
        precisions=precisions,
        recalls=recalls,
    )


def write_ply(
    path: str | Path,
    cloud: ColoredPointCloud,
    *,
    binary: bool = True,
) -> Path:
    """Write colored XYZRGB point cloud in binary little-endian or ASCII PLY format."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = cloud.point_count
    fmt = "binary_little_endian 1.0" if binary else "ascii 1.0"
    header = (
        "ply\n"
        f"format {fmt}\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    if binary:
        dtype = np.dtype(
            [
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
            ]
        )
        structured = np.empty(n, dtype=dtype)
        if n > 0:
            structured["x"] = cloud.points_xyz[:, 0]
            structured["y"] = cloud.points_xyz[:, 1]
            structured["z"] = cloud.points_xyz[:, 2]
            structured["red"] = cloud.colors_rgb[:, 0]
            structured["green"] = cloud.colors_rgb[:, 1]
            structured["blue"] = cloud.colors_rgb[:, 2]
        with dest.open("wb") as f:
            f.write(header.encode("ascii"))
            f.write(structured.tobytes())
    else:
        with dest.open("w", encoding="ascii") as f:
            f.write(header)
            for (x, y, z), (r, g, b) in zip(cloud.points_xyz, cloud.colors_rgb):
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")
    return dest


def read_ply(path: str | Path) -> ColoredPointCloud:
    """Read an ASCII or binary_little_endian XYZRGB .ply file."""
    src = Path(path)
    raw = src.read_bytes()
    marker = b"end_header\n"
    idx = raw.find(marker)
    if idx < 0:
        raise ValueError(f"Invalid PLY file (missing end_header): {src}")

    header_lines = raw[:idx].decode("ascii").splitlines()
    body = raw[idx + len(marker) :]
    fmt = None
    n_verts = 0
    for line in header_lines:
        if line.startswith("format "):
            fmt = line.split()[1]
        elif line.startswith("element vertex "):
            n_verts = int(line.split()[-1])

    if fmt == "binary_little_endian":
        dtype = np.dtype(
            [
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
            ]
        )
        arr = np.frombuffer(body, dtype=dtype, count=n_verts)
        pts = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32)
        cols = np.column_stack([arr["red"], arr["green"], arr["blue"]]).astype(np.uint8)
        return ColoredPointCloud(points_xyz=pts, colors_rgb=cols)

    if fmt == "ascii":
        pts_list = []
        cols_list = []
        for line in body.decode("ascii").splitlines()[:n_verts]:
            parts = line.split()
            pts_list.append([float(parts[0]), float(parts[1]), float(parts[2])])
            cols_list.append([int(parts[3]), int(parts[4]), int(parts[5])])
        pts = np.array(pts_list, dtype=np.float32) if pts_list else np.zeros((0, 3), dtype=np.float32)
        cols = np.array(cols_list, dtype=np.uint8) if cols_list else np.zeros((0, 3), dtype=np.uint8)
        return ColoredPointCloud(points_xyz=pts, colors_rgb=cols)

    raise ValueError(f"Unsupported PLY format {fmt!r} in {src}")
