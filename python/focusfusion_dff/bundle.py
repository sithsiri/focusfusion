"""Scene Bundle v1 loader, intrinsics scaling, and binary depth I/O."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    matrix: np.ndarray  # (3, 3) float64
    reference_dimensions: tuple[int, int]  # (ref_w, ref_h)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CameraIntrinsics":
        width = int(raw["width"])
        height = int(raw["height"])
        mat_vals = raw["matrix_3x3_row_major"]
        if len(mat_vals) != 9:
            raise ValueError(f"Expected 9 intrinsics values, got {len(mat_vals)}")
        matrix = np.array(mat_vals, dtype=np.float64).reshape(3, 3)
        ref_dims = raw.get("reference_dimensions", [width, height])
        if len(ref_dims) != 2:
            raise ValueError(f"Expected 2 reference_dimensions, got {ref_dims}")
        return cls(
            width=width,
            height=height,
            matrix=matrix,
            reference_dimensions=(int(ref_dims[0]), int(ref_dims[1])),
        )

    def scaled_to(self, target_width: int, target_height: int) -> np.ndarray:
        """Return 3x3 intrinsic matrix scaled from reference_dimensions to target (W, H)."""
        ref_w, ref_h = self.reference_dimensions
        if ref_w <= 0 or ref_h <= 0:
            raise ValueError(f"Invalid reference_dimensions: {self.reference_dimensions}")
        sx = float(target_width) / float(ref_w)
        sy = float(target_height) / float(ref_h)
        k = self.matrix.copy()
        k[0, 0] *= sx
        k[0, 1] *= sx
        k[0, 2] *= sx
        k[1, 0] *= sy
        k[1, 1] *= sy
        k[1, 2] *= sy
        return k


@dataclass(frozen=True)
class SweepFrame:
    frame_index: int
    file: str
    lens_position: float
    actual_lens_position: float
    target_diopter: float
    timestamp_ns: int
    image_rgb: np.ndarray  # (H, W, 3) uint8 RGB

    @property
    def effective_lens_position(self) -> float:
        return self.actual_lens_position


@dataclass(frozen=True)
class LidarData:
    depth_m: np.ndarray  # (H_l, W_l) float32
    confidence: np.ndarray  # (H_l, W_l) uint8 in {0, 1, 2}
    width: int
    height: int
    depth_quality: str
    depth_accuracy: str
    is_filtered: bool
    timestamp_ns: int


@dataclass(frozen=True)
class SceneBundle:
    bundle_dir: Path
    scene_id: str
    schema_version: str
    capture_mode: str
    device_model: str
    machine_id: str
    rgb_intrinsics: CameraIntrinsics
    lidar_intrinsics: CameraIntrinsics
    rgb_reference: np.ndarray  # (H, W, 3) uint8 RGB
    frames: tuple[SweepFrame, ...]  # sorted ascending by effective_lens_position
    diopter_range: tuple[float, float]
    lidar: LidarData | None
    metadata: dict[str, Any]

    @property
    def rgb_width(self) -> int:
        return int(self.rgb_reference.shape[1])

    @property
    def rgb_height(self) -> int:
        return int(self.rgb_reference.shape[0])

    @property
    def lens_positions(self) -> np.ndarray:
        return np.array([f.effective_lens_position for f in self.frames], dtype=np.float64)


def rgb_to_luma(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 or float RGB (H, W, 3) to float32 BT.709 luminance in [0, 1]."""
    arr = rgb.astype(np.float32, copy=False)
    if rgb.dtype == np.uint8:
        arr = arr / np.float32(255.0)
    return (
        np.float32(0.2126) * arr[..., 0]
        + np.float32(0.7152) * arr[..., 1]
        + np.float32(0.0722) * arr[..., 2]
    ).astype(np.float32, copy=False)


def _read_rgb_png(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing image file: {path}")
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to decode PNG image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_scene_bundle(
    bundle_dir: str | Path,
    *,
    load_lidar: bool = True,
    sort_by_actual_lens: bool = True,
) -> SceneBundle:
    """Load a Scene Bundle v1 directory into typed NumPy arrays.

    When `load_lidar=False`, neither `lidar_depth.bin` nor `lidar_confidence.bin`
    is opened or read (used for standalone metric DfF inference).
    """
    root = Path(bundle_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Scene bundle directory not found: {root}")

    meta_path = root / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing metadata.json in {root}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    schema_version = str(metadata.get("schema_version", ""))
    if schema_version != "1.0":
        raise ValueError(f"Unsupported schema_version {schema_version!r}; expected '1.0'")

    scene_id = str(metadata["scene_id"])
    capture_mode = str(metadata["capture_mode"])
    device = metadata.get("device", {})
    device_model = str(device.get("model", "Unknown"))
    machine_id = str(device.get("machine_id", "Unknown"))

    intrinsics_raw = metadata["intrinsics"]
    rgb_intrinsics = CameraIntrinsics.from_dict(intrinsics_raw["rgb"])
    lidar_intrinsics = CameraIntrinsics.from_dict(intrinsics_raw["lidar"])

    lidar_meta = metadata.get("lidar", {})
    ref_rel = lidar_meta.get("reference_rgb_file", "rgb_reference.png")
    rgb_reference = _read_rgb_png(root / ref_rel)
    ref_h, ref_w = rgb_reference.shape[:2]

    focal_sweep = metadata["focal_sweep"]
    expected_count = int(focal_sweep["frame_count"])
    raw_frames = focal_sweep["frames"]
    if len(raw_frames) != expected_count:
        raise ValueError(
            f"focal_sweep.frame_count={expected_count} does not match len(frames)={len(raw_frames)}"
        )

    diopter_range_raw = focal_sweep.get("diopter_range", [4.0, 0.2])
    diopter_range = (float(diopter_range_raw[0]), float(diopter_range_raw[1]))

    loaded_frames: list[SweepFrame] = []
    for entry in raw_frames:
        img = _read_rgb_png(root / entry["file"])
        if img.shape[:2] != (ref_h, ref_w):
            raise ValueError(
                f"Frame {entry['file']} dimensions {img.shape[:2]} != rgb_reference {(ref_h, ref_w)}"
            )
        loaded_frames.append(
            SweepFrame(
                frame_index=int(entry["frame_index"]),
                file=str(entry["file"]),
                lens_position=float(entry["lens_position"]),
                actual_lens_position=float(entry.get("actual_lens_position", entry["lens_position"])),
                target_diopter=float(entry["target_diopter"]),
                timestamp_ns=int(entry["timestamp_ns"]),
                image_rgb=img,
            )
        )

    if sort_by_actual_lens:
        loaded_frames.sort(key=lambda f: (f.actual_lens_position, f.lens_position, f.frame_index))
    else:
        loaded_frames.sort(key=lambda f: (f.lens_position, f.frame_index))

    lidar_data: LidarData | None = None
    if load_lidar:
        l_w = int(lidar_meta["width"])
        l_h = int(lidar_meta["height"])
        depth_dtype = lidar_meta.get("depth_dtype", "float32_le")
        conf_dtype = lidar_meta.get("confidence_dtype", "uint8")
        if depth_dtype != "float32_le":
            raise ValueError(f"Unsupported lidar.depth_dtype: {depth_dtype!r}")
        if conf_dtype != "uint8":
            raise ValueError(f"Unsupported lidar.confidence_dtype: {conf_dtype!r}")

        depth_path = root / lidar_meta.get("depth_file", "lidar_depth.bin")
        conf_path = root / lidar_meta.get("confidence_file", "lidar_confidence.bin")

        depth_arr = np.fromfile(depth_path, dtype="<f4")
        if depth_arr.size != l_w * l_h:
            raise ValueError(
                f"{depth_path.name} element count {depth_arr.size} != {l_w}*{l_h}"
            )
        depth_arr = depth_arr.reshape(l_h, l_w).astype(np.float32, copy=False)

        conf_arr = np.fromfile(conf_path, dtype=np.uint8)
        if conf_arr.size != l_w * l_h:
            raise ValueError(
                f"{conf_path.name} element count {conf_arr.size} != {l_w}*{l_h}"
            )
        conf_arr = conf_arr.reshape(l_h, l_w)

        lidar_data = LidarData(
            depth_m=depth_arr,
            confidence=conf_arr,
            width=l_w,
            height=l_h,
            depth_quality=str(lidar_meta.get("depth_quality", "unknown")),
            depth_accuracy=str(lidar_meta.get("depth_accuracy", "unknown")),
            is_filtered=bool(lidar_meta.get("is_filtered", False)),
            timestamp_ns=int(lidar_meta.get("timestamp_ns", 0)),
        )

    return SceneBundle(
        bundle_dir=root,
        scene_id=scene_id,
        schema_version=schema_version,
        capture_mode=capture_mode,
        device_model=device_model,
        machine_id=machine_id,
        rgb_intrinsics=rgb_intrinsics,
        lidar_intrinsics=lidar_intrinsics,
        rgb_reference=rgb_reference,
        frames=tuple(loaded_frames),
        diopter_range=diopter_range,
        lidar=lidar_data,
        metadata=metadata,
    )


def project_lidar_to_grid(
    lidar: LidarData,
    lidar_intrinsics: CameraIntrinsics,
    rgb_intrinsics: CameraIntrinsics,
    target_width: int,
    target_height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Map LiDAR depth and confidence onto a target RGB grid using camera intrinsics.

    Uses nearest-neighbor sampling in LiDAR pixel coordinates computed via
    `K_lidar_scaled * inv(K_rgb_scaled)` so co-registered sensors with different
    FOV crops align accurately without bleeding depth across object edges.
    """
    k_rgb = rgb_intrinsics.scaled_to(target_width, target_height)
    k_lidar = lidar_intrinsics.scaled_to(lidar.width, lidar.height)

    fx_r, fy_r, cx_r, cy_r = k_rgb[0, 0], k_rgb[1, 1], k_rgb[0, 2], k_rgb[1, 2]
    fx_l, fy_l, cx_l, cy_l = k_lidar[0, 0], k_lidar[1, 1], k_lidar[0, 2], k_lidar[1, 2]

    xs = np.arange(target_width, dtype=np.float64)[None, :]
    ys = np.arange(target_height, dtype=np.float64)[:, None]

    u_l_float = fx_l * (xs - cx_r) / fx_r + cx_l
    v_l_float = fy_l * (ys - cy_r) / fy_r + cy_l

    in_bounds = (
        (u_l_float >= -0.5)
        & (u_l_float <= lidar.width - 0.5)
        & (v_l_float >= -0.5)
        & (v_l_float <= lidar.height - 0.5)
    )
    u_safe = np.clip(np.rint(u_l_float).astype(np.int32), 0, lidar.width - 1)
    v_safe = np.clip(np.rint(v_l_float).astype(np.int32), 0, lidar.height - 1)

    depth_out = np.where(in_bounds, lidar.depth_m[v_safe, u_safe], np.nan).astype(np.float32)
    conf_out = np.where(in_bounds, lidar.confidence[v_safe, u_safe], 0).astype(np.uint8)
    return depth_out, conf_out


def write_depth_bin(path: str | Path, depth_m: np.ndarray) -> Path:
    """Atomically write a row-major little-endian float32 depth array in meters."""
    dest = Path(path)
    if depth_m.ndim != 2:
        raise ValueError(f"Expected 2D depth array, got shape {depth_m.shape}")
    arr = np.ascontiguousarray(depth_m, dtype="<f4")
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    arr.tofile(tmp)
    tmp.replace(dest)
    return dest


def read_depth_bin(path: str | Path, width: int, height: int) -> np.ndarray:
    """Read a row-major little-endian float32 depth array of shape (height, width)."""
    src = Path(path)
    arr = np.fromfile(src, dtype="<f4")
    if arr.size != width * height:
        raise ValueError(f"{src.name} has {arr.size} float32s, expected {width}*{height}")
    return arr.reshape(height, width).astype(np.float32, copy=False)
