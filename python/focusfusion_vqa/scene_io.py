"""Lightweight Scene Bundle v1 I/O for the Spatial Reasoning Benchmark."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from focusfusion_dff.bundle import (
    CameraIntrinsics,
    LidarData,
    project_lidar_to_grid,
    read_depth_bin,
)

from .schemas import SoMAnnotationFile, load_som_markers


@dataclass(frozen=True)
class VQASceneAssets:
    """Scene Bundle v1 assets required for Spatial Reasoning Benchmark generation and ablation building."""

    bundle_dir: Path
    scene_id: str
    rgb_reference: np.ndarray  # (H, W, 3) uint8 RGB
    rgb_intrinsics: CameraIntrinsics | None
    lidar_intrinsics: CameraIntrinsics | None
    lidar_projected_depth_m: np.ndarray | None  # (H, W) float32
    lidar_projected_conf: np.ndarray | None  # (H, W) uint8
    dff_depth_m: np.ndarray | None  # (H, W) float32
    mono_fm_depth_m: np.ndarray | None  # (H, W) float32
    som: SoMAnnotationFile | None
    metadata: dict[str, Any]

    @property
    def rgb_width(self) -> int:
        return int(self.rgb_reference.shape[1])

    @property
    def rgb_height(self) -> int:
        return int(self.rgb_reference.shape[0])


def _read_rgb_png(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing reference RGB image: {path}")
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to decode reference RGB PNG: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_vqa_scene_assets(
    bundle_dir: str | Path,
    *,
    require_lidar: bool = False,
    require_som: bool = False,
) -> VQASceneAssets:
    """Load Spatial Reasoning Benchmark Scene Bundle v1 assets without reading focal-sweep RGB frames."""
    root = Path(bundle_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Scene bundle directory not found: {root}")

    meta_path = root / "metadata.json"
    metadata: dict[str, Any] = {}
    if meta_path.is_file():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        schema_version = str(metadata.get("schema_version", "1.0"))
        if schema_version != "1.0":
            raise ValueError(f"Unsupported schema_version {schema_version!r}; expected '1.0'")

    scene_id = str(metadata.get("scene_id") or root.name)
    lidar_meta = metadata.get("lidar", {}) if isinstance(metadata.get("lidar"), dict) else {}
    ref_rel = str(lidar_meta.get("reference_rgb_file", "rgb_reference.png"))
    rgb_ref = _read_rgb_png(root / ref_rel)
    rgb_h, rgb_w = rgb_ref.shape[:2]

    intr_raw = metadata.get("intrinsics") if isinstance(metadata.get("intrinsics"), dict) else None
    rgb_intr = CameraIntrinsics.from_dict(intr_raw["rgb"]) if intr_raw and "rgb" in intr_raw else None
    lidar_intr = CameraIntrinsics.from_dict(intr_raw["lidar"]) if intr_raw and "lidar" in intr_raw else None

    lidar_proj_depth: np.ndarray | None = None
    lidar_proj_conf: np.ndarray | None = None

    depth_file = root / str(lidar_meta.get("depth_file", "lidar_depth.bin"))
    conf_file = root / str(lidar_meta.get("confidence_file", "lidar_confidence.bin"))
    if depth_file.is_file():
        if lidar_meta and "width" in lidar_meta and "height" in lidar_meta:
            l_w = int(lidar_meta["width"])
            l_h = int(lidar_meta["height"])
        else:
            l_w, l_h = rgb_w, rgb_h

        depth_arr = read_depth_bin(depth_file, width=l_w, height=l_h)
        if conf_file.is_file():
            conf_arr = np.fromfile(conf_file, dtype=np.uint8)
            if conf_arr.size != l_w * l_h:
                raise ValueError(f"{conf_file.name} element count {conf_arr.size} != {l_w}*{l_h}")
            conf_arr = conf_arr.reshape(l_h, l_w)
        else:
            conf_arr = np.full((l_h, l_w), 2, dtype=np.uint8)

        if rgb_intr is not None and lidar_intr is not None:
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
            lidar_proj_depth, lidar_proj_conf = project_lidar_to_grid(
                lidar_data,
                lidar_intr,
                rgb_intr,
                target_width=rgb_w,
                target_height=rgb_h,
            )
        elif (l_w, l_h) == (rgb_w, rgb_h):
            lidar_proj_depth = depth_arr
            lidar_proj_conf = conf_arr
        else:
            lidar_proj_depth = cv2.resize(depth_arr, (rgb_w, rgb_h), interpolation=cv2.INTER_NEAREST)
            lidar_proj_conf = cv2.resize(conf_arr, (rgb_w, rgb_h), interpolation=cv2.INTER_NEAREST)
    elif require_lidar:
        raise FileNotFoundError(f"Missing LiDAR depth file: {depth_file}")

    dff_path = root / "dff_depth.bin"
    dff_depth = read_depth_bin(dff_path, width=rgb_w, height=rgb_h) if dff_path.is_file() else None

    mono_path = root / "mono_fm_depth.bin"
    mono_depth = read_depth_bin(mono_path, width=rgb_w, height=rgb_h) if mono_path.is_file() else None

    som_path = root / "som_markers.json"
    if som_path.is_file():
        som = load_som_markers(root)
    elif require_som:
        raise FileNotFoundError(f"Missing som_markers.json in {root}")
    else:
        som = None

    return VQASceneAssets(
        bundle_dir=root,
        scene_id=scene_id,
        rgb_reference=rgb_ref,
        rgb_intrinsics=rgb_intr,
        lidar_intrinsics=lidar_intr,
        lidar_projected_depth_m=lidar_proj_depth,
        lidar_projected_conf=lidar_proj_conf,
        dff_depth_m=dff_depth,
        mono_fm_depth_m=mono_depth,
        som=som,
        metadata=metadata,
    )


def discover_vqa_bundle_dirs(inputs: list[str | Path] | tuple[str | Path, ...]) -> list[Path]:
    """Expand bundle directories or parent capture roots into sorted Scene Bundle paths."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        p = Path(raw).resolve()
        if (p / "metadata.json").is_file() or (p / "som_markers.json").is_file():
            if p not in seen:
                seen.add(p)
                found.append(p)
        elif p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_dir() and (
                    (child / "metadata.json").is_file()
                    or (child / "som_markers.json").is_file()
                    or child.name.startswith("scene_")
                ):
                    rc = child.resolve()
                    if rc not in seen:
                        seen.add(rc)
                        found.append(rc)
        else:
            found.append(p)
    return found
