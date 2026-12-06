"""7-cell input ablation builder for the Spatial Reasoning Benchmark."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image

from .ground_truth import sample_depth_patch
from .rendering import (
    RenderMarker,
    colorize_depth_turbo,
    draw_som_markers,
    encode_png_bytes,
    make_side_by_side_composite,
    resize_max_long_edge,
)
from .scene_io import VQASceneAssets
from .schemas import (
    AblationCell,
    DepthSource,
    RepresentationType,
    SoMMarkerInput,
    VQAQuestionRecord,
)


SOURCE_DISPLAY_NAMES: dict[DepthSource, str] = {
    DepthSource.RGB_ONLY: "RGB",
    DepthSource.DFF: "DfF",
    DepthSource.MONO_FM: "Mono-FM",
    DepthSource.LIDAR: "LiDAR",
}


@dataclass(frozen=True)
class AblationConfig:
    """Configuration for constructing 7-cell VQA inputs."""

    max_long_edge: int | None = 896
    fixed_depth_range_m: tuple[float, float] | None = (0.25, 5.0)
    legend_height: int = 44
    supports_multiple_images: bool = True
    lidar_min_confidence: int = 1
    min_depth_m: float = 0.05
    max_depth_m: float = 20.0


@dataclass(frozen=True)
class BuiltAblationInput:
    """Concrete multimodal VQA input ready for model inference and hashing."""

    scene_id: str
    question_id: str
    ablation_cell: AblationCell
    depth_source: DepthSource
    representation: RepresentationType
    prompt_text: str
    images_png_bytes: tuple[bytes, ...]
    image_sizes: tuple[tuple[int, int], ...]
    metric_summary: str | None
    is_composite_image: bool
    depth_range_m: tuple[float, float] | None
    prompt_hash: str
    estimated_text_tokens: int


def estimate_text_tokens(text: str) -> int:
    """Deterministic lightweight token count estimate (~4 chars/token, bounded by word count)."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(len(stripped.split()), (len(stripped) + 3) // 4)


def _resolve_depth_range(
    depth_m: np.ndarray,
    confidence: np.ndarray | None,
    min_confidence: int,
    fixed_range: tuple[float, float] | None,
) -> tuple[float, float]:
    if fixed_range is not None:
        lo, hi = float(fixed_range[0]), float(fixed_range[1])
        return lo, max(hi, lo + 0.05)

    valid = np.isfinite(depth_m) & (depth_m > 0.0)
    if confidence is not None:
        valid &= confidence >= min_confidence
    vals = depth_m[valid]
    if vals.size == 0:
        return 0.25, 5.0
    lo = float(np.percentile(vals, 2.0))
    hi = max(float(np.percentile(vals, 98.0)), lo + 0.05)
    return lo, hi


def _get_depth_and_confidence(
    assets: VQASceneAssets,
    depth_source: DepthSource,
    lidar_min_confidence: int,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    if depth_source == DepthSource.DFF:
        if assets.dff_depth_m is None:
            raise FileNotFoundError(f"Missing dff_depth.bin in {assets.bundle_dir}")
        return assets.dff_depth_m, None, 0
    if depth_source == DepthSource.MONO_FM:
        if assets.mono_fm_depth_m is None:
            raise FileNotFoundError(f"Missing mono_fm_depth.bin in {assets.bundle_dir}")
        return assets.mono_fm_depth_m, None, 0
    if depth_source == DepthSource.LIDAR:
        if assets.lidar_projected_depth_m is None:
            raise FileNotFoundError(f"Missing lidar_depth.bin in {assets.bundle_dir}")
        return assets.lidar_projected_depth_m, assets.lidar_projected_conf, lidar_min_confidence
    raise ValueError(f"Depth source {depth_source.value!r} does not have a depth map")


def format_metric_prompt_summary(
    markers: Sequence[SoMMarkerInput],
    depth_m: np.ndarray,
    reference_width: int,
    reference_height: int,
    *,
    confidence: np.ndarray | None = None,
    min_confidence: int = 1,
    min_depth_m: float = 0.05,
    max_depth_m: float = 20.0,
) -> str:
    """Format compact per-marker metric depths and IQR spread from the selected depth map."""
    parts: list[str] = []
    for m in sorted(markers, key=lambda x: x.id):
        stats = sample_depth_patch(
            depth_m,
            m.normalized_xy,
            m.patch_radius,
            reference_width,
            reference_height,
            confidence=confidence,
            min_confidence=min_confidence,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
        )
        if stats is None:
            parts.append(f"[{m.id}]: N/A")
        else:
            parts.append(f"[{m.id}]: {stats.median_m:.2f}m (±{stats.iqr_m:.2f}m)")
    return ", ".join(parts)


def compute_prompt_hash(
    *,
    question_id: str,
    ablation_cell: AblationCell,
    prompt_text: str,
    images_png_bytes: Sequence[bytes],
) -> str:
    """Compute a deterministic SHA-256 content hash over prompt text and encoded images."""
    hasher = hashlib.sha256()
    hasher.update(question_id.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(ablation_cell.value.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(prompt_text.encode("utf-8"))
    for img_bytes in images_png_bytes:
        hasher.update(b"\x00")
        hasher.update(hashlib.sha256(img_bytes).digest())
    return hasher.hexdigest()


class AblationInputBuilder:
    """Builds 7-cell inputs while caching rendered per-(scene, cell) images in memory."""

    def __init__(self, config: AblationConfig | None = None) -> None:
        self.config = config or AblationConfig()
        self._image_cache: dict[
            tuple[str, AblationCell, bool],
            tuple[tuple[bytes, ...], tuple[tuple[int, int], ...], str | None, bool, tuple[float, float] | None],
        ] = {}

    def build(
        self,
        assets: VQASceneAssets,
        question: VQAQuestionRecord,
        cell: AblationCell,
        *,
        markers_override: Sequence[SoMMarkerInput] | None = None,
    ) -> BuiltAblationInput:
        """Build formatted images and prompt for `(assets, question, cell)`."""
        markers = list(markers_override) if markers_override is not None else (
            list(assets.som.markers) if assets.som is not None else []
        )
        if not markers:
            raise ValueError(f"Scene {assets.scene_id} has no SoM markers")

        ref_w = assets.som.reference_width if assets.som is not None else assets.rgb_width
        ref_h = assets.som.reference_height if assets.som is not None else assets.rgb_height
        depth_source = cell.depth_source
        rep = cell.representation
        cfg = self.config

        cache_key = (assets.scene_id, cell, cfg.supports_multiple_images)
        if cache_key in self._image_cache:
            img_bytes, img_sizes, metric_summary, is_composite, depth_range = self._image_cache[cache_key]
        else:
            render_markers = [
                RenderMarker(
                    marker_id=m.id,
                    normalized_xy=(float(m.normalized_xy[0]), float(m.normalized_xy[1])),
                    patch_radius=int(m.patch_radius),
                )
                for m in sorted(markers, key=lambda x: x.id)
            ]
            rgb_pil = Image.fromarray(assets.rgb_reference, mode="RGB")
            marked_rgb = draw_som_markers(rgb_pil, render_markers, reference_width=ref_w)
            marked_rgb = resize_max_long_edge(marked_rgb, cfg.max_long_edge)

            if rep == RepresentationType.RGB_ONLY:
                img_bytes = (encode_png_bytes(marked_rgb),)
                img_sizes = (marked_rgb.size,)
                metric_summary = None
                is_composite = False
                depth_range = None
            elif rep == RepresentationType.VISUAL_COLORMAP:
                depth_map, conf_map, min_conf = _get_depth_and_confidence(
                    assets, depth_source, cfg.lidar_min_confidence
                )
                vmin, vmax = _resolve_depth_range(
                    depth_map, conf_map, min_conf, cfg.fixed_depth_range_m
                )
                colorized_img, lo, hi = colorize_depth_turbo(
                    depth_map,
                    confidence=conf_map,
                    min_confidence=min_conf,
                    vmin=vmin,
                    vmax=vmax,
                    source_label=SOURCE_DISPLAY_NAMES[depth_source],
                    markers=render_markers,
                    reference_width=ref_w,
                    output_size=marked_rgb.size,
                    legend_height=cfg.legend_height,
                )
                depth_range = (lo, hi)
                metric_summary = None
                if cfg.supports_multiple_images:
                    img_bytes = (encode_png_bytes(marked_rgb), encode_png_bytes(colorized_img))
                    img_sizes = (marked_rgb.size, colorized_img.size)
                    is_composite = False
                else:
                    composite = make_side_by_side_composite(marked_rgb, colorized_img)
                    img_bytes = (encode_png_bytes(composite),)
                    img_sizes = (composite.size,)
                    is_composite = True
            elif rep == RepresentationType.METRIC_PROMPT:
                depth_map, conf_map, min_conf = _get_depth_and_confidence(
                    assets, depth_source, cfg.lidar_min_confidence
                )
                metric_summary = format_metric_prompt_summary(
                    markers,
                    depth_map,
                    ref_w,
                    ref_h,
                    confidence=conf_map,
                    min_confidence=min_conf,
                    min_depth_m=cfg.min_depth_m,
                    max_depth_m=cfg.max_depth_m,
                )
                img_bytes = (encode_png_bytes(marked_rgb),)
                img_sizes = (marked_rgb.size,)
                is_composite = False
                depth_range = None
            else:
                raise ValueError(f"Unsupported representation {rep!r}")

            if markers_override is None:
                self._image_cache[cache_key] = (
                    img_bytes,
                    img_sizes,
                    metric_summary,
                    is_composite,
                    depth_range,
                )

        q_text = question.question_text.strip()
        src_label = SOURCE_DISPLAY_NAMES[depth_source]
        if rep == RepresentationType.RGB_ONLY:
            prompt_text = q_text
        elif rep == RepresentationType.VISUAL_COLORMAP:
            if is_composite:
                prompt_text = (
                    f"Left shows the marked RGB photo; right shows the aligned {src_label} depth map "
                    f"(Turbo colormap with meter scale bar) with matching [1], [2], ... markers.\n"
                    f"Question: {q_text}"
                )
            else:
                prompt_text = (
                    f"Image 1 is the marked RGB photo. Image 2 is the aligned {src_label} depth map "
                    f"(Turbo colormap with meter scale bar) sharing identical [1], [2], ... markers.\n"
                    f"Question: {q_text}"
                )
        else:
            prompt_text = (
                f"Depths ({src_label}): {metric_summary}\nQuestion: {q_text}"
                if metric_summary
                else q_text
            )

        prompt_hash = compute_prompt_hash(
            question_id=question.question_id,
            ablation_cell=cell,
            prompt_text=prompt_text,
            images_png_bytes=img_bytes,
        )
        return BuiltAblationInput(
            scene_id=assets.scene_id,
            question_id=question.question_id,
            ablation_cell=cell,
            depth_source=depth_source,
            representation=rep,
            prompt_text=prompt_text,
            images_png_bytes=img_bytes,
            image_sizes=img_sizes,
            metric_summary=metric_summary,
            is_composite_image=is_composite,
            depth_range_m=depth_range,
            prompt_hash=prompt_hash,
            estimated_text_tokens=estimate_text_tokens(prompt_text),
        )
