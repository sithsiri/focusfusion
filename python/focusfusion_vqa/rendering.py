"""Deterministic Set-of-Mark and Turbo colormap rendering shared by QA overlays and ablations."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _build_turbo_lut() -> np.ndarray:
    """256x3 uint8 lookup table using the exact Google Turbo polynomial from Swift."""
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    x2 = xs * xs
    x3 = x2 * xs
    x4 = x3 * xs
    x5 = x4 * xs

    r = 0.13572138 + 4.61539260 * xs - 42.66032258 * x2 + 132.13108234 * x3 - 152.94239396 * x4 + 59.28637943 * x5
    g = 0.09140261 + 2.19418839 * xs + 4.84296658 * x2 - 14.18503333 * x3 + 4.27729857 * x4 + 2.82956604 * x5
    b = 0.10667330 + 12.64194608 * xs - 60.58204836 * x2 + 110.36276771 * x3 - 89.90310912 * x4 + 27.34824973 * x5

    rgb = np.stack(
        [
            np.clip(r * 255.0, 0.0, 255.0).astype(np.uint8),
            np.clip(g * 255.0, 0.0, 255.0).astype(np.uint8),
            np.clip(b * 255.0, 0.0, 255.0).astype(np.uint8),
        ],
        axis=-1,
    )
    return rgb


TURBO_LUT = _build_turbo_lut()


@dataclass(frozen=True)
class RenderMarker:
    """Minimal marker descriptor for deterministic SoM drawing."""

    marker_id: int
    normalized_xy: tuple[float, float]
    patch_radius: int
    annotation_text: str | None = None
    is_rejected: bool = False


def _load_font(size_px: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=max(10, int(size_px)))
    except TypeError:
        return ImageFont.load_default()


def resize_max_long_edge(image: Image.Image, max_long_edge: int | None) -> Image.Image:
    """Resize `image` preserving aspect ratio if `max(w, h) > max_long_edge`."""
    if max_long_edge is None or max_long_edge <= 0:
        return image
    w, h = image.size
    long_edge = max(w, h)
    if long_edge <= max_long_edge:
        return image
    scale = float(max_long_edge) / float(long_edge)
    new_w = max(int(round(w * scale)), 1)
    new_h = max(int(round(h * scale)), 1)
    return image.resize((new_w, new_h), Image.Resampling.BILINEAR)


def draw_som_markers(
    base_image: Image.Image,
    markers: Sequence[RenderMarker],
    *,
    reference_width: int | None = None,
    draw_patch_circle: bool = True,
) -> Image.Image:
    """Render high-contrast `[1]`, `[2]`, ... SoM overlays onto a copy of `base_image`."""
    img = base_image.convert("RGB").copy()
    w, h = img.size
    if not markers or w <= 0 or h <= 0:
        return img

    draw = ImageDraw.Draw(img, "RGBA")
    min_dim = min(w, h)
    font_size = int(round(max(12.0, min(28.0, min_dim * 0.032))))
    font = _load_font(font_size)
    border_w = max(1, int(round(max(1.5, min(3.5, min_dim * 0.004)))))
    dot_r = max(2, int(round(max(3.0, min(7.0, min_dim * 0.008)))))
    ref_w = float(max(reference_width or w, 1))

    for m in markers:
        nx = min(max(float(m.normalized_xy[0]), 0.0), 1.0)
        ny = min(max(float(m.normalized_xy[1]), 0.0), 1.0)
        cx = nx * max(w - 1.0, 0.0)
        cy = ny * max(h - 1.0, 0.0)

        border_color = (239, 68, 68, 255) if m.is_rejected else (255, 214, 0, 255)
        circle_color = (239, 68, 68, 230) if m.is_rejected else (255, 214, 0, 230)
        bg_color = (60, 16, 16, 225) if m.is_rejected else (20, 20, 25, 225)

        if draw_patch_circle and m.patch_radius > 0:
            scaled_r = max(float(dot_r + 2), float(m.patch_radius) * (float(w) / ref_w))
            bbox = (cx - scaled_r, cy - scaled_r, cx + scaled_r, cy + scaled_r)
            draw.ellipse(bbox, outline=(0, 0, 0, 190), width=border_w + 1)
            draw.ellipse(bbox, outline=circle_color, width=border_w)

        dot_bbox = (cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r)
        draw.ellipse(dot_bbox, fill=border_color, outline=(0, 0, 0, 255), width=max(1, border_w))

        label = f"[{m.marker_id}]" if not m.annotation_text else f"[{m.marker_id}] {m.annotation_text}"
        tb = draw.textbbox((0, 0), label, font=font)
        text_w = tb[2] - tb[0]
        text_h = tb[3] - tb[1]
        pad_x = max(5, int(round(font_size * 0.35)))
        pad_y = max(3, int(round(font_size * 0.20)))
        badge_w = text_w + pad_x * 2
        badge_h = text_h + pad_y * 2
        offset = dot_r + 4

        badge_x = cx + offset
        if badge_x + badge_w > w - 2:
            badge_x = cx - offset - badge_w
        badge_x = min(max(badge_x, 2.0), max(2.0, float(w - badge_w - 2)))

        badge_y = cy - badge_h * 0.5
        badge_y = min(max(badge_y, 2.0), max(2.0, float(h - badge_h - 2)))

        badge_rect = (badge_x, badge_y, badge_x + badge_w, badge_y + badge_h)
        radius = min(badge_h * 0.35, 8.0)
        draw.rounded_rectangle(badge_rect, radius=radius, fill=bg_color, outline=border_color, width=border_w)
        draw.text(
            (badge_x + pad_x - tb[0], badge_y + pad_y - tb[1]),
            label,
            fill=(255, 255, 255, 255),
            font=font,
        )

    return img


def colorize_depth_turbo(
    depth_m: np.ndarray,
    *,
    confidence: np.ndarray | None = None,
    min_confidence: int = 1,
    vmin: float = 0.25,
    vmax: float = 5.0,
    source_label: str | None = None,
    markers: Sequence[RenderMarker] = (),
    reference_width: int | None = None,
    output_size: tuple[int, int] | None = None,
    legend_height: int = 44,
) -> tuple[Image.Image, float, float]:
    """Render a Turbo-colorized depth map with black invalid masking, SoM markers, and meter legend."""
    if depth_m.ndim != 2 or depth_m.size == 0:
        raise ValueError(f"Expected 2D non-empty depth_m array, got shape {depth_m.shape}")

    h, w = depth_m.shape
    valid = np.isfinite(depth_m) & (depth_m > 0.0)
    if confidence is not None:
        if confidence.shape != depth_m.shape:
            raise ValueError(f"confidence shape {confidence.shape} != depth shape {depth_m.shape}")
        valid &= confidence >= min_confidence

    lo = float(vmin)
    hi = max(float(vmax), lo + 1e-3)
    span = max(hi - lo, 1e-4)

    norm = np.clip((depth_m.astype(np.float64) - lo) / span, 0.0, 1.0)
    indices = np.clip(np.rint(norm * 255.0).astype(np.int32), 0, 255)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[valid] = TURBO_LUT[indices[valid]]

    depth_img = Image.fromarray(rgb, mode="RGB")
    if output_size is not None:
        out_w = max(int(output_size[0]), 1)
        out_h = max(int(output_size[1]), 1)
        if (out_w, out_h) != (w, h):
            depth_img = depth_img.resize((out_w, out_h), Image.Resampling.NEAREST)
    else:
        out_w, out_h = w, h

    if markers:
        depth_img = draw_som_markers(
            depth_img,
            markers,
            reference_width=reference_width,
        )

    leg_h = max(int(legend_height), 0)
    if leg_h == 0:
        return depth_img, lo, hi

    canvas = Image.new("RGB", (out_w, out_h + leg_h), (20, 20, 20))
    canvas.paste(depth_img, (0, 0))
    draw = ImageDraw.Draw(canvas)

    pad_x = max(8, int(round(out_w * 0.03)))
    bar_h = max(8, min(14, int(round(leg_h * 0.30))))
    bar_x0 = pad_x
    bar_x1 = max(out_w - pad_x, bar_x0 + 20)
    bar_y0 = out_h + 6
    bar_y1 = bar_y0 + bar_h

    steps = 32
    bar_w = float(bar_x1 - bar_x0)
    for s in range(steps):
        t = s / float(steps - 1)
        lut_idx = min(max(int(round(t * 255.0)), 0), 255)
        color = tuple(int(c) for c in TURBO_LUT[lut_idx])
        sx0 = int(round(bar_x0 + s * (bar_w / steps)))
        sx1 = int(round(bar_x0 + (s + 1) * (bar_w / steps)))
        draw.rectangle((sx0, bar_y0, max(sx1, sx0 + 1), bar_y1), fill=color)
    draw.rectangle((bar_x0, bar_y0, bar_x1, bar_y1), outline=(140, 140, 140), width=1)

    font_size = max(10, min(13, int(round(leg_h * 0.28))))
    font = _load_font(font_size)
    label_y = bar_y1 + 4
    min_text = f"{lo:.2f}m"
    mid_val = 0.5 * (lo + hi)
    mid_text = f"{source_label} | {mid_val:.2f}m" if source_label else f"{mid_val:.2f}m"
    max_text = f"{hi:.2f}m"

    draw.text((bar_x0, label_y), min_text, fill=(255, 255, 255), font=font)
    mid_tb = draw.textbbox((0, 0), mid_text, font=font)
    mid_w = mid_tb[2] - mid_tb[0]
    draw.text((bar_x0 + (bar_w - mid_w) * 0.5, label_y), mid_text, fill=(255, 255, 255), font=font)
    max_tb = draw.textbbox((0, 0), max_text, font=font)
    max_w = max_tb[2] - max_tb[0]
    draw.text((bar_x1 - max_w, label_y), max_text, fill=(255, 255, 255), font=font)

    return canvas, lo, hi


def make_side_by_side_composite(
    left_img: Image.Image,
    right_img: Image.Image,
    *,
    gap_px: int = 8,
) -> Image.Image:
    """Compose `left_img` and `right_img` horizontally matching height."""
    gap = max(int(gap_px), 0)
    lw, lh = left_img.size
    rw, rh = right_img.size
    target_h = max(lh, rh, 1)
    scaled_lw = max(int(round(lw * target_h / max(lh, 1))), 1)
    scaled_rw = max(int(round(rw * target_h / max(rh, 1))), 1)

    left_r = left_img.convert("RGB").resize((scaled_lw, target_h), Image.Resampling.BILINEAR) if (scaled_lw, target_h) != (lw, lh) else left_img.convert("RGB")
    right_r = right_img.convert("RGB").resize((scaled_rw, target_h), Image.Resampling.BILINEAR) if (scaled_rw, target_h) != (rw, rh) else right_img.convert("RGB")

    total_w = scaled_lw + gap + scaled_rw
    canvas = Image.new("RGB", (total_w, target_h), (20, 20, 20))
    canvas.paste(left_r, (0, 0))
    canvas.paste(right_r, (scaled_lw + gap, 0))
    return canvas


def encode_png_bytes(image: Image.Image) -> bytes:
    """Deterministically encode a PIL image to PNG bytes."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG", compress_level=6, optimize=False)
    return buf.getvalue()
