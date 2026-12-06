"""CSV/JSON aggregation tables and diagnostic comparison plots for the Depth & 3D Benchmark."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _safe_mean(vals: Sequence[float]) -> float | None:
    if not vals:
        return None
    return float(np.mean(np.asarray(vals, dtype=np.float64)))


def _safe_median(vals: Sequence[float]) -> float | None:
    if not vals:
        return None
    return float(np.median(np.asarray(vals, dtype=np.float64)))


def aggregate_benchmark_rows(
    per_scene_rows: Sequence[dict[str, Any]],
    *,
    exclude_sparse_from_means: bool = False,
) -> list[dict[str, Any]]:
    """Aggregate per-scene rows by (method, is_oracle_aligned, stratum, tag_group)."""
    metric_keys = (
        "abs_rel",
        "sq_rel",
        "rmse",
        "rmse_log",
        "mae",
        "delta1",
        "delta2",
        "delta3",
        "chamfer_l1_m",
        "chamfer_l2_m2",
        "fscore_0.020m",
        "fscore_0.050m",
        "latency_ms",
    )

    buckets: dict[tuple[str, bool, str, str, str], list[dict[str, Any]]] = defaultdict(list)

    for row in per_scene_rows:
        if exclude_sparse_from_means and row.get("sparse_coverage"):
            continue
        method = str(row["method"])
        family = str(row["family"])
        is_oracle = bool(row["is_oracle_aligned"])
        stratum = str(row["stratum"])

        tag_groups = ["all"]
        tag_groups.append("low_texture" if row.get("is_low_texture") else "textured")
        tag_groups.append("handheld_motion" if row.get("is_handheld_motion") else "static")
        cat = row.get("scene_category")
        if isinstance(cat, str) and cat:
            tag_groups.append(f"category:{cat}")

        for tg in tag_groups:
            buckets[(method, is_oracle, family, stratum, tg)].append(row)

    summary_rows: list[dict[str, Any]] = []
    for (method, is_oracle, family, stratum, tg), group in sorted(buckets.items()):
        out: dict[str, Any] = {
            "method": method,
            "family": family,
            "is_oracle_aligned": is_oracle,
            "stratum": stratum,
            "confidence_level": group[0].get("confidence_level"),
            "depth_range": group[0].get("depth_range"),
            "tag_group": tg,
            "scene_count": len({r["scene_id"] for r in group}),
            "valid_row_count": sum(1 for r in group if r.get("abs_rel") is not None),
            "sparse_count": sum(1 for r in group if r.get("sparse_coverage")),
        }
        for mk in metric_keys:
            vals = [float(r[mk]) for r in group if r.get(mk) is not None and np.isfinite(float(r[mk]))]
            out[f"{mk}_mean"] = _safe_mean(vals)
            out[f"{mk}_median"] = _safe_median(vals)
        summary_rows.append(out)
    return summary_rows


def write_csv_rows(path: str | Path, rows: Sequence[dict[str, Any]]) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        dest.write_text("", encoding="utf-8")
        return dest
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return dest


def write_json_payload(path: str | Path, payload: Any) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest


def plot_method_comparison_2d(
    aggregate_rows: Sequence[dict[str, Any]],
    output_path: str | Path,
    *,
    stratum: str = "conf_ge1_all",
) -> Path | None:
    """Plot AbsRel, RMSE, and delta1 across methods, separating metric vs oracle-aligned."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [
        r
        for r in aggregate_rows
        if r.get("stratum") == stratum
        and r.get("tag_group") == "all"
        and r.get("abs_rel_mean") is not None
    ]
    if not rows:
        return None

    rows.sort(key=lambda r: (bool(r["is_oracle_aligned"]), float(r["abs_rel_mean"])))
    labels = [
        f"{r['method']}\n({'oracle' if r['is_oracle_aligned'] else 'metric'})" for r in rows
    ]
    colors = ["#d97706" if r["is_oracle_aligned"] else "#2563eb" for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    specs = [
        ("abs_rel_mean", "AbsRel (lower better)"),
        ("rmse_mean", "RMSE (m, lower better)"),
        ("delta1_mean", "delta < 1.25 (higher better)"),
    ]
    x = np.arange(len(rows))
    for ax, (key, title) in zip(axes, specs):
        vals = [float(r[key] or 0.0) for r in rows]
        ax.bar(x, vals, color=colors, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"Depth & 3D Benchmark 2D Depth Comparison ({stratum}) — Blue: Zero-Shot Metric | Orange: LiDAR-Aligned")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_stratum_breakdown(
    aggregate_rows: Sequence[dict[str, Any]],
    output_path: str | Path,
) -> Path | None:
    """Plot AbsRel across range (<0.5m vs 0.5-3.0m) and failure-mode tags."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = sorted({str(r["method"]) for r in aggregate_rows})
    if not methods:
        return None

    def _lookup(method: str, stratum: str, tag_group: str) -> float:
        for r in aggregate_rows:
            if r["method"] == method and r["stratum"] == stratum and r["tag_group"] == tag_group:
                val = r.get("abs_rel_mean")
                return float(val) if val is not None else np.nan
        return np.nan

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), constrained_layout=True)
    x = np.arange(len(methods))
    w = 0.35

    near_vals = [_lookup(m, "conf_ge1_near_lt_0_5m", "all") for m in methods]
    mid_vals = [_lookup(m, "conf_ge1_mid_0_5_3_0m", "all") for m in methods]
    ax1.bar(x - w / 2, np.nan_to_num(near_vals, nan=0.0), width=w, label="<0.5m (near)", color="#0d9488")
    ax1.bar(x + w / 2, np.nan_to_num(mid_vals, nan=0.0), width=w, label="0.5-3.0m (mid)", color="#3b82f6")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=25, ha="right", fontsize=8)
    ax1.set_ylabel("AbsRel")
    ax1.set_title("Range Stratification (conf >= 1)")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.25)

    low_tex = [_lookup(m, "conf_ge1_all", "low_texture") for m in methods]
    motion = [_lookup(m, "conf_ge1_all", "handheld_motion") for m in methods]
    ax2.bar(x - w / 2, np.nan_to_num(low_tex, nan=0.0), width=w, label="low_texture", color="#e11d48")
    ax2.bar(x + w / 2, np.nan_to_num(motion, nan=0.0), width=w, label="handheld_motion", color="#f59e0b")
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=25, ha="right", fontsize=8)
    ax2.set_ylabel("AbsRel")
    ax2.set_title("Failure-Mode Stratification (conf >= 1)")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.25)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_method_comparison_3d(
    aggregate_rows: Sequence[dict[str, Any]],
    output_path: str | Path,
    *,
    stratum: str = "conf_ge1_all",
) -> Path | None:
    """Plot 3D Chamfer Distance (L1 m) and F-score @ 0.02m / 0.05m across methods."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [
        r
        for r in aggregate_rows
        if r.get("stratum") == stratum
        and r.get("tag_group") == "all"
        and r.get("chamfer_l1_m_mean") is not None
    ]
    if not rows:
        return None

    rows.sort(key=lambda r: (bool(r["is_oracle_aligned"]), float(r["chamfer_l1_m_mean"])))
    labels = [str(r["method"]) for r in rows]
    x = np.arange(len(rows))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    chamfer = [float(r["chamfer_l1_m_mean"] or 0.0) for r in rows]
    f02 = [float(r.get("fscore_0.020m_mean") or 0.0) for r in rows]
    f05 = [float(r.get("fscore_0.050m_mean") or 0.0) for r in rows]

    ax1.bar(x, chamfer, color="#6366f1")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax1.set_ylabel("Chamfer L1 (m)")
    ax1.set_title("Symmetric Chamfer Distance (lower better)")
    ax1.grid(axis="y", alpha=0.25)

    w = 0.35
    ax2.bar(x - w / 2, f02, width=w, label="tau=0.02m", color="#10b981")
    ax2.bar(x + w / 2, f05, width=w, label="tau=0.05m", color="#059669")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax2.set_ylabel("F-score")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("3D F-score vs LiDAR (higher better)")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.25)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_scene_panels(
    rgb: np.ndarray,
    lidar_depth_m: np.ndarray,
    lidar_conf: np.ndarray,
    predictions: Sequence[tuple[str, np.ndarray, float | None]],
    scene_id: str,
    output_path: str | Path,
) -> Path:
    """Render shared-colorbar RGB + LiDAR + predicted depth maps for one scene."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid_ld = lidar_depth_m[(lidar_conf >= 1) & np.isfinite(lidar_depth_m) & (lidar_depth_m > 0)]
    if valid_ld.size > 0:
        vmin = float(np.percentile(valid_ld, 2))
        vmax = max(float(np.percentile(valid_ld, 98)), vmin + 0.1)
    else:
        vmin, vmax = 0.25, 3.0

    n_panels = 2 + len(predictions)
    fig, axes = plt.subplots(1, n_panels, figsize=(3.6 * n_panels, 3.8), constrained_layout=True)

    axes[0].imshow(rgb)
    axes[0].set_title(f"{scene_id}\nRGB")
    axes[0].axis("off")

    ld_vis = np.where((lidar_conf >= 1) & np.isfinite(lidar_depth_m) & (lidar_depth_m > 0), lidar_depth_m, np.nan)
    cmap = plt.get_cmap("turbo").with_extremes(bad="black")
    im = axes[1].imshow(ld_vis, cmap=cmap, vmin=vmin, vmax=vmax)
    axes[1].set_title("LiDAR GT (conf>=1)")
    axes[1].axis("off")

    for ax, (method, depth_m, abs_rel) in zip(axes[2:], predictions):
        im = ax.imshow(depth_m, cmap="turbo", vmin=vmin, vmax=vmax)
        title = method if abs_rel is None else f"{method}\nAbsRel={abs_rel:.3f}"
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.colorbar(im, ax=list(axes[1:]), shrink=0.82, label="Depth (m)")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out
