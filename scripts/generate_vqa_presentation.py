"""Generate publication/presentation graphics and token/cost summaries for the FocusFusion VQA Benchmark."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from focusfusion_eval.reporting import write_csv_rows, write_json_payload
from focusfusion_vqa.pareto_and_reporting import render_markdown_table

SHARED_FIVE_CELLS = [
    "rgb_only",
    "dff_visual_colormap",
    "dff_metric_prompt",
    "lidar_visual_colormap",
    "lidar_metric_prompt",
]

ALL_SEVEN_CELLS = [
    "rgb_only",
    "dff_visual_colormap",
    "dff_metric_prompt",
    "mono_fm_visual_colormap",
    "mono_fm_metric_prompt",
    "lidar_visual_colormap",
    "lidar_metric_prompt",
]

CELL_SHORT_LABELS = {
    "rgb_only": "RGB Only",
    "dff_visual_colormap": "DfF\nVisual",
    "dff_metric_prompt": "DfF\nMetric",
    "mono_fm_visual_colormap": "Mono-FM\nVisual",
    "mono_fm_metric_prompt": "Mono-FM\nMetric",
    "lidar_visual_colormap": "LiDAR\nVisual",
    "lidar_metric_prompt": "LiDAR\nMetric",
}

CELL_INLINE_LABELS = {
    "rgb_only": "RGB Only",
    "dff_visual_colormap": "DfF Visual",
    "dff_metric_prompt": "DfF Metric",
    "mono_fm_visual_colormap": "Mono-FM Visual",
    "mono_fm_metric_prompt": "Mono-FM Metric",
    "lidar_visual_colormap": "LiDAR Visual",
    "lidar_metric_prompt": "LiDAR Metric",
}

MODEL_DISPLAY_NAMES = {
    "josephnguyencse/SmolVLM2-500M-Video-Instruct-mlx-4bit": "SmolVLM2-500M (iPhone 13 Pro)",
    "tencent/hy4-flash": "Hy4 Flash",
    "z-ai/glm-5.3-flash": "GLM 5.3 Flash",
    "deepseek/deepseek-v4.1-flash-1017": "DeepSeek V4.1 Flash",
    "moonshotai/kimi-k3.1-pro": "Kimi K3.1 Pro",
    "openai/gpt-6-luna": "GPT-6 Luna",
    "openai/gpt-6.1-terra": "GPT-6.1 Terra",
    "openai/gpt-6.2-sol": "GPT-6.2 Sol",
    "anthropic/claude-sonnet-5.5": "Claude Sonnet 5.5",
    "anthropic/claude-opus-5.5": "Claude Opus 5.5",
    "google/gemini-4-hydrogen": "Gemini 4 Hydrogen",
    "google/gemini-4-neon": "Gemini 4 Neon",
}

TEMPLATE_LABELS = {
    "relative_ordinal": "Relative Ordinal",
    "multi_object_ordering": "Multi-Obj Ordering",
    "metric_distance": "Metric Distance",
    "depth_gap": "Depth Gap",
}

ONDEVICE_COLOR = "#059669"
ONDEVICE_DARK = "#065F46"
CLOUD_COLOR = "#2563EB"
CLOUD_DARK = "#1E3A8A"
ACCENT_ORANGE = "#D97706"
MUTED_GRAY = "#64748B"


def _display_model(model_id: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_id, model_id.split("/")[-1])


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _load_cache_reasoning_tokens(cache_dir: Path | None) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    """Map (model_id, scene_id, question_id, ablation_cell) -> OpenRouter cache usage details."""
    out: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    if cache_dir is None or not cache_dir.is_dir():
        return out
    for p in cache_dir.rglob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        mid = d.get("model_id")
        sid = d.get("scene_id")
        qid = d.get("question_id")
        cell = d.get("ablation_cell")
        if mid and sid and qid and cell:
            usage = (d.get("raw_metadata") or {}).get("usage") or {}
            comp_det = usage.get("completion_tokens_details") or {}
            out[(mid, sid, qid, cell)] = {
                "reasoning_tokens": int(comp_det.get("reasoning_tokens") or 0),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or d.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or d.get("total_tokens") or 0),
                "cost_usd": float(usage.get("cost")) if usage.get("cost") is not None else d.get("cost_usd"),
            }
    return out


def _collect_all_prediction_usage(
    preds_paths: list[Path],
    cache_lookup: dict[tuple[str, str, str, str], dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Aggregate consumed tokens and USD cost across ALL executed calls (including ambiguous items)."""
    by_model: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total_calls": 0,
            "completed_calls": 0,
            "failed_calls": 0,
            "visual_tokens": 0,
            "text_tokens": 0,
            "reasoning_tokens": 0,
            "answer_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
            "latencies": [],
        }
    )
    for path in preds_paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            mid = str(r["model_id"])
            if "__unmatched__" in str(r.get("question_id", "")):
                continue
            b = by_model[mid]
            b["total_calls"] += 1
            if r.get("status") == "completed":
                b["completed_calls"] += 1
            else:
                b["failed_calls"] += 1

            vis = int(r.get("visual_tokens") or 0)
            txt = int(r.get("text_tokens") or 0)
            comp = int(r.get("completion_tokens") or 0)
            tot = int(r.get("total_tokens") or (vis + txt + comp))
            cost = float(r.get("cost_usd") or 0.0)

            key = (mid, str(r.get("scene_id")), str(r.get("question_id")), str(r.get("ablation_cell")))
            c_info = cache_lookup.get(key)
            if c_info is not None:
                reas = int(c_info.get("reasoning_tokens") or 0)
            else:
                usage = (r.get("metadata") or {}).get("usage") or {}
                reas = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
            ans_tok = max(0, comp - reas)

            b["visual_tokens"] += vis
            b["text_tokens"] += txt
            b["reasoning_tokens"] += reas
            b["answer_tokens"] += ans_tok
            b["completion_tokens"] += comp
            b["total_tokens"] += tot
            b["cost_usd"] += cost
            if r.get("latency_ms") is not None:
                b["latencies"].append(float(r["latency_ms"]))
    return dict(by_model)


def build_model_summary(
    ablation_rows: list[dict[str, Any]],
    pareto_rows: list[dict[str, Any]],
    usage_by_model: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    pareto_map = {(r["provenance"], r["model_id"], r["ablation_cell"]): r for r in pareto_rows}
    models_meta: dict[str, str] = {}
    cell_acc: dict[tuple[str, str], dict[str, Any]] = {}

    for r in ablation_rows:
        mid = str(r["model_id"])
        prov = str(r["provenance"])
        cell = str(r["ablation_cell"])
        tpl = str(r["template"])
        models_meta[mid] = prov
        if tpl == "all":
            cell_acc[(mid, cell)] = r

    summaries: list[dict[str, Any]] = []
    for mid, prov in sorted(models_meta.items()):
        shared_accs = [
            float(cell_acc[(mid, c)]["overall_accuracy"])
            for c in SHARED_FIVE_CELLS
            if (mid, c) in cell_acc and cell_acc[(mid, c)].get("overall_accuracy") is not None
        ]
        all_accs = [
            (c, float(cell_acc[(mid, c)]["overall_accuracy"]))
            for c in ALL_SEVEN_CELLS
            if (mid, c) in cell_acc and cell_acc[(mid, c)].get("overall_accuracy") is not None
        ]
        best_cell, best_acc = max(all_accs, key=lambda x: x[1]) if all_accs else ("-", 0.0)
        best_shared_cell, best_shared_acc = (
            max(
                [
                    (c, float(cell_acc[(mid, c)]["overall_accuracy"]))
                    for c in SHARED_FIVE_CELLS
                    if (mid, c) in cell_acc and cell_acc[(mid, c)].get("overall_accuracy") is not None
                ],
                key=lambda x: x[1],
            )
            if shared_accs
            else ("-", 0.0)
        )
        rgb_acc = (
            float(cell_acc[(mid, "rgb_only")]["overall_accuracy"])
            if (mid, "rgb_only") in cell_acc and cell_acc[(mid, "rgb_only")].get("overall_accuracy") is not None
            else None
        )
        dff_best = max(
            [
                float(cell_acc[(mid, c)]["overall_accuracy"])
                for c in ("dff_visual_colormap", "dff_metric_prompt")
                if (mid, c) in cell_acc and cell_acc[(mid, c)].get("overall_accuracy") is not None
            ],
            default=None,
        )

        best_mae = cell_acc.get((mid, best_cell), {}).get("mae_m")
        rgb_mae = cell_acc.get((mid, "rgb_only"), {}).get("mae_m")
        u = usage_by_model.get(mid, {})
        lats = u.get("latencies") or []

        eval_tot = sum(int(cell_acc[(mid, c)]["evaluated_count"]) for c, _ in all_accs)
        parse_fail_weighted = (
            sum(
                float(cell_acc[(mid, c)].get("parse_failed_rate") or 0.0)
                * int(cell_acc[(mid, c)]["evaluated_count"])
                for c, _ in all_accs
            )
            / eval_tot
            if eval_tot > 0
            else 0.0
        )

        summaries.append(
            {
                "model_id": mid,
                "display_name": _display_model(mid),
                "provenance": prov,
                "is_ondevice": prov == "device_measured",
                "mean_acc_shared5": float(np.mean(shared_accs)) if shared_accs else None,
                "mean_acc_all": float(np.mean([a for _, a in all_accs])) if all_accs else None,
                "rgb_only_acc": rgb_acc,
                "dff_best_acc": dff_best,
                "best_shared5_cell": best_shared_cell,
                "best_shared5_acc": best_shared_acc,
                "best_cell": best_cell,
                "best_acc": best_acc,
                "rgb_mae_m": float(rgb_mae) if rgb_mae is not None else None,
                "best_mae_m": float(best_mae) if best_mae is not None else None,
                "parse_failed_rate": parse_fail_weighted,
                "total_calls": int(u.get("total_calls", 0)),
                "completed_calls": int(u.get("completed_calls", 0)),
                "failed_calls": int(u.get("failed_calls", 0)),
                "visual_tokens": int(u.get("visual_tokens", 0)),
                "text_tokens": int(u.get("text_tokens", 0)),
                "reasoning_tokens": int(u.get("reasoning_tokens", 0)),
                "answer_tokens": int(u.get("answer_tokens", 0)),
                "completion_tokens": int(u.get("completion_tokens", 0)),
                "total_tokens": int(u.get("total_tokens", 0)),
                "cost_usd": float(u.get("cost_usd", 0.0)),
                "latency_ms_mean": float(np.mean(lats)) if lats else None,
                "latency_ms_median": float(np.median(lats)) if lats else None,
                "best_cell_latency_ms": pareto_map.get((prov, mid, best_cell), {}).get("latency_ms_mean"),
            }
        )
    return summaries


def plot_ablation_matrix(
    ablation_rows: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    cell_acc = {
        (str(r["model_id"]), str(r["ablation_cell"])): r.get("overall_accuracy")
        for r in ablation_rows
        if r["template"] == "all"
    }
    ordered = sorted(
        summaries,
        key=lambda s: (0 if s["is_ondevice"] else 1, -(s["mean_acc_shared5"] or 0.0)),
    )

    cols = ALL_SEVEN_CELLS + ["__mean5__"]
    col_labels = [CELL_SHORT_LABELS[c] for c in ALL_SEVEN_CELLS] + ["Mean\n(5 Shared)"]
    mat = np.full((len(ordered), len(cols)), np.nan, dtype=np.float64)

    for i, s in enumerate(ordered):
        mid = s["model_id"]
        for j, c in enumerate(ALL_SEVEN_CELLS):
            v = cell_acc.get((mid, c))
            if v is not None:
                mat[i, j] = float(v) * 100.0
        if s["mean_acc_shared5"] is not None:
            mat[i, -1] = float(s["mean_acc_shared5"]) * 100.0

    fig, ax = plt.subplots(figsize=(13.8, 7.6))
    cmap = plt.get_cmap("YlGnBu").with_extremes(bad="#E2E8F0")
    vmin = 0.0
    vmax = max(100.0, float(np.nanmax(mat)))
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(col_labels, fontsize=10, fontweight="bold")
    ax.set_yticks(np.arange(len(ordered)))
    ax.set_yticklabels([s["display_name"] for s in ordered], fontsize=10)

    for idx, tick in enumerate(ax.get_yticklabels()):
        if ordered[idx]["is_ondevice"]:
            tick.set_color(ONDEVICE_DARK)
            tick.set_fontweight("bold")
    if any(s["is_ondevice"] for s in ordered):
        ondev_count = sum(1 for s in ordered if s["is_ondevice"])
        ax.axhline(ondev_count - 0.5, color="#0F172A", linewidth=2.0)
    ax.axvline(len(ALL_SEVEN_CELLS) - 0.5, color="#0F172A", linewidth=1.8, linestyle="--")

    for i in range(len(ordered)):
        row_best = np.nanmax(mat[i, : len(ALL_SEVEN_CELLS)])
        for j in range(len(cols)):
            val = mat[i, j]
            if not np.isfinite(val):
                ax.text(j, i, "N/A\n(On-Dev)", ha="center", va="center", color="#64748B", fontsize=8.2)
                continue
            txt_col = "white" if val >= (vmin + 0.58 * (vmax - vmin)) else "#0F172A"
            is_best = j < len(ALL_SEVEN_CELLS) and abs(val - row_best) < 1e-6
            ax.text(
                j,
                i,
                f"{val:.1f}%",
                ha="center",
                va="center",
                color=txt_col,
                fontsize=9.5,
                fontweight="bold" if (is_best or j == len(cols) - 1) else "normal",
            )
            if is_best:
                rect = mpatches.Rectangle(
                    (j - 0.46, i - 0.44),
                    0.92,
                    0.88,
                    fill=False,
                    edgecolor="#F59E0B",
                    linewidth=2.2,
                )
                ax.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label("Overall Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "FocusFusion Spatial Reasoning Benchmark — 7-Cell Ablation Matrix (N = 70 Evaluated Qs / Cell)",
        pad=22,
        fontsize=14,
    )
    ax.text(
        0.5,
        1.015,
        "Gold border highlights each model's peak-performing cell. Mono-FM cells were evaluated on cloud models only.",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.2,
        color=MUTED_GRAY,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ablation_delta_matrix(
    ablation_rows: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    cell_acc = {
        (str(r["model_id"]), str(r["ablation_cell"])): r.get("overall_accuracy")
        for r in ablation_rows
        if r["template"] == "all"
    }
    ordered = sorted(
        summaries,
        key=lambda s: (0 if s["is_ondevice"] else 1, -(s["mean_acc_shared5"] or 0.0)),
    )
    aug_cells = [c for c in ALL_SEVEN_CELLS if c != "rgb_only"]
    mat = np.full((len(ordered), len(aug_cells)), np.nan, dtype=np.float64)

    for i, s in enumerate(ordered):
        mid = s["model_id"]
        base = cell_acc.get((mid, "rgb_only"))
        if base is None:
            continue
        for j, c in enumerate(aug_cells):
            v = cell_acc.get((mid, c))
            if v is not None:
                mat[i, j] = (float(v) - float(base)) * 100.0

    fig, ax = plt.subplots(figsize=(12.6, 7.2))
    lim = max(25.0, float(np.nanmax(np.abs(mat))))
    cmap = plt.get_cmap("RdYlGn").with_extremes(bad="#E2E8F0")
    im = ax.imshow(mat, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")

    ax.set_xticks(np.arange(len(aug_cells)))
    ax.set_xticklabels([CELL_SHORT_LABELS[c] for c in aug_cells], fontsize=10, fontweight="bold")
    ax.set_yticks(np.arange(len(ordered)))
    ax.set_yticklabels(
        [f"{s['display_name']}  (RGB={s['rgb_only_acc']*100:.1f}%)" for s in ordered],
        fontsize=9.5,
    )
    for idx, tick in enumerate(ax.get_yticklabels()):
        if ordered[idx]["is_ondevice"]:
            tick.set_color(ONDEVICE_DARK)
            tick.set_fontweight("bold")
    if any(s["is_ondevice"] for s in ordered):
        ax.axhline(sum(1 for s in ordered if s["is_ondevice"]) - 0.5, color="#0F172A", linewidth=2.0)

    for i in range(len(ordered)):
        for j in range(len(aug_cells)):
            val = mat[i, j]
            if not np.isfinite(val):
                ax.text(j, i, "N/A", ha="center", va="center", color="#64748B", fontsize=8.5)
            else:
                txt_col = "white" if abs(val) > 0.65 * lim else "#0F172A"
                ax.text(j, i, f"{val:+.1f} pp", ha="center", va="center", color=txt_col, fontsize=9.5, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label("Accuracy Gain vs. RGB-Only (percentage points)", fontsize=10, fontweight="bold")
    ax.set_title("Depth Augmentation Lift Over RGB-Only Baseline (Δ Percentage Points)", pad=14, fontsize=14)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_all_models_sorted_widescreen(
    summaries: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Widescreen chart sorted left-to-right from worst to best, colored by On-Device vs. Cloud."""
    ordered = sorted(summaries, key=lambda s: (s["mean_acc_shared5"] or 0.0))

    fig, ax = plt.subplots(figsize=(16.5, 7.2))
    x = np.arange(len(ordered))
    means = [float(s["mean_acc_shared5"] or 0.0) * 100.0 for s in ordered]
    bests = [float(s["best_acc"] or 0.0) * 100.0 for s in ordered]
    rgbs = [float(s["rgb_only_acc"] or 0.0) * 100.0 for s in ordered]
    colors = [ONDEVICE_COLOR if s["is_ondevice"] else CLOUD_COLOR for s in ordered]

    ax.bar(x, means, width=0.58, color=colors, alpha=0.88, zorder=3)

    for idx, (rgb_v, mean_v, best_v, s) in enumerate(zip(rgbs, means, bests, ordered)):
        lo = min(rgb_v, mean_v)
        hi = max(best_v, mean_v)
        ax.plot([idx, idx], [lo, hi], color="#334155", linewidth=1.6, alpha=0.65, zorder=4)
        ax.scatter(idx, rgb_v, color="white", edgecolors="#0F172A", s=55, linewidth=1.5, zorder=5)
        ax.scatter(idx, best_v, color="#F59E0B", edgecolors="#0F172A", marker="D", s=60, linewidth=1.2, zorder=6)

        ax.text(
            idx,
            best_v + 2.2,
            f"Peak\n{best_v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#92400E",
            fontweight="bold",
        )
        # Put mean percentage cleanly inside the bar if tall enough, otherwise just right of stem
        if mean_v >= 28.0:
            ax.text(
                idx,
                mean_v * 0.48,
                f"{mean_v:.1f}%",
                ha="center",
                va="center",
                fontsize=9.0,
                color="white",
                fontweight="bold",
                zorder=7,
            )

    ax.set_xticks(x)
    xlabels = [
        s["display_name"].replace(" (iPhone 13 Pro)", "\n(iPhone 13 Pro)")
        for s in ordered
    ]
    ax.set_xticklabels(xlabels, rotation=20, ha="right", fontsize=9.8)
    for idx, tick in enumerate(ax.get_xticklabels()):
        if ordered[idx]["is_ondevice"]:
            tick.set_color(ONDEVICE_DARK)
            tick.set_fontweight("bold")

    ax.set_ylim(0, 118)
    ax.set_ylabel("Overall VQA Accuracy (% across N = 70 evaluated Qs/cell)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "All Models Performance Leaderboard — Sorted Worst to Best (On-Device vs. Cloud OpenRouter)",
        pad=32,
        fontsize=14.5,
    )
    ax.grid(axis="y", alpha=0.28, linestyle="--", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        mpatches.Patch(color=ONDEVICE_COLOR, label="On-Device (iPhone 13 Pro — 5-Cell Mean)"),
        mpatches.Patch(color=CLOUD_COLOR, label="Cloud API (OpenRouter — 5-Cell Mean)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#0F172A", markersize=7.5, label="RGB-Only Baseline"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#F59E0B", markeredgecolor="#0F172A", markersize=7.5, label="Peak Ablation Cell (LiDAR Metric)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=4,
        frameon=True,
        framealpha=0.95,
        fontsize=9.2,
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_best_ondevice_vs_best_cloud(
    ablation_rows: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    ondev_list = [s for s in summaries if s["is_ondevice"]]
    cloud_list = [s for s in summaries if not s["is_ondevice"]]
    best_ondev = max(ondev_list, key=lambda s: (s["best_acc"], s["mean_acc_shared5"] or 0.0))
    best_cloud = max(cloud_list, key=lambda s: (s["best_acc"], s["mean_acc_shared5"] or 0.0))

    tpl_lookup = {
        (str(r["model_id"]), str(r["ablation_cell"]), str(r["template"])): r
        for r in ablation_rows
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.8), gridspec_kw={"width_ratios": [1.15, 0.95]})

    categories = [
        ("RGB-Only", "rgb_only", "all"),
        ("Best DfF", None, "all"),
        ("Peak Cell\n(Overall)", None, "all"),
        ("Ordinal\n(Peak)", None, "relative_ordinal"),
        ("Ordering\n(Peak)", None, "multi_object_ordering"),
        ("Metric Dist\n(Peak)", None, "metric_distance"),
        ("Depth Gap\n(Peak)", None, "depth_gap"),
    ]

    def _val_for(s: dict[str, Any], cat_idx: int) -> float:
        mid = s["model_id"]
        if cat_idx == 0:
            return float(s["rgb_only_acc"] or 0.0) * 100.0
        if cat_idx == 1:
            return float(s["dff_best_acc"] or 0.0) * 100.0
        if cat_idx == 2:
            return float(s["best_acc"] or 0.0) * 100.0
        tpl = categories[cat_idx][2]
        row = tpl_lookup.get((mid, s["best_cell"], tpl), {})
        return float(row.get("overall_accuracy") or 0.0) * 100.0

    x = np.arange(len(categories))
    w = 0.37
    on_vals = [_val_for(best_ondev, i) for i in range(len(categories))]
    cl_vals = [_val_for(best_cloud, i) for i in range(len(categories))]

    b1 = ax1.bar(
        x - w / 2,
        on_vals,
        w,
        color=ONDEVICE_COLOR,
        label=f"Best On-Device: {best_ondev['display_name']} (Peak: {CELL_INLINE_LABELS[best_ondev['best_cell']]})",
    )
    b2 = ax1.bar(
        x + w / 2,
        cl_vals,
        w,
        color=CLOUD_COLOR,
        label=f"Best Cloud: {best_cloud['display_name']} (Peak: {CELL_INLINE_LABELS[best_cloud['best_cell']]})",
    )
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.4,
                f"{h:.0f}%" if abs(h - round(h)) < 0.05 else f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in categories], fontsize=9.2)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("Accuracy Breakdown by Condition & Task Template", fontsize=12.2, pad=10)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True, framealpha=0.95)

    metrics_info = [
        ("Peak Cell Accuracy", best_ondev["best_acc"] * 100.0, best_cloud["best_acc"] * 100.0, "{:.1f}%"),
        ("5-Cell Mean Accuracy", (best_ondev["mean_acc_shared5"] or 0.0) * 100.0, (best_cloud["mean_acc_shared5"] or 0.0) * 100.0, "{:.1f}%"),
        ("RGB-Only Accuracy", (best_ondev["rgb_only_acc"] or 0.0) * 100.0, (best_cloud["rgb_only_acc"] or 0.0) * 100.0, "{:.1f}%"),
        ("Peak Cell Metric MAE", best_ondev["best_mae_m"] or 0.0, best_cloud["best_mae_m"] or 0.0, "{:.3f} m"),
        ("Mean Latency / Query", (best_ondev["latency_ms_mean"] or 0.0) / 1000.0, (best_cloud["latency_ms_mean"] or 0.0) / 1000.0, "{:.2f} s"),
        ("Mean Tokens / Query", best_ondev["total_tokens"] / max(1, best_ondev["total_calls"]), best_cloud["total_tokens"] / max(1, best_cloud["total_calls"]), "{:,.0f} tok"),
        ("Total Run API Cost", best_ondev["cost_usd"], best_cloud["cost_usd"], "${:.2f}"),
    ]

    ax2.axis("off")
    ax2.set_title("Systems, Token & Cost Scorecard", fontsize=12.2, pad=10)

    table_rows = [[label, fmt.format(v_on), fmt.format(v_cl)] for label, v_on, v_cl, fmt in metrics_info]
    tbl = ax2.table(
        cellText=table_rows,
        colLabels=["Metric", f"Best On-Device\n({best_ondev['display_name']})", f"Best Cloud\n({best_cloud['display_name']})"],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10.0)
    tbl.scale(1.0, 2.25)

    for (row_i, col_i), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if row_i == 0:
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor(ONDEVICE_DARK if col_i == 1 else (CLOUD_DARK if col_i == 2 else "#1E293B"))
        else:
            cell.set_facecolor("#F8FAFC" if row_i % 2 == 1 else "white")
            if col_i == 0:
                cell.set_text_props(weight="bold", color="#0F172A")
            elif col_i == 1:
                cell.set_text_props(color=ONDEVICE_DARK, weight="bold")
            elif col_i == 2:
                cell.set_text_props(color=CLOUD_DARK, weight="bold")

    fig.suptitle(
        "Best On-Device (iPhone 13 Pro) vs. Best Cloud Frontier VLM (Tie-Broken by 5-Cell Mean)",
        fontsize=14.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_tokens_and_cost(
    summaries: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    ordered = sorted(summaries, key=lambda s: s["total_tokens"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 7.2))

    y = np.arange(len(ordered))
    vis = np.array([s["visual_tokens"] / 1e6 for s in ordered])
    txt = np.array([s["text_tokens"] / 1e6 for s in ordered])
    reas = np.array([s["reasoning_tokens"] / 1e6 for s in ordered])
    ans = np.array([s["answer_tokens"] / 1e6 for s in ordered])

    ax1.barh(y, vis, height=0.62, color="#3B82F6", label="Visual Tokens")
    ax1.barh(y, txt, left=vis, height=0.62, color="#93C5FD", label="Text Prompt Tokens")
    ax1.barh(y, reas, left=vis + txt, height=0.62, color="#F59E0B", label="Reasoning Tokens")
    ax1.barh(y, ans, left=vis + txt + reas, height=0.62, color="#10B981", label="Answer Tokens")

    totals = vis + txt + reas + ans
    for idx, (tot_m, s) in enumerate(zip(totals, ordered)):
        cost_txt = "Local ($0)" if s["is_ondevice"] else f"${s['cost_usd']:.2f}"
        ax1.text(tot_m + 0.025, idx, f"{tot_m:.2f}M tok  ({cost_txt})", va="center", fontsize=8.8, color="#1E293B")

    ax1.set_yticks(y)
    ax1.set_yticklabels([s["display_name"] for s in ordered], fontsize=9.8)
    for idx, tick in enumerate(ax1.get_yticklabels()):
        if ordered[idx]["is_ondevice"]:
            tick.set_color(ONDEVICE_DARK)
            tick.set_fontweight("bold")
    ax1.set_xlim(0, max(totals) * 1.38)
    ax1.set_xlabel("Total Consumed Tokens (Millions)", fontsize=10.5, fontweight="bold")
    ax1.set_title("Token Anatomy & Total Spend (All 553 Cloud / 680 On-Device Calls)", fontsize=12.2)
    ax1.grid(axis="x", alpha=0.25, linestyle="--")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8.8, frameon=True)

    # Panel 2: Cost (USD) vs. 5-Cell Mean Accuracy (clean vertical separation + peak callout)
    label_offsets = {
        "SmolVLM2-500M (iPhone 13 Pro)": (10, -4),
        "GLM 5.3 Flash": (12, -16),
        "GPT-6 Luna": (10, 14),
        "Hy4 Flash": (10, -10),
        "DeepSeek V4.1 Flash": (10, 6),
        "GPT-6.1 Terra": (-20, -28),
        "GPT-6.2 Sol": (-45, 18),
        "Claude Sonnet 5.5": (10, -14),
        "Kimi K3.1 Pro": (10, -8),
        "Gemini 4 Hydrogen": (8, -18),
        "Claude Opus 5.5": (-20, 14),
        "Gemini 4 Neon": (-75, 12),
    }

    for s in summaries:
        cost = s["cost_usd"]
        mean_acc = float(s["mean_acc_shared5"] or 0.0) * 100.0
        col = ONDEVICE_COLOR if s["is_ondevice"] else CLOUD_COLOR
        marker = "o" if s["is_ondevice"] else "s"
        ax2.scatter(cost, mean_acc, c=col, marker=marker, s=110, edgecolors="#0F172A", linewidths=1.0, zorder=4)
        dx, dy = label_offsets.get(s["display_name"], (6, 4))
        short = s["display_name"].replace(" (iPhone 13 Pro)", " (On-Device)")
        ax2.annotate(
            f"{short}\n({mean_acc:.1f}% mean, ${cost:.2f})",
            (cost, mean_acc),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.0,
            color=ONDEVICE_DARK if s["is_ondevice"] else "#1E293B",
            fontweight="bold" if s["is_ondevice"] else "normal",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=0, shrinkB=4),
        )

    pts = sorted([(s["cost_usd"], float(s["mean_acc_shared5"] or 0.0) * 100.0) for s in summaries], key=lambda t: (t[0], -t[1]))
    frontier = []
    best_y = -1.0
    for cx, cy in pts:
        if cy > best_y:
            frontier.append((cx, cy))
            best_y = cy
    if len(frontier) >= 2:
        ax2.plot([p[0] for p in frontier], [p[1] for p in frontier], linestyle="--", color="#DC2626", linewidth=1.6, alpha=0.8, label="Cost–Accuracy Pareto Frontier")

    ax2.set_xlabel("Total API Cost for 553 Calls (USD, $0 = On-Device)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Mean Accuracy Across 5 Shared Cells (%)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(28, 74)
    ax2.set_xlim(-0.4, max(s["cost_usd"] for s in summaries) * 1.15)
    ax2.set_title("5-Cell Mean Accuracy vs. Benchmark Run Cost (USD)", fontsize=12.2)
    ax2.grid(True, alpha=0.25, linestyle="--")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_representation_and_depth_effect(
    ablation_rows: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    cell_acc = {
        (str(r["model_id"]), str(r["ablation_cell"])): float(r["overall_accuracy"]) * 100.0
        for r in ablation_rows
        if r["template"] == "all" and r.get("overall_accuracy") is not None
    }
    ondev = next(s for s in summaries if s["is_ondevice"])
    cloud = [s for s in summaries if not s["is_ondevice"]]
    top_mean_cloud = max(cloud, key=lambda s: (s["mean_acc_shared5"] or 0.0))

    groups = [
        ("On-Device\nSmolVLM2-500M", lambda c: cell_acc.get((ondev["model_id"], c))),
        (
            "Cloud Mean\n(11 OpenRouter Models)",
            lambda c: float(np.mean([cell_acc[(s["model_id"], c)] for s in cloud if (s["model_id"], c) in cell_acc])),
        ),
        (f"Top Cloud Mean\n({top_mean_cloud['display_name']})", lambda c: cell_acc.get((top_mean_cloud["model_id"], c))),
    ]

    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(14.8, 6.4))

    series = [
        ("rgb_only", "RGB Only", "#64748B"),
        ("dff_visual_colormap", "DfF Visual Colormap", "#93C5FD"),
        ("dff_metric_prompt", "DfF Metric Prompt", "#2563EB"),
        ("mono_fm_visual_colormap", "Mono-FM Visual Colormap", "#FCD34D"),
        ("mono_fm_metric_prompt", "Mono-FM Metric Prompt", "#D97706"),
        ("lidar_visual_colormap", "LiDAR Visual Colormap", "#6EE7B7"),
        ("lidar_metric_prompt", "LiDAR Metric Prompt", "#059669"),
    ]
    w = 0.115
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2.0) * w

    for idx, (cell, lbl, col) in enumerate(series):
        vals = []
        for _, getter in groups:
            v = getter(cell)
            vals.append(v if v is not None else 0.0)
        bars = ax.bar(x + offsets[idx], vals, w * 0.92, color=col)
        for bar, (_, getter) in zip(bars, groups):
            v = getter(cell)
            if v is not None:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.1, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
            else:
                bar.set_visible(False)

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Overall Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Effect of Depth Source & Representation Across On-Device and Cloud VLMs", fontsize=13.5, pad=46)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [mpatches.Patch(color=col, label=lbl) for _, lbl, col in series]
    ax.legend(
        handles=legend_handles,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        fontsize=8.8,
        frameon=True,
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_template_breakdown(
    ablation_rows: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    tpl_acc = {
        (str(r["model_id"]), str(r["ablation_cell"]), str(r["template"])): float(r["overall_accuracy"]) * 100.0
        for r in ablation_rows
        if r.get("overall_accuracy") is not None
    }
    ondev = next(s for s in summaries if s["is_ondevice"])
    cloud = [s for s in summaries if not s["is_ondevice"]]
    best_cloud = max(cloud, key=lambda s: (s["best_acc"], s["mean_acc_shared5"] or 0.0))

    templates = ["relative_ordinal", "multi_object_ordering", "metric_distance", "depth_gap"]
    regimes = [
        ("On-Device RGB", lambda t: tpl_acc.get((ondev["model_id"], "rgb_only", t)), "#94A3B8"),
        ("On-Device DfF Metric", lambda t: tpl_acc.get((ondev["model_id"], "dff_metric_prompt", t)), "#34D399"),
        ("On-Device LiDAR Metric", lambda t: tpl_acc.get((ondev["model_id"], "lidar_metric_prompt", t)), "#059669"),
        (
            "Cloud Mean RGB",
            lambda t: float(np.mean([tpl_acc[(s["model_id"], "rgb_only", t)] for s in cloud if (s["model_id"], "rgb_only", t) in tpl_acc])),
            "#93C5FD",
        ),
        (
            "Cloud Mean DfF Metric",
            lambda t: float(np.mean([tpl_acc[(s["model_id"], "dff_metric_prompt", t)] for s in cloud if (s["model_id"], "dff_metric_prompt", t) in tpl_acc])),
            "#2563EB",
        ),
        (
            f"Best Cloud ({best_cloud['display_name']}, {CELL_INLINE_LABELS[best_cloud['best_cell']]})",
            lambda t: tpl_acc.get((best_cloud["model_id"], best_cloud["best_cell"], t)),
            "#1E3A8A",
        ),
    ]

    fig, ax = plt.subplots(figsize=(14.8, 6.5))
    x = np.arange(len(templates))
    w = 0.13
    offsets = (np.arange(len(regimes)) - (len(regimes) - 1) / 2.0) * w

    for idx, (lbl, getter, col) in enumerate(regimes):
        vals = [float(getter(t) or 0.0) for t in templates]
        bars = ax.bar(x + offsets[idx], vals, w * 0.92, color=col, label=lbl)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.1, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([TEMPLATE_LABELS[t] for t in templates], fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Spatial Reasoning Accuracy by Task Template: RGB Fails Metric Scale; Depth Signals Rescue It", fontsize=13.5, pad=46)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=8.8, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_accuracy_vs_latency_pareto(
    summaries: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(13.5, 6.6))

    offsets = {
        "SmolVLM2-500M (iPhone 13 Pro)": (12, -6),
        "GLM 5.3 Flash": (10, 12),
        "DeepSeek V4.1 Flash": (12, -6),
        "Claude Sonnet 5.5": (-108, -10),
        "GPT-6.2 Sol": (-72, 18),
        "GPT-6 Luna": (12, -10),
        "Kimi K3.1 Pro": (12, -8),
        "Gemini 4 Hydrogen": (10, -32),
        "Hy4 Flash": (12, -8),
        "Claude Opus 5.5": (-32, 22),
        "GPT-6.1 Terra": (12, -8),
        "Gemini 4 Neon": (-76, -34),
    }

    for s in summaries:
        lat_s = (s["latency_ms_mean"] or 0.0) / 1000.0
        mean_acc = float(s["mean_acc_shared5"] or 0.0) * 100.0
        col = ONDEVICE_COLOR if s["is_ondevice"] else CLOUD_COLOR
        marker = "o" if s["is_ondevice"] else "s"
        ax.scatter(lat_s, mean_acc, c=col, marker=marker, s=120, edgecolors="#0F172A", linewidths=1.1, zorder=4)
        dx, dy = offsets.get(s["display_name"], (6, 4))
        ax.annotate(
            f"{s['display_name'].replace(' (iPhone 13 Pro)', '')}\n({mean_acc:.1f}%, {lat_s:.1f}s)",
            (lat_s, mean_acc),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.3,
            color=ONDEVICE_DARK if s["is_ondevice"] else "#1E293B",
            fontweight="bold" if s["is_ondevice"] else "normal",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8, shrinkA=0, shrinkB=5),
            zorder=5,
        )

    pts = sorted([((s["latency_ms_mean"] or 0.0) / 1000.0, float(s["mean_acc_shared5"] or 0.0) * 100.0) for s in summaries], key=lambda t: (t[0], -t[1]))
    frontier = []
    best_y = -1.0
    for lx, ly in pts:
        if ly > best_y:
            frontier.append((lx, ly))
            best_y = ly
    if len(frontier) >= 2:
        ax.plot([p[0] for p in frontier], [p[1] for p in frontier], linestyle="--", color="#DC2626", linewidth=1.6, alpha=0.8, label="Latency–Accuracy Pareto Frontier")

    ax.set_xlabel("Mean End-to-End Latency per Query (seconds, lower is better)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("5-Cell Mean Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(28, 74)
    ax.set_xlim(0, max((s["latency_ms_mean"] or 0.0) / 1000.0 for s in summaries) * 1.12)
    ax.set_title("Speed vs. Spatial Accuracy Pareto Frontier (On-Device iPhone 13 Pro vs. Cloud APIs)", fontsize=13.5, pad=12)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [
        mpatches.Patch(color=ONDEVICE_COLOR, label="On-Device (iPhone 13 Pro)"),
        mpatches.Patch(color=CLOUD_COLOR, label="Cloud API (OpenRouter)"),
        plt.Line2D([0], [0], linestyle="--", color="#DC2626", lw=1.6, label="Latency–Accuracy Pareto Frontier"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=9.2, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate FocusFusion presentation graphics and token/cost summaries.")
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--predictions", nargs="+", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    _setup_style()
    ablation_rows = json.loads((args.report_dir / "ablation_summary.json").read_text(encoding="utf-8"))
    pareto_rows = json.loads((args.report_dir / "pareto_summary.json").read_text(encoding="utf-8"))
    cache_lookup = _load_cache_reasoning_tokens(args.cache_dir)
    usage_by_model = _collect_all_prediction_usage(args.predictions, cache_lookup)
    summaries = build_model_summary(ablation_rows, pareto_rows, usage_by_model)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    table_rows = sorted(summaries, key=lambda s: -(s["mean_acc_shared5"] or 0.0))
    write_csv_rows(args.out_dir / "model_summary_and_tokens.csv", table_rows)
    write_json_payload(args.out_dir / "model_summary_and_tokens.json", table_rows)

    cols = [
        ("display_name", "Model", "str"),
        ("provenance", "Tier", "str"),
        ("rgb_only_acc", "RGB Acc", ".3f"),
        ("mean_acc_shared5", "Mean5 Acc", ".3f"),
        ("best_cell", "Peak Cell", "str"),
        ("best_acc", "Peak Acc", ".3f"),
        ("best_mae_m", "Peak MAE (m)", ".3f"),
        ("latency_ms_mean", "Lat Mean (ms)", ".0f"),
        ("visual_tokens", "Vis Tok", "d"),
        ("text_tokens", "Txt Tok", "d"),
        ("reasoning_tokens", "Reas Tok", "d"),
        ("answer_tokens", "Ans Tok", "d"),
        ("total_tokens", "Total Tok", "d"),
        ("cost_usd", "Cost ($)", ".4f"),
    ]
    md = "# Model Performance, Token Consumption & Cost Summary\n\n" + render_markdown_table(table_rows, cols)
    (args.out_dir / "model_summary_and_tokens.md").write_text(md, encoding="utf-8")

    plots = [
        plot_ablation_matrix(ablation_rows, summaries, args.out_dir / "01_ablation_matrix_heatmap.png"),
        plot_ablation_delta_matrix(ablation_rows, summaries, args.out_dir / "02_ablation_delta_vs_rgb.png"),
        plot_all_models_sorted_widescreen(summaries, args.out_dir / "03_all_models_sorted_widescreen.png"),
        plot_best_ondevice_vs_best_cloud(ablation_rows, summaries, args.out_dir / "04_best_ondevice_vs_best_cloud.png"),
        plot_tokens_and_cost(summaries, args.out_dir / "05_tokens_and_cost_breakdown.png"),
        plot_representation_and_depth_effect(ablation_rows, summaries, args.out_dir / "06_representation_and_depth_effect.png"),
        plot_template_breakdown(ablation_rows, summaries, args.out_dir / "07_accuracy_by_question_template.png"),
        plot_accuracy_vs_latency_pareto(summaries, args.out_dir / "08_accuracy_vs_latency_pareto.png"),
    ]
    for p in plots:
        print(f"Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
