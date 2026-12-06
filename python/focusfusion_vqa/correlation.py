"""Depth & 3D Benchmark depth-error to Spatial Reasoning Benchmark correlation analyzer."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import stats

from focusfusion_eval.metrics_2d import compute_depth_2d_metrics
from focusfusion_eval.reporting import write_csv_rows, write_json_payload

from .ground_truth import sample_depth_patch
from .pareto_and_reporting import render_markdown_table
from .parser_and_scorer import ScoredPrediction
from .scene_io import VQASceneAssets
from .schemas import DepthSource, RepresentationType


@dataclass(frozen=True)
class CorrelationAnalysisResult:
    """Artifacts produced by `run_track_b_correlation`."""

    summary_csv: Path
    summary_json: Path
    quantile_csv: Path
    report_md: Path
    plot_path: Path | None
    joined_rows_count: int


def compute_scene_and_marker_depth_errors(
    scenes_by_id: dict[str, VQASceneAssets],
    *,
    min_confidence: int = 2,
    min_depth_m: float = 0.05,
    max_depth_m: float = 20.0,
) -> tuple[dict[tuple[str, str], dict[str, float | None]], dict[tuple[str, str, int], dict[str, float | None]]]:
    """Compute scene- and marker-level Depth & 3D Benchmark errors (`dff`, `mono_fm`) vs high-confidence LiDAR."""
    scene_errors: dict[tuple[str, str], dict[str, float | None]] = {}
    marker_errors: dict[tuple[str, str, int], dict[str, float | None]] = {}

    for scene_id, assets in scenes_by_id.items():
        if assets.lidar_projected_depth_m is None or assets.lidar_projected_conf is None:
            continue
        gt_map = assets.lidar_projected_depth_m
        conf_map = assets.lidar_projected_conf
        valid_mask = (
            (conf_map >= min_confidence)
            & np.isfinite(gt_map)
            & (gt_map >= min_depth_m)
            & (gt_map <= max_depth_m)
        )

        for source, pred_map in (
            (DepthSource.DFF.value, assets.dff_depth_m),
            (DepthSource.MONO_FM.value, assets.mono_fm_depth_m),
        ):
            if pred_map is None:
                continue
            m2d = compute_depth_2d_metrics(
                pred_map,
                gt_map,
                valid_mask,
                stratum=f"conf>={min_confidence}",
                confidence_level=f"conf>={min_confidence}",
                depth_range="all",
                min_stratum_pixels=1,
            )
            scene_errors[(scene_id, source)] = {
                "depth_rmse_m": m2d.rmse,
                "depth_mae_m": m2d.mae,
                "depth_abs_rel": m2d.abs_rel,
            }

            if assets.som is not None:
                for marker in assets.som.markers:
                    gt_patch = sample_depth_patch(
                        gt_map,
                        marker.normalized_xy,
                        marker.patch_radius,
                        assets.som.reference_width,
                        assets.som.reference_height,
                        confidence=conf_map,
                        min_confidence=min_confidence,
                        min_depth_m=min_depth_m,
                        max_depth_m=max_depth_m,
                    )
                    pred_patch = sample_depth_patch(
                        pred_map,
                        marker.normalized_xy,
                        marker.patch_radius,
                        assets.som.reference_width,
                        assets.som.reference_height,
                        confidence=None,
                        min_depth_m=min_depth_m,
                        max_depth_m=max_depth_m,
                    )
                    if gt_patch is not None and pred_patch is not None:
                        abs_err = abs(pred_patch.median_m - gt_patch.median_m)
                        rel_err = abs_err / gt_patch.median_m if gt_patch.median_m > 0 else None
                    else:
                        abs_err = None
                        rel_err = None
                    marker_errors[(scene_id, source, marker.id)] = {
                        "marker_depth_abs_err_m": abs_err,
                        "marker_depth_rel_err": rel_err,
                    }

    return scene_errors, marker_errors


def load_track_b_manifest_errors(
    manifest_path: str | Path,
    *,
    method_to_source: dict[str, str] | None = None,
    stratum: str = "conf_ge1_all",
) -> dict[tuple[str, str], dict[str, float | None]]:
    """Load precomputed Depth & 3D Benchmark `per_scene_metrics.csv` or `.json` into a lookup."""
    src = Path(manifest_path)
    mapping = method_to_source or {
        "classical_dff": DepthSource.DFF.value,
        "dff": DepthSource.DFF.value,
        "depth_pro": DepthSource.MONO_FM.value,
        "depth_anything_v2_large": DepthSource.MONO_FM.value,
        "depth_anything_v2_small": DepthSource.MONO_FM.value,
        "mono_fm": DepthSource.MONO_FM.value,
    }
    if src.suffix == ".json":
        raw_rows = json.loads(src.read_text(encoding="utf-8"))
    else:
        with src.open(encoding="utf-8") as f:
            raw_rows = list(csv.DictReader(f))

    out: dict[tuple[str, str], dict[str, float | None]] = {}
    for r in raw_rows:
        if r.get("stratum") and r["stratum"] != stratum:
            continue
        method = str(r.get("method", ""))
        depth_src = mapping.get(method)
        if depth_src is None:
            continue
        scene_id = str(r["scene_id"])
        out[(scene_id, depth_src)] = {
            "depth_rmse_m": float(r["rmse"]) if r.get("rmse") not in (None, "") else None,
            "depth_mae_m": float(r["mae"]) if r.get("mae") not in (None, "") else None,
            "depth_abs_rel": float(r["abs_rel"]) if r.get("abs_rel") not in (None, "") else None,
        }
    return out


def _safe_correlations(xs: Sequence[float], ys: Sequence[float]) -> dict[str, float | int | None]:
    n = len(xs)
    if n < 3:
        return {
            "n": n,
            "pearson_r": None,
            "pearson_p": None,
            "spearman_rho": None,
            "spearman_p": None,
        }
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    if np.std(x_arr) < 1e-12 or np.std(y_arr) < 1e-12:
        return {
            "n": n,
            "pearson_r": None,
            "pearson_p": None,
            "spearman_rho": None,
            "spearman_p": None,
        }
    pr, pp = stats.pearsonr(x_arr, y_arr)
    sr, sp = stats.spearmanr(x_arr, y_arr)
    return {
        "n": n,
        "pearson_r": float(pr) if math.isfinite(float(pr)) else None,
        "pearson_p": float(pp) if math.isfinite(float(pp)) else None,
        "spearman_rho": float(sr) if math.isfinite(float(sr)) else None,
        "spearman_p": float(sp) if math.isfinite(float(sp)) else None,
    }


def _compute_quantile_rows(
    joined_rows: Sequence[dict[str, Any]],
    *,
    n_quantiles: int = 4,
) -> list[dict[str, Any]]:
    valid = [
        r
        for r in joined_rows
        if r.get("depth_rmse_m") is not None and r.get("vqa_accuracy") is not None
    ]
    if not valid:
        return []

    by_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in valid:
        by_group[(str(r["depth_source"]), str(r["representation"]))].append(r)
        by_group[("all", str(r["representation"]))].append(r)
        by_group[(str(r["depth_source"]), "all")].append(r)
        by_group[("all", "all")].append(r)

    q_rows: list[dict[str, Any]] = []
    for (d_src, rep), items in sorted(by_group.items()):
        rmses = np.asarray([float(x["depth_rmse_m"]) for x in items], dtype=np.float64)
        k = min(n_quantiles, len(items))
        if k <= 1 or np.allclose(rmses, rmses[0]):
            buckets = [items]
            labels = ["Q1"]
        else:
            order = np.argsort(rmses, kind="mergesort")
            splits = np.array_split(order, k)
            buckets = [[items[int(idx)] for idx in sp] for sp in splits if len(sp) > 0]
            labels = [f"Q{i + 1}" for i in range(len(buckets))]

        for q_lbl, bkt in zip(labels, buckets):
            b_rmses = [float(x["depth_rmse_m"]) for x in bkt]
            b_accs = [float(x["vqa_accuracy"]) for x in bkt]
            b_maes = [float(x["vqa_mae_m"]) for x in bkt if x.get("vqa_mae_m") is not None]
            q_rows.append(
                {
                    "depth_source": d_src,
                    "representation": rep,
                    "quantile": q_lbl,
                    "sample_count": len(bkt),
                    "depth_rmse_min_m": float(min(b_rmses)),
                    "depth_rmse_max_m": float(max(b_rmses)),
                    "depth_rmse_mean_m": float(np.mean(b_rmses)),
                    "vqa_accuracy_mean": float(np.mean(b_accs)),
                    "vqa_mae_mean_m": float(np.mean(b_maes)) if b_maes else None,
                }
            )
    return q_rows


def run_track_b_correlation(
    scored: Sequence[ScoredPrediction],
    scenes_by_id: dict[str, VQASceneAssets],
    output_dir: str | Path,
    *,
    track_b_manifest_path: str | Path | None = None,
    min_confidence: int = 2,
    n_quantiles: int = 4,
) -> CorrelationAnalysisResult:
    """Join Depth & 3D Benchmark errors with Spatial Reasoning Benchmark performance and emit reports."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    scene_errs, marker_errs = compute_scene_and_marker_depth_errors(
        scenes_by_id, min_confidence=min_confidence
    )
    if track_b_manifest_path is not None:
        manifest_errs = load_track_b_manifest_errors(track_b_manifest_path)
        for key, vals in manifest_errs.items():
            scene_errs.setdefault(key, vals)

    # Aggregate evaluated Spatial Reasoning Benchmark predictions per (provenance, model_id, scene_id, depth_source, representation)
    grouped: dict[tuple[str, str, str, str, str], list[ScoredPrediction]] = defaultdict(list)
    for item in scored:
        if not item.is_evaluated:
            continue
        p = item.prediction
        if p.depth_source not in (DepthSource.DFF, DepthSource.MONO_FM):
            continue
        if p.representation not in (
            RepresentationType.VISUAL_COLORMAP,
            RepresentationType.METRIC_PROMPT,
        ):
            continue
        grouped[
            (
                p.provenance.value,
                p.model_id,
                p.scene_id,
                p.depth_source.value,
                p.representation.value,
            )
        ].append(item)

    joined_rows: list[dict[str, Any]] = []
    for (prov, model_id, scene_id, d_src, rep), items in sorted(grouped.items()):
        err_info = scene_errs.get((scene_id, d_src))
        if err_info is None or err_info.get("depth_rmse_m") is None:
            continue

        correct_vals = [1.0 if x.is_correct else 0.0 for x in items if x.is_correct is not None]
        if not correct_vals:
            continue
        vqa_maes = [float(x.abs_error_m) for x in items if x.abs_error_m is not None]

        # Also collect per-marker patch error mean across items in this group when available
        m_patch_errs = []
        for x in items:
            for mid in x.question.marker_ids:
                me = marker_errs.get((scene_id, d_src, mid))
                if me and me.get("marker_depth_abs_err_m") is not None:
                    m_patch_errs.append(float(me["marker_depth_abs_err_m"]))

        joined_rows.append(
            {
                "provenance": prov,
                "model_id": model_id,
                "scene_id": scene_id,
                "depth_source": d_src,
                "representation": rep,
                "depth_rmse_m": err_info["depth_rmse_m"],
                "depth_mae_m": err_info["depth_mae_m"],
                "depth_abs_rel": err_info["depth_abs_rel"],
                "marker_depth_mae_m": float(np.mean(m_patch_errs)) if m_patch_errs else None,
                "vqa_accuracy": float(np.mean(correct_vals)),
                "vqa_mae_m": float(np.mean(vqa_maes)) if vqa_maes else None,
                "evaluated_items": len(items),
            }
        )

    # Compute correlations overall and stratified by (depth_source, representation)
    corr_buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in joined_rows:
        corr_buckets[("all", "all", "all")].append(r)
        corr_buckets[(str(r["depth_source"]), str(r["representation"]), "all")].append(r)
        corr_buckets[("all", str(r["representation"]), "all")].append(r)
        corr_buckets[(str(r["depth_source"]), "all", "all")].append(r)
        corr_buckets[(str(r["depth_source"]), str(r["representation"]), str(r["model_id"]))].append(r)

    summary_rows: list[dict[str, Any]] = []
    for (d_src, rep, model_id), rows in sorted(corr_buckets.items()):
        rmses = [float(x["depth_rmse_m"]) for x in rows]
        accs = [float(x["vqa_accuracy"]) for x in rows]
        acc_corr = _safe_correlations(rmses, accs)

        mae_pairs = [
            (float(x["depth_mae_m"]), float(x["vqa_mae_m"]))
            for x in rows
            if x.get("depth_mae_m") is not None and x.get("vqa_mae_m") is not None
        ]
        mae_corr = _safe_correlations(
            [p[0] for p in mae_pairs],
            [p[1] for p in mae_pairs],
        )

        summary_rows.append(
            {
                "depth_source": d_src,
                "representation": rep,
                "model_id": model_id,
                "sample_count": acc_corr["n"],
                "pearson_r_rmse_vs_acc": acc_corr["pearson_r"],
                "pearson_p_rmse_vs_acc": acc_corr["pearson_p"],
                "spearman_rho_rmse_vs_acc": acc_corr["spearman_rho"],
                "spearman_p_rmse_vs_acc": acc_corr["spearman_p"],
                "mae_pair_count": mae_corr["n"],
                "pearson_r_dmae_vs_vqamae": mae_corr["pearson_r"],
                "spearman_rho_dmae_vs_vqamae": mae_corr["spearman_rho"],
            }
        )

    quantile_rows = _compute_quantile_rows(joined_rows, n_quantiles=n_quantiles)

    summary_csv = write_csv_rows(out_root / "track_b_correlation_summary.csv", summary_rows)
    summary_json = write_json_payload(
        out_root / "track_b_correlation_summary.json",
        {
            "summary": summary_rows,
            "quantiles": quantile_rows,
            "joined_samples": joined_rows,
        },
    )
    quantile_csv = write_csv_rows(out_root / "track_b_quantile_breakdown.csv", quantile_rows)

    summary_cols = [
        ("depth_source", "Depth Source", "str"),
        ("representation", "Representation", "str"),
        ("model_id", "Model", "str"),
        ("sample_count", "N", "d"),
        ("pearson_r_rmse_vs_acc", "Pearson r (RMSE vs Acc)", ".3f"),
        ("spearman_rho_rmse_vs_acc", "Spearman rho (RMSE vs Acc)", ".3f"),
        ("pearson_r_dmae_vs_vqamae", "Pearson r (dMAE vs VQA MAE)", ".3f"),
    ]
    q_cols = [
        ("depth_source", "Depth Source", "str"),
        ("representation", "Representation", "str"),
        ("quantile", "Quantile", "str"),
        ("sample_count", "N", "d"),
        ("depth_rmse_mean_m", "Mean Depth RMSE (m)", ".3f"),
        ("vqa_accuracy_mean", "Mean VQA Acc", ".3f"),
        ("vqa_mae_mean_m", "Mean VQA MAE (m)", ".3f"),
    ]
    report_md = out_root / "track_b_correlation_report.md"
    report_md.write_text(
        "# Depth & 3D Benchmark Depth-Error vs. Spatial Reasoning Benchmark Correlation Report\n\n"
        "## Correlation Coefficients\n\n"
        + render_markdown_table(summary_rows, summary_cols)
        + "\n## Depth-Error Quantile Stratification\n\n"
        + render_markdown_table(quantile_rows, q_cols),
        encoding="utf-8",
    )

    plot_path = _plot_correlation_scatter(
        joined_rows, out_root / "plots" / "track_b_vs_track_a_correlation.png"
    )
    return CorrelationAnalysisResult(
        summary_csv=summary_csv,
        summary_json=summary_json,
        quantile_csv=quantile_csv,
        report_md=report_md,
        plot_path=plot_path,
        joined_rows_count=len(joined_rows),
    )


def _plot_correlation_scatter(
    joined_rows: Sequence[dict[str, Any]],
    output_path: Path,
) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not joined_rows:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    styles = {
        ("dff", "visual_colormap"): ("#2563eb", "o", "DfF visual_colormap"),
        ("dff", "metric_prompt"): ("#059669", "s", "DfF metric_prompt"),
        ("mono_fm", "visual_colormap"): ("#d97706", "^", "Mono-FM visual_colormap"),
        ("mono_fm", "metric_prompt"): ("#dc2626", "D", "Mono-FM metric_prompt"),
    }

    for (d_src, rep), (col, marker, lbl) in styles.items():
        sub = [
            r
            for r in joined_rows
            if r["depth_source"] == d_src and r["representation"] == rep
        ]
        if not sub:
            continue
        xs = [float(r["depth_rmse_m"]) for r in sub]
        ys = [float(r["vqa_accuracy"]) for r in sub]
        ax1.scatter(xs, ys, c=col, marker=marker, label=lbl, alpha=0.85, s=55)

        mae_sub = [r for r in sub if r.get("depth_mae_m") is not None and r.get("vqa_mae_m") is not None]
        if mae_sub:
            ax2.scatter(
                [float(r["depth_mae_m"]) for r in mae_sub],
                [float(r["vqa_mae_m"]) for r in mae_sub],
                c=col,
                marker=marker,
                label=lbl,
                alpha=0.85,
                s=55,
            )

    ax1.set_xlabel("Depth & 3D Benchmark Depth RMSE vs. LiDAR (m)")
    ax1.set_ylabel("Spatial Reasoning Benchmark Accuracy")
    ax1.set_ylim(-0.05, 1.08)
    ax1.set_title("Upstream Depth RMSE vs. Downstream VQA Accuracy")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.set_xlabel("Depth & 3D Benchmark Depth MAE vs. LiDAR (m)")
    ax2.set_ylabel("Spatial Reasoning Benchmark Metric MAE (m)")
    ax2.set_title("Upstream Depth MAE vs. Downstream VQA Metric Error")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
