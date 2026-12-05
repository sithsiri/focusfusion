"""CLI entrypoint for calibrating, running standalone DfF inference, and evaluating against LiDAR."""

from __future__ import annotations

import argparse
from pathlib import Path

from .calibration import CalibrationSamplingConfig, fit_calibration_lut
from .cost_volume import CostVolumeConfig
from .pipeline import (
    evaluate_dff_against_lidar,
    run_dff_inference,
    save_evaluation_report,
    save_side_by_side_plot,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="FocusFusion Classical DfF Calibration & Evaluation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    cal = sub.add_parser("calibrate", help="Fit 1/d calibration_lut.json from Scene Bundle v1 captures")
    cal.add_argument("bundles", nargs="+", type=Path, help="Scene bundle directories")
    cal.add_argument("--out", type=Path, required=True, help="Output calibration_lut.json path")
    cal.add_argument("--operator", choices=["modified_laplacian", "tenengrad"], default="modified_laplacian")
    cal.add_argument("--filter", choices=["guided", "joint_bilateral"], default="guided")

    inf = sub.add_parser("infer", help="Run standalone metric DfF inference (no LiDAR read)")
    inf.add_argument("bundle", type=Path, help="Scene bundle directory")
    inf.add_argument("--lut", type=Path, required=True, help="Path to calibration_lut.json")
    inf.add_argument("--out", type=Path, default=None, help="Output dff_depth.bin path (default: <bundle>/dff_depth.bin)")

    ev = sub.add_parser("evaluate", help="Run inference + LiDAR evaluation + diagnostic plots")
    ev.add_argument("bundles", nargs="+", type=Path, help="Scene bundle directories")
    ev.add_argument("--lut", type=Path, required=True, help="Path to calibration_lut.json")
    ev.add_argument("--report-dir", type=Path, required=True, help="Directory for report.json and diagnostic PNGs")

    args = parser.parse_args()

    if args.command == "calibrate":
        cv_cfg = CostVolumeConfig(focus_operator=args.operator, filter_mode=args.filter)
        lut = fit_calibration_lut(args.bundles, cv_config=cv_cfg, sample_config=CalibrationSamplingConfig())
        lut.save(args.out)
        d = lut.fit_diagnostics
        print(
            f"[CALIBRATED] saved {args.out} | 1/d = {lut.a:.4f}*u + {lut.b:.4f} | "
            f"R2_D={d['r2_diopter']:.4f} | RMSE_D={d['rmse_diopter']:.4f} | "
            f"RMSE_m={d['rmse_meters']:.4f} | AbsRel={d['abs_rel']:.4f}"
        )
        return 0

    if args.command == "infer":
        out = run_dff_inference(args.bundle, args.lut, output_path=args.out)
        print(
            f"[INFER] {out.scene_id} -> {out.output_path} | shape={out.dff_depth_m.shape} | "
            f"median={float(out.dff_depth_m.mean()):.3f}m"
        )
        return 0

    if args.command == "evaluate":
        from .calibration import CalibrationLUT

        lut = CalibrationLUT.load(args.lut)
        metrics_list = []
        for bdir in args.bundles:
            out = run_dff_inference(bdir, lut)
            m = evaluate_dff_against_lidar(bdir, out.dff_depth_m)
            metrics_list.append(m)
            plot_path = save_side_by_side_plot(
                bdir,
                out,
                m,
                args.report_dir / f"{m.scene_id}_comparison.png",
            )
            print(
                f"[EVAL] {m.scene_id}: AbsRel={m.abs_rel:.4f} | RMSE={m.rmse_m:.4f}m | "
                f"delta1={m.delta1:.3f} | dff_med={m.dff_median_m:.3f}m vs lidar_med={m.lidar_median_m:.3f}m | plot={plot_path}"
            )
        report_path = save_evaluation_report(metrics_list, lut, args.report_dir / "evaluation_report.json")
        print(f"[REPORT] {report_path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
