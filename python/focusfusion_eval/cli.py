"""CLI entrypoint for multi-scene Depth & 3D Benchmark evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .adapters import (
    ClassicalDfFAdapter,
    DepthAdapter,
    MetricMonoFMAdapter,
    NeuralDfFAdapter,
    RelativeMonoFMAdapter,
)
from .runner import BenchmarkConfig, run_benchmark


def build_adapters_from_args(args: argparse.Namespace) -> list[DepthAdapter]:
    selected = set(args.methods)
    adapters: list[DepthAdapter] = []
    if "classical_dff" in selected:
        adapters.append(ClassicalDfFAdapter())
    if "neural_dff" in selected:
        adapters.append(
            NeuralDfFAdapter(
                backend=args.neural_dff_backend,
                checkpoint_path=args.neural_dff_checkpoint,
                repo_dir=args.neural_dff_repo,
                align_stack=args.neural_dff_align_stack,
                device=args.device,
            )
        )
    if "depth_anything_v2_small" in selected:
        adapters.append(
            RelativeMonoFMAdapter(
                variant="small",
                device=args.device,
                local_files_only=args.local_files_only,
            )
        )
    if "depth_anything_v2_large" in selected:
        adapters.append(
            RelativeMonoFMAdapter(
                variant="large",
                device=args.device,
                local_files_only=args.local_files_only,
            )
        )
    if "depth_pro" in selected:
        adapters.append(
            MetricMonoFMAdapter(
                use_fov_model=args.depth_pro_with_fov_model,
                device=args.device,
                local_files_only=args.local_files_only,
            )
        )
    return adapters


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="FocusFusion Depth & 3D Benchmark CLI for multi-scene depth and 3D reconstruction evaluation"
    )
    parser.add_argument(
        "bundles",
        nargs="+",
        type=Path,
        help="Scene bundle directories or parent capture directory",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for CSV, JSON, PLY, and plots",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=[
            "classical_dff",
            "neural_dff",
            "depth_anything_v2_small",
            "depth_anything_v2_large",
            "depth_pro",
        ],
        default=[
            "classical_dff",
            "depth_anything_v2_small",
            "depth_anything_v2_large",
            "depth_pro",
        ],
        help="Depth estimation methods to evaluate",
    )
    parser.add_argument("--track-a-backend", default="depth_pro", help="Non-oracle method written to mono_fm_depth.bin")
    parser.add_argument("--no-export-mono-fm", action="store_true", help="Skip writing mono_fm_depth.bin into bundles")
    parser.add_argument("--no-ply", action="store_true", help="Skip writing .ply point cloud files")
    parser.add_argument("--ascii-ply", action="store_true", help="Write ASCII .ply instead of binary little-endian")
    parser.add_argument("--no-scene-plots", action="store_true", help="Skip per-scene comparison PNG panels")
    parser.add_argument("--allow-missing-dff", action="store_true", help="Allow bundles without dff_depth.bin")
    parser.add_argument("--device", default="auto", help="Torch device (auto, mps, cuda, cpu)")
    parser.add_argument("--local-files-only", action="store_true", help="Only load cached HuggingFace weights")
    parser.add_argument("--depth-pro-with-fov-model", action="store_true", help="Enable DepthPro FOV head instead of using saved intrinsics only")
    parser.add_argument("--neural-dff-backend", choices=["dfv", "focusmamba", "aif_depthnet", "custom"], default="dfv")
    parser.add_argument("--neural-dff-checkpoint", type=Path, default=None)
    parser.add_argument("--neural-dff-repo", type=Path, default=None)
    parser.add_argument("--neural-dff-align-stack", action="store_true")
    parser.add_argument("--device-profiles", nargs="*", type=Path, default=[], help="Optional CoreML/iPhone JSON profile logs")
    parser.add_argument("--strict-adapters", action="store_true", help="Fail if any selected adapter is unavailable")

    args = parser.parse_args(argv)
    adapters = build_adapters_from_args(args)
    cfg = BenchmarkConfig(
        track_a_backend=args.track_a_backend,
        export_mono_fm=not args.no_export_mono_fm,
        export_ply=not args.no_ply,
        ply_binary=not args.ascii_ply,
        save_scene_plots=not args.no_scene_plots,
        require_dff=not args.allow_missing_dff,
        strict_adapters=args.strict_adapters,
        device_profile_paths=tuple(args.device_profiles),
    )

    res = run_benchmark(args.bundles, args.out_dir, adapters=adapters, config=cfg)
    print(
        f"[Depth & 3D Benchmark] evaluated={res.scene_count} scenes | "
        f"validation_errors={res.validation_error_count} | "
        f"exported_mono_fm={len(res.exported_mono_fm_scenes)} | "
        f"summary={res.aggregate_csv}"
    )
    if res.skipped_adapters:
        for name, msgs in res.skipped_adapters.items():
            print(f"[SKIPPED] {name}: {msgs[0]} ({len(msgs)} scene(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
