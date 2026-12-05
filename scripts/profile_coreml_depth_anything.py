#!/usr/bin/env python3
"""Optional CoreML export & profiling harness for Depth Anything V2 Small."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PYTHON_ROOT = Path(__file__).resolve().parents[1] / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from focusfusion_eval.profiling import CoreMLProfileRecord  # noqa: E402


def export_depth_anything_coreml(
    output_mlpackage: Path,
    *,
    model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
    height: int = 518,
    width: int = 518,
    fp16: bool = True,
) -> Path:
    """Export Depth Anything V2 Small to CoreML `.mlpackage` for iPhone 13 Pro profiling."""
    import coremltools as ct
    import torch
    from transformers import AutoModelForDepthEstimation

    class _DepthWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.inner(pixel_values=pixel_values).predicted_depth

    base = AutoModelForDepthEstimation.from_pretrained(model_id).eval().cpu()
    wrapped = _DepthWrapper(base).eval()
    example = torch.randn(1, 3, height, width, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(wrapped, example)

    precision = ct.precision.FLOAT16 if fp16 else ct.precision.FLOAT32
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="pixel_values", shape=(1, 3, height, width))],
        outputs=[ct.TensorType(name="predicted_depth")],
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=precision,
    )
    output_mlpackage.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(output_mlpackage))
    return output_mlpackage


def benchmark_coreml_package(
    mlpackage_path: Path,
    *,
    height: int = 518,
    width: int = 518,
    runs: int = 20,
    warmup: int = 3,
    compute_units: str = "ALL",
    device_model: str = "Mac_Host_CoreML",
) -> CoreMLProfileRecord:
    """Benchmark an exported `.mlpackage` using CoreML runtime (when available)."""
    import coremltools as ct
    import resource

    cu = getattr(ct.ComputeUnit, compute_units.upper(), ct.ComputeUnit.ALL)
    model = ct.models.MLModel(str(mlpackage_path), compute_units=cu)
    dummy = np.random.randn(1, 3, height, width).astype(np.float32)

    for _ in range(warmup):
        model.predict({"pixel_values": dummy})

    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model.predict({"pixel_values": dummy})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    latencies_ms.sort()
    p95_idx = min(int(0.95 * len(latencies_ms)), len(latencies_ms) - 1)
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_ram_mb = float(rss_bytes) / (1024.0 * 1024.0)

    return CoreMLProfileRecord(
        schema_version="1.0",
        device_model=device_model,
        method="depth_anything_v2_small_coreml",
        model_name="Depth-Anything-V2-Small",
        input_width=width,
        input_height=height,
        median_latency_ms=float(statistics.median(latencies_ms)),
        p95_latency_ms=float(latencies_ms[p95_idx]),
        peak_ram_mb=peak_ram_mb,
        thermal_state="nominal",
        compute_units=compute_units.upper(),
        runs=runs,
        notes="Local CoreML benchmark run",
        timestamp_iso8601=datetime.now(timezone.utc).isoformat(),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Optional CoreML Depth Anything V2 Small export & profiling harness"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export", help="Export Depth Anything V2 Small to .mlpackage")
    exp.add_argument("--out", type=Path, required=True, help="Output .mlpackage path")
    exp.add_argument("--model-id", default="depth-anything/Depth-Anything-V2-Small-hf")
    exp.add_argument("--height", type=int, default=518)
    exp.add_argument("--width", type=int, default=518)
    exp.add_argument("--fp32", action="store_true")

    bench = sub.add_parser("benchmark", help="Benchmark a CoreML .mlpackage and write JSON log")
    bench.add_argument("mlpackage", type=Path)
    bench.add_argument("--out-json", type=Path, required=True)
    bench.add_argument("--height", type=int, default=518)
    bench.add_argument("--width", type=int, default=518)
    bench.add_argument("--runs", type=int, default=20)
    bench.add_argument("--compute-units", default="ALL")
    bench.add_argument("--device-model", default="iPhone 13 Pro")

    val = sub.add_parser("validate-log", help="Validate an iPhone 13 Pro profile JSON log")
    val.add_argument("json_path", type=Path)

    args = parser.parse_args()
    if args.command == "export":
        out = export_depth_anything_coreml(
            args.out,
            model_id=args.model_id,
            height=args.height,
            width=args.width,
            fp16=not args.fp32,
        )
        print(f"[COREML-EXPORT] saved {out}")
        return 0

    if args.command == "benchmark":
        rec = benchmark_coreml_package(
            args.mlpackage,
            height=args.height,
            width=args.width,
            runs=args.runs,
            compute_units=args.compute_units,
            device_model=args.device_model,
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rec.to_dict(), indent=2), encoding="utf-8")
        print(
            f"[COREML-BENCH] median={rec.median_latency_ms:.2f}ms p95={rec.p95_latency_ms:.2f}ms "
            f"ram={rec.peak_ram_mb:.1f}MB -> {args.out_json}"
        )
        return 0

    if args.command == "validate-log":
        from focusfusion_eval.profiling import load_device_profile_records

        recs = load_device_profile_records([args.json_path])
        print(f"[COREML-LOG-OK] validated {len(recs)} record(s) from {args.json_path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
