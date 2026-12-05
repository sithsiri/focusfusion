"""FocusFusion Track B offline depth and 3D reconstruction evaluation harness."""

from .adapters import (
    AdapterUnavailableError,
    ClassicalDfFAdapter,
    DepthAdapter,
    DepthPrediction,
    MetricMonoFMAdapter,
    NeuralDfFAdapter,
    RelativeMonoFMAdapter,
)
from .bundle_loader import (
    BundleValidationError,
    FailureModeAttributes,
    LoadedBenchmarkScene,
    StratifiedMasks,
    discover_and_validate_scenes,
    extract_failure_mode_attributes,
    load_and_validate_scene,
)
from .exporter import export_mono_fm_depth, validate_mono_fm_depth_bin
from .metrics_2d import Depth2DMetrics, compute_depth_2d_metrics, compute_stratified_2d_metrics
from .metrics_3d import (
    ColoredPointCloud,
    Depth3DMetrics,
    backproject_depth_to_point_cloud,
    backproject_lidar_to_point_cloud,
    compute_chamfer_and_fscore,
    read_ply,
    write_ply,
)
from .profiling import (
    CoreMLProfileRecord,
    build_systems_comparison,
    load_device_profile_records,
)

__all__ = [
    "AdapterUnavailableError",
    "BundleValidationError",
    "ClassicalDfFAdapter",
    "ColoredPointCloud",
    "CoreMLProfileRecord",
    "Depth2DMetrics",
    "Depth3DMetrics",
    "DepthAdapter",
    "DepthPrediction",
    "FailureModeAttributes",
    "LoadedBenchmarkScene",
    "MetricMonoFMAdapter",
    "NeuralDfFAdapter",
    "RelativeMonoFMAdapter",
    "StratifiedMasks",
    "backproject_depth_to_point_cloud",
    "backproject_lidar_to_point_cloud",
    "build_systems_comparison",
    "compute_chamfer_and_fscore",
    "compute_depth_2d_metrics",
    "compute_stratified_2d_metrics",
    "discover_and_validate_scenes",
    "export_mono_fm_depth",
    "extract_failure_mode_attributes",
    "load_and_validate_scene",
    "load_device_profile_records",
    "read_ply",
    "validate_mono_fm_depth_bin",
    "write_ply",
]
