"""Pluggable depth estimation adapters for Classical DfF, Neural DfF, and Mono-FMs."""

from __future__ import annotations

import gc
import importlib.util
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, Sequence

import cv2
import numpy as np

from focusfusion_dff.bundle import read_depth_bin
from focusfusion_dff.registration import RegistrationConfig, register_focal_stack

from .bundle_loader import LoadedBenchmarkScene


class AdapterUnavailableError(RuntimeError):
    """Raised when an optional model checkpoint, dependency, or backend is unavailable."""


@dataclass(frozen=True)
class DepthPrediction:
    """Standardized metric depth prediction aligned to the canonical (H_rgb, W_rgb) grid."""

    method: str
    family: Literal["classical_dff", "neural_dff", "relative_mono_fm", "metric_mono_fm"]
    depth_m: np.ndarray  # (H_rgb, W_rgb) float32 meters
    is_oracle_aligned: bool
    latency_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


class DepthAdapter(Protocol):
    """Uniform interface returning one or more DepthPrediction outputs for a scene."""

    @property
    def name(self) -> str: ...

    def predict(self, scene: LoadedBenchmarkScene) -> list[DepthPrediction]: ...

    def unload(self) -> None: ...


def _resolve_torch_device(preferred: str = "auto") -> str:
    import torch

    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_torch_dtype(device: str, preferred: str = "auto") -> Any:
    import torch

    if preferred == "float16":
        return torch.float16
    if preferred == "bfloat16":
        return torch.bfloat16
    if preferred == "float32":
        return torch.float32
    return torch.float16 if device in {"mps", "cuda"} else torch.float32


def _release_torch_cache(device: str | None) -> None:
    gc.collect()
    try:
        import torch

        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        elif device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _resize_depth_to_rgb(depth: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    target_h, target_w = target_hw
    arr = np.asarray(depth, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D depth map, got shape {arr.shape}")
    if arr.shape != (target_h, target_w):
        arr = cv2.resize(arr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return arr.astype(np.float32, copy=False)


def _validate_prediction_array(depth: np.ndarray, target_hw: tuple[int, int], method: str) -> np.ndarray:
    arr = _resize_depth_to_rgb(depth, target_hw)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Adapter '{method}' produced non-finite depth values")
    if not np.any(arr > 0.0):
        raise ValueError(f"Adapter '{method}' produced no positive depth values")
    return np.maximum(arr, np.float32(1e-4)).astype(np.float32, copy=False)


class ClassicalDfFAdapter:
    """Zero-inference baseline loading precomputed on-device/offline `dff_depth.bin`."""

    def __init__(self, method_name: str = "classical_dff") -> None:
        self._name = method_name

    @property
    def name(self) -> str:
        return self._name

    def unload(self) -> None:
        return None

    def predict(self, scene: LoadedBenchmarkScene) -> list[DepthPrediction]:
        t0 = time.perf_counter()
        if scene.dff_depth_m is not None:
            depth = scene.dff_depth_m
        else:
            dff_path = scene.bundle_dir / "dff_depth.bin"
            if not dff_path.is_file():
                raise AdapterUnavailableError(f"Missing dff_depth.bin in {scene.bundle_dir}")
            depth = read_depth_bin(dff_path, scene.bundle.rgb_width, scene.bundle.rgb_height)

        depth = _validate_prediction_array(depth, scene.rgb_shape, self._name)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return [
            DepthPrediction(
                method=self._name,
                family="classical_dff",
                depth_m=depth,
                is_oracle_aligned=False,
                latency_ms=elapsed_ms,
                metadata={"source": "dff_depth.bin"},
            )
        ]


NeuralDfFCallable = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


class NeuralDfFAdapter:
    """Offline neural DfF wrapper supporting DFV / FocusMamba / AiF-DepthNet checkpoints.

    Expects either a custom `model_callable(stack_rgb, focus_dists_m, lens_positions)` or
    a TorchScript/PyTorch checkpoint via `checkpoint_path` (plus optional `repo_dir`).
    """

    def __init__(
        self,
        *,
        backend: Literal["dfv", "focusmamba", "aif_depthnet", "custom"] = "dfv",
        checkpoint_path: str | Path | None = None,
        repo_dir: str | Path | None = None,
        model_callable: NeuralDfFCallable | None = None,
        device: str = "auto",
        input_size: tuple[int, int] | None = None,  # (height, width)
        align_stack: bool = False,
        output_is_disparity: bool = False,
        method_name: str | None = None,
    ) -> None:
        self.backend = backend
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.repo_dir = Path(repo_dir) if repo_dir is not None else None
        self.model_callable = model_callable
        self.device = device
        self.input_size = input_size
        self.align_stack = align_stack
        self.output_is_disparity = output_is_disparity
        self._name = method_name or f"neural_dff_{backend}"
        self._cached_module: Any = None
        self._cached_device: str | None = None

    @property
    def name(self) -> str:
        return self._name

    def unload(self) -> None:
        dev = self._cached_device
        self._cached_module = None
        self._cached_device = None
        _release_torch_cache(dev)

    def unload(self) -> None:
        return None

    def _prepare_focal_stack(
        self, scene: LoadedBenchmarkScene
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        frames = scene.bundle.frames
        if not frames:
            raise AdapterUnavailableError(f"Scene {scene.scene_id} has no focal stack frames")

        if self.align_stack:
            reg = register_focal_stack(
                scene.bundle,
                RegistrationConfig(
                    working_width=scene.bundle.rgb_width,
                    working_height=scene.bundle.rgb_height,
                ),
            )
            # Reconstruct RGB alignment from registered warps
            aligned_rgb: list[np.ndarray] = []
            for frame, f_res in zip(frames, reg.frame_results):
                warp = f_res.warp_matrix
                if warp.shape == (2, 3):
                    warped = cv2.warpAffine(
                        frame.image_rgb,
                        warp,
                        (scene.bundle.rgb_width, scene.bundle.rgb_height),
                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                else:
                    warped = cv2.warpPerspective(
                        frame.image_rgb,
                        warp,
                        (scene.bundle.rgb_width, scene.bundle.rgb_height),
                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                aligned_rgb.append(warped)
            stack_rgb = np.stack(aligned_rgb, axis=0)
        else:
            stack_rgb = np.stack([f.image_rgb for f in frames], axis=0)

        if self.input_size is not None:
            in_h, in_w = self.input_size
            resized = [
                cv2.resize(img, (in_w, in_h), interpolation=cv2.INTER_AREA) for img in stack_rgb
            ]
            stack_rgb = np.stack(resized, axis=0)

        diopters = np.array([max(float(f.target_diopter), 0.05) for f in frames], dtype=np.float32)
        focus_dists_m = (1.0 / diopters).astype(np.float32)
        lens_positions = np.array([float(f.effective_lens_position) for f in frames], dtype=np.float32)
        return stack_rgb, focus_dists_m, lens_positions

    def _load_torch_module(self) -> tuple[Any, str]:
        if self._cached_module is not None and self._cached_device is not None:
            return self._cached_module, self._cached_device
        if self.checkpoint_path is None:
            raise AdapterUnavailableError(
                f"NeuralDfFAdapter({self.backend}) requires either `model_callable` or `checkpoint_path`"
            )
        if not self.checkpoint_path.is_file():
            raise AdapterUnavailableError(f"Checkpoint not found: {self.checkpoint_path}")

        import torch

        dev = _resolve_torch_device(self.device)
        # Prefer TorchScript module when available (self-contained graph + weights)
        try:
            module = torch.jit.load(str(self.checkpoint_path), map_location=dev)
            module.eval()
            self._cached_module = module
            self._cached_device = dev
            return module, dev
        except Exception:
            pass

        if self.repo_dir is not None and str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))

        ckpt = torch.load(str(self.checkpoint_path), map_location=dev, weights_only=False)
        if isinstance(ckpt, torch.nn.Module):
            module = ckpt.to(dev)
            module.eval()
            self._cached_module = module
            self._cached_device = dev
            return module, dev

        # Check if repo_dir provides a hub/factory entry (`focusfusion_model_factory.py` or standard DFV/AiF)
        if self.repo_dir is not None:
            factory_path = self.repo_dir / "focusfusion_adapter.py"
            if factory_path.is_file():
                spec = importlib.util.spec_from_file_location("focusfusion_neural_dff_ext", factory_path)
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    module = mod.load_model(self.checkpoint_path, backend=self.backend, device=dev)
                    module.eval()
                    self._cached_module = module
                    self._cached_device = dev
                    return module, dev

        raise AdapterUnavailableError(
            f"Checkpoint {self.checkpoint_path} is a raw state_dict without a TorchScript graph or "
            f"repo model factory for backend='{self.backend}'."
        )

    def _run_torch_module(
        self,
        module: Any,
        dev: str,
        stack_rgb: np.ndarray,
        focus_dists_m: np.ndarray,
        lens_positions: np.ndarray,
    ) -> np.ndarray:
        import torch

        # Normalize to float32 [0, 1] with shape (1, N, 3, H, W)
        x = torch.from_numpy(stack_rgb.astype(np.float32) / 255.0).permute(0, 3, 1, 2).unsqueeze(0).to(dev)
        f_dists = torch.from_numpy(focus_dists_m).unsqueeze(0).to(dev)
        l_pos = torch.from_numpy(lens_positions).unsqueeze(0).to(dev)

        with torch.no_grad():
            try:
                out = module(x, f_dists)
            except TypeError:
                try:
                    out = module(x, l_pos)
                except TypeError:
                    out = module(x)

        if isinstance(out, (tuple, list)):
            out = out[0]
        elif isinstance(out, dict):
            out = out.get("depth", next(iter(out.values())))
        out_t = out.detach().float().cpu()
        while out_t.ndim > 2:
            out_t = out_t[0]
        return out_t.numpy()

    def predict(self, scene: LoadedBenchmarkScene) -> list[DepthPrediction]:
        t0 = time.perf_counter()
        stack_rgb, focus_dists_m, lens_positions = self._prepare_focal_stack(scene)

        if self.model_callable is not None:
            raw_out = self.model_callable(stack_rgb, focus_dists_m, lens_positions)
        else:
            module, dev = self._load_torch_module()
            raw_out = self._run_torch_module(module, dev, stack_rgb, focus_dists_m, lens_positions)

        arr = np.asarray(raw_out, dtype=np.float32)
        if self.output_is_disparity:
            arr = 1.0 / np.maximum(arr, np.float32(1e-4))
        depth = _validate_prediction_array(arr, scene.rgb_shape, self._name)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return [
            DepthPrediction(
                method=self._name,
                family="neural_dff",
                depth_m=depth,
                is_oracle_aligned=False,
                latency_ms=elapsed_ms,
                metadata={
                    "backend": self.backend,
                    "align_stack": self.align_stack,
                    "stack_frames": int(stack_rgb.shape[0]),
                    "input_hw": [int(stack_rgb.shape[1]), int(stack_rgb.shape[2])],
                },
            )
        ]


AlignmentMode = Literal["median_scaled", "affine_aligned", "raw"]
RelativePredictorCallable = Callable[[np.ndarray], np.ndarray]


def _align_median_scale(
    pred_depth_proxy: np.ndarray,
    gt_depth: np.ndarray,
    fit_mask: np.ndarray,
    *,
    min_depth_m: float = 0.05,
) -> tuple[np.ndarray, dict[str, float]]:
    valid = fit_mask & np.isfinite(pred_depth_proxy) & (pred_depth_proxy > 0.0) & np.isfinite(gt_depth) & (gt_depth > 0.0)
    if int(np.sum(valid)) == 0:
        raise ValueError("Cannot median-scale: zero valid LiDAR fitting pixels")
    med_gt = float(np.median(gt_depth[valid]))
    med_pr = float(np.median(pred_depth_proxy[valid]))
    scale = med_gt / max(med_pr, 1e-8)
    aligned = np.maximum(pred_depth_proxy.astype(np.float64) * scale, min_depth_m).astype(np.float32)
    return aligned, {"scale": float(scale), "shift": 0.0}


def _align_affine_lstsq(
    pred_depth_proxy: np.ndarray,
    gt_depth: np.ndarray,
    fit_mask: np.ndarray,
    *,
    min_depth_m: float = 0.05,
) -> tuple[np.ndarray, dict[str, float]]:
    valid = fit_mask & np.isfinite(pred_depth_proxy) & (pred_depth_proxy > 0.0) & np.isfinite(gt_depth) & (gt_depth > 0.0)
    if int(np.sum(valid)) < 2:
        raise ValueError("Cannot fit affine alignment: fewer than 2 valid LiDAR fitting pixels")

    x = pred_depth_proxy[valid].astype(np.float64)
    y = gt_depth[valid].astype(np.float64)
    design = np.column_stack([x, np.ones_like(x)])
    (a, b), *_ = np.linalg.lstsq(design, y, rcond=None)
    a_f, b_f = float(a), float(b)

    if not np.isfinite(a_f) or not np.isfinite(b_f) or a_f <= 1e-6:
        # Fallback to positive median-scaling if proxy is constant/degenerate
        return _align_median_scale(pred_depth_proxy, gt_depth, fit_mask, min_depth_m=min_depth_m)

    aligned = (pred_depth_proxy.astype(np.float64) * a_f + b_f)
    aligned = np.maximum(aligned, min_depth_m).astype(np.float32)
    return aligned, {"scale": a_f, "shift": b_f}


class RelativeMonoFMAdapter:
    """Relative Mono-FM adapter (Depth Anything V2 Small/Large) with explicit alignment modes."""

    MODEL_IDS = {
        "small": "depth-anything/Depth-Anything-V2-Small-hf",
        "large": "depth-anything/Depth-Anything-V2-Large-hf",
    }

    def __init__(
        self,
        *,
        variant: Literal["small", "large"] = "small",
        model_id: str | None = None,
        alignment_modes: Sequence[AlignmentMode] = ("median_scaled", "affine_aligned"),
        predictor_callable: RelativePredictorCallable | None = None,
        output_is_disparity: bool = True,
        disparity_eps: float = 1e-4,
        device: str = "auto",
        dtype: str = "auto",
        local_files_only: bool = False,
    ) -> None:
        self.variant = variant
        self.model_id = model_id or self.MODEL_IDS[variant]
        self.alignment_modes = tuple(alignment_modes)
        self.predictor_callable = predictor_callable
        self.output_is_disparity = output_is_disparity
        self.disparity_eps = disparity_eps
        self.device = device
        self.dtype = dtype
        self.local_files_only = local_files_only
        self._processor: Any = None
        self._model: Any = None
        self._resolved_device: str | None = None
        self._resolved_dtype: Any = None

    @property
    def name(self) -> str:
        return f"depth_anything_v2_{self.variant}"

    def unload(self) -> None:
        dev = self._resolved_device
        self._processor = None
        self._model = None
        self._resolved_device = None
        self._resolved_dtype = None
        _release_torch_cache(dev)

    def _ensure_loaded(self) -> tuple[Any, Any, str, Any]:
        if self._processor is not None and self._model is not None and self._resolved_device is not None:
            return self._processor, self._model, self._resolved_device, self._resolved_dtype
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except Exception as exc:
            raise AdapterUnavailableError(f"transformers unavailable for {self.name}: {exc}") from exc

        dev = _resolve_torch_device(self.device)
        torch_dtype = _resolve_torch_dtype(dev, self.dtype)
        self._processor = AutoImageProcessor.from_pretrained(
            self.model_id, local_files_only=self.local_files_only
        )
        self._model = AutoModelForDepthEstimation.from_pretrained(
            self.model_id, local_files_only=self.local_files_only, dtype=torch_dtype
        ).to(dev)
        self._model.eval()
        self._resolved_device = dev
        self._resolved_dtype = torch_dtype
        return self._processor, self._model, dev, torch_dtype

    def _predict_raw(self, rgb_uint8: np.ndarray) -> np.ndarray:
        if self.predictor_callable is not None:
            return np.asarray(self.predictor_callable(rgb_uint8), dtype=np.float32)

        import torch
        from PIL import Image

        processor, model, dev, torch_dtype = self._ensure_loaded()
        pil_img = Image.fromarray(rgb_uint8)
        inputs = processor(images=pil_img, return_tensors="pt")
        inputs = {
            k: v.to(dev, dtype=torch_dtype) if v.is_floating_point() else v.to(dev)
            for k, v in inputs.items()
        }
        with torch.no_grad():
            outputs = model(**inputs)
            pred = outputs.predicted_depth
            interp = torch.nn.functional.interpolate(
                pred.float().unsqueeze(1),
                size=(rgb_uint8.shape[0], rgb_uint8.shape[1]),
                mode="bilinear",
                align_corners=False,
            )
            arr = interp.squeeze().detach().float().cpu().numpy()
        del inputs, outputs, pred, interp
        if dev == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        return arr

    def predict(self, scene: LoadedBenchmarkScene) -> list[DepthPrediction]:
        t0 = time.perf_counter()
        raw = self._predict_raw(scene.bundle.rgb_reference)
        raw_resized = _resize_depth_to_rgb(raw, scene.rgb_shape)
        if not np.all(np.isfinite(raw_resized)):
            raise ValueError(f"{self.name} produced non-finite raw output")

        if self.output_is_disparity:
            depth_proxy = (1.0 / np.maximum(raw_resized, np.float32(self.disparity_eps))).astype(np.float32)
        else:
            depth_proxy = np.maximum(raw_resized, np.float32(self.disparity_eps)).astype(np.float32)

        infer_ms = (time.perf_counter() - t0) * 1000.0
        fit_mask = scene.masks.conf_ge1
        gt = scene.lidar_projected_depth_m

        outputs: list[DepthPrediction] = []
        for mode in self.alignment_modes:
            t_align = time.perf_counter()
            if mode == "median_scaled":
                aligned, params = _align_median_scale(depth_proxy, gt, fit_mask)
                is_oracle = True
            elif mode == "affine_aligned":
                aligned, params = _align_affine_lstsq(depth_proxy, gt, fit_mask)
                is_oracle = True
            elif mode == "raw":
                aligned = _validate_prediction_array(depth_proxy, scene.rgb_shape, f"{self.name}_raw")
                params = {"scale": 1.0, "shift": 0.0}
                is_oracle = False
            else:
                raise ValueError(f"Unsupported alignment mode: {mode!r}")

            align_ms = (time.perf_counter() - t_align) * 1000.0
            outputs.append(
                DepthPrediction(
                    method=f"{self.name}_{mode}",
                    family="relative_mono_fm",
                    depth_m=_validate_prediction_array(aligned, scene.rgb_shape, f"{self.name}_{mode}"),
                    is_oracle_aligned=is_oracle,
                    latency_ms=infer_ms + align_ms,
                    metadata={
                        "model_id": self.model_id,
                        "alignment_mode": mode,
                        **params,
                    },
                )
            )
        return outputs


MetricPredictorCallable = Callable[[np.ndarray, float], np.ndarray]


class MetricMonoFMAdapter:
    """Zero-shot metric Mono-FM adapter (Apple Depth Pro) using saved `intrinsics.rgb`."""

    DEFAULT_MODEL_ID = "apple/DepthPro-hf"

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        predictor_callable: MetricPredictorCallable | None = None,
        use_fov_model: bool = False,
        device: str = "auto",
        dtype: str = "auto",
        local_files_only: bool = False,
        method_name: str = "depth_pro",
        min_depth_m: float = 0.05,
        max_depth_m: float = 50.0,
    ) -> None:
        self.model_id = model_id
        self.predictor_callable = predictor_callable
        self.use_fov_model = use_fov_model
        self.device = device
        self.dtype = dtype
        self.local_files_only = local_files_only
        self._name = method_name
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self._processor: Any = None
        self._model: Any = None
        self._resolved_device: str | None = None
        self._resolved_dtype: Any = None

    @property
    def name(self) -> str:
        return self._name

    def unload(self) -> None:
        dev = self._resolved_device
        self._processor = None
        self._model = None
        self._resolved_device = None
        self._resolved_dtype = None
        _release_torch_cache(dev)

    def _ensure_loaded(self) -> tuple[Any, Any, str, Any]:
        if self._processor is not None and self._model is not None and self._resolved_device is not None:
            return self._processor, self._model, self._resolved_device, self._resolved_dtype
        try:
            from transformers import DepthProForDepthEstimation, DepthProImageProcessor
        except Exception as exc:
            raise AdapterUnavailableError(f"DepthPro transformers classes unavailable: {exc}") from exc

        dev = _resolve_torch_device(self.device)
        torch_dtype = _resolve_torch_dtype(dev, self.dtype)
        self._processor = DepthProImageProcessor.from_pretrained(
            self.model_id, local_files_only=self.local_files_only
        )
        self._model = DepthProForDepthEstimation.from_pretrained(
            self.model_id,
            use_fov_model=self.use_fov_model,
            local_files_only=self.local_files_only,
            dtype=torch_dtype,
        ).to(dev)
        self._model.eval()
        self._resolved_device = dev
        self._resolved_dtype = torch_dtype
        return self._processor, self._model, dev, torch_dtype

    def predict(self, scene: LoadedBenchmarkScene) -> list[DepthPrediction]:
        t0 = time.perf_counter()
        rgb = scene.bundle.rgb_reference
        fx_px = float(scene.rgb_intrinsics_px[0, 0])
        h, w = scene.rgb_shape

        if self.predictor_callable is not None:
            raw_depth = np.asarray(self.predictor_callable(rgb, fx_px), dtype=np.float32)
            meta_extra: dict[str, Any] = {"used_known_fx_px": fx_px, "est_focal_length_px": None}
        else:
            import torch
            from PIL import Image

            processor, model, dev, torch_dtype = self._ensure_loaded()
            pil_img = Image.fromarray(rgb)
            inputs = processor(images=pil_img, return_tensors="pt")
            inputs = {
                k: v.to(dev, dtype=torch_dtype) if v.is_floating_point() else v.to(dev)
                for k, v in inputs.items()
            }
            with torch.no_grad():
                outputs = model(**inputs)
            post = processor.post_process_depth_estimation(
                outputs, target_sizes=[(h, w)]
            )[0]
            pred_depth_t = post["predicted_depth"].detach().float().cpu().numpy()
            est_fl = post.get("focal_length")
            del inputs, outputs, post
            if dev == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()
            if est_fl is not None:
                est_fl_val = float(est_fl.detach().cpu().item()) if hasattr(est_fl, "detach") else float(est_fl)
                # Depth Pro outputs depth = est_fl / (width * canonical_inv_depth); rescale with exact fx_px.
                raw_depth = pred_depth_t * (fx_px / max(est_fl_val, 1e-6))
            else:
                est_fl_val = None
                # Without FOV head, post_process omitted width / f; apply fx_px / width scale.
                raw_depth = pred_depth_t * (fx_px / float(w))
            # Clamp inverse-depth sky/far-field singularities to exporter bounds
            raw_depth = np.clip(raw_depth, self.min_depth_m, self.max_depth_m).astype(np.float32, copy=False)
            meta_extra = {
                "model_id": self.model_id,
                "used_known_fx_px": fx_px,
                "est_focal_length_px": est_fl_val,
            }

        depth = _validate_prediction_array(raw_depth, scene.rgb_shape, self._name)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return [
            DepthPrediction(
                method=self._name,
                family="metric_mono_fm",
                depth_m=depth,
                is_oracle_aligned=False,
                latency_ms=elapsed_ms,
                metadata=meta_extra,
            )
        ]
