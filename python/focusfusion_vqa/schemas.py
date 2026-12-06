"""Canonical schemas and JSON/JSONL I/O helpers for the FocusFusion Spatial Reasoning Benchmark."""

from __future__ import annotations

import json
import os
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0"


class Provenance(str, Enum):
    DEVICE_MEASURED = "device_measured"
    OFFLINE_QUANTIZED = "offline_quantized"
    CLOUD_API = "cloud_api"
    SIMULATOR = "simulator"


class TemplateType(str, Enum):
    RELATIVE_ORDINAL = "relative_ordinal"
    METRIC_DISTANCE = "metric_distance"
    DEPTH_GAP = "depth_gap"
    MULTI_OBJECT_ORDERING = "multi_object_ordering"


class DepthSource(str, Enum):
    RGB_ONLY = "rgb_only"
    DFF = "dff"
    MONO_FM = "mono_fm"
    LIDAR = "lidar"


class RepresentationType(str, Enum):
    RGB_ONLY = "rgb_only"
    VISUAL_COLORMAP = "visual_colormap"
    METRIC_PROMPT = "metric_prompt"


class AblationCell(str, Enum):
    RGB_ONLY = "rgb_only"
    DFF_VISUAL_COLORMAP = "dff_visual_colormap"
    DFF_METRIC_PROMPT = "dff_metric_prompt"
    MONO_FM_VISUAL_COLORMAP = "mono_fm_visual_colormap"
    MONO_FM_METRIC_PROMPT = "mono_fm_metric_prompt"
    LIDAR_VISUAL_COLORMAP = "lidar_visual_colormap"
    LIDAR_METRIC_PROMPT = "lidar_metric_prompt"

    @property
    def depth_source(self) -> DepthSource:
        mapping = {
            AblationCell.RGB_ONLY: DepthSource.RGB_ONLY,
            AblationCell.DFF_VISUAL_COLORMAP: DepthSource.DFF,
            AblationCell.DFF_METRIC_PROMPT: DepthSource.DFF,
            AblationCell.MONO_FM_VISUAL_COLORMAP: DepthSource.MONO_FM,
            AblationCell.MONO_FM_METRIC_PROMPT: DepthSource.MONO_FM,
            AblationCell.LIDAR_VISUAL_COLORMAP: DepthSource.LIDAR,
            AblationCell.LIDAR_METRIC_PROMPT: DepthSource.LIDAR,
        }
        return mapping[self]

    @property
    def representation(self) -> RepresentationType:
        mapping = {
            AblationCell.RGB_ONLY: RepresentationType.RGB_ONLY,
            AblationCell.DFF_VISUAL_COLORMAP: RepresentationType.VISUAL_COLORMAP,
            AblationCell.DFF_METRIC_PROMPT: RepresentationType.METRIC_PROMPT,
            AblationCell.MONO_FM_VISUAL_COLORMAP: RepresentationType.VISUAL_COLORMAP,
            AblationCell.MONO_FM_METRIC_PROMPT: RepresentationType.METRIC_PROMPT,
            AblationCell.LIDAR_VISUAL_COLORMAP: RepresentationType.VISUAL_COLORMAP,
            AblationCell.LIDAR_METRIC_PROMPT: RepresentationType.METRIC_PROMPT,
        }
        return mapping[self]

    @classmethod
    def from_pair(
        cls,
        representation: RepresentationType | str,
        depth_source: DepthSource | str,
    ) -> "AblationCell":
        rep = RepresentationType(representation)
        src = DepthSource(depth_source)
        if rep == RepresentationType.RGB_ONLY and src == DepthSource.RGB_ONLY:
            return cls.RGB_ONLY
        if rep == RepresentationType.RGB_ONLY or src == DepthSource.RGB_ONLY:
            raise ValueError(
                f"Invalid ablation pair: representation={rep.value!r}, depth_source={src.value!r}"
            )
        return cls(f"{src.value}_{rep.value}")


ALL_SEVEN_ABLATION_CELLS: tuple[AblationCell, ...] = (
    AblationCell.RGB_ONLY,
    AblationCell.DFF_VISUAL_COLORMAP,
    AblationCell.DFF_METRIC_PROMPT,
    AblationCell.MONO_FM_VISUAL_COLORMAP,
    AblationCell.MONO_FM_METRIC_PROMPT,
    AblationCell.LIDAR_VISUAL_COLORMAP,
    AblationCell.LIDAR_METRIC_PROMPT,
)


class AuditStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    AUDIT_REJECTED = "audit_rejected"
    OVERRIDDEN = "overridden"


class RunStatus(str, Enum):
    COMPLETED = "completed"
    ABORTED_MEMORY = "aborted_memory"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ParseStatus(str, Enum):
    JSON_OK = "json_ok"
    REGEX_FALLBACK = "regex_fallback"
    PARSE_FAILED = "parse_failed"


class SoMMarkerInput(BaseModel):
    """Schema matching Scene Bundle v1 `som_markers.json` marker entries."""

    model_config = ConfigDict(extra="allow")

    id: int = Field(..., ge=1)
    normalized_xy: list[float] = Field(..., min_length=2, max_length=2)
    patch_radius: int = Field(..., ge=0)
    dff_depth_m: float | None = None
    lidar_depth_m: float | None = None

    @field_validator("normalized_xy")
    @classmethod
    def _validate_xy(cls, val: list[float]) -> list[float]:
        for coord in val:
            if not (0.0 <= coord <= 1.0):
                raise ValueError(f"normalized_xy coordinates must be in [0, 1], got {val}")
        return val


class SoMAnnotationFile(BaseModel):
    """Schema matching Scene Bundle v1 `som_markers.json`."""

    model_config = ConfigDict(extra="allow")

    schema_version: Literal["1.0"] = "1.0"
    scene_id: str = Field(..., min_length=1)
    reference_width: int = Field(..., gt=0)
    reference_height: int = Field(..., gt=0)
    default_patch_radius: int = Field(..., ge=0)
    updated_at_iso8601: str = ""
    markers: list[SoMMarkerInput] = Field(default_factory=list)


class MarkerGroundTruth(BaseModel):
    """Deterministic LiDAR ground-truth statistics for one SoM marker."""

    model_config = ConfigDict(extra="forbid")

    marker_id: int = Field(..., ge=1)
    normalized_xy: tuple[float, float]
    patch_radius: int = Field(..., ge=0)
    lidar_depth_m: float | None = None
    lidar_iqr_m: float | None = None
    valid_pixel_count: int = Field(..., ge=0)
    total_pixel_count: int = Field(..., ge=0)
    valid_pixel_ratio: float = Field(..., ge=0.0, le=1.0)
    min_confidence: int = Field(2, ge=0, le=2)
    is_valid: bool
    rejection_reason: str | None = None


class GroundTruthPayload(BaseModel):
    """Expected answer payload for one VQA item."""

    model_config = ConfigDict(extra="forbid")

    answer: int | float | list[int] | None
    unit: Literal["marker_id", "m", "marker_order"]
    marker_depths_m: dict[str, float] = Field(default_factory=dict)
    min_separation_m: float | None = None
    original_answer: int | float | list[int] | None = None


class VQAQuestionRecord(BaseModel):
    """Canonical `vqa_questions.jsonl` line record."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    question_id: str = Field(..., min_length=1)
    scene_id: str = Field(..., min_length=1)
    template: TemplateType
    marker_ids: list[int] = Field(..., min_length=1)
    question_text: str = Field(..., min_length=1)
    expected_json_schema: dict[str, Any]
    ground_truth: GroundTruthPayload
    marker_stats: list[MarkerGroundTruth]
    is_ambiguous: bool = False
    ambiguity_reason: str | None = None
    audit_status: AuditStatus = AuditStatus.PENDING
    rejection_reason: str | None = None


class QAAuditMarkerEntry(BaseModel):
    """Per-marker QA audit status and optional human override."""

    model_config = ConfigDict(extra="forbid")

    marker_id: int = Field(..., ge=1)
    normalized_xy: tuple[float, float]
    patch_radius: int = Field(..., ge=0)
    lidar_depth_m: float | None = None
    lidar_iqr_m: float | None = None
    valid_pixel_count: int = Field(..., ge=0)
    total_pixel_count: int = Field(..., ge=0)
    valid_pixel_ratio: float = Field(..., ge=0.0, le=1.0)
    status: AuditStatus = AuditStatus.PENDING
    rejection_reason: str | None = None
    override_depth_m: float | None = Field(default=None, gt=0.0)
    reviewer_notes: str = ""
    question_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_override(self) -> "QAAuditMarkerEntry":
        if self.status == AuditStatus.OVERRIDDEN and self.override_depth_m is None:
            raise ValueError("status='overridden' requires override_depth_m")
        return self


class QAAuditQuestionOverride(BaseModel):
    """Optional question-level audit decision or answer override."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., min_length=1)
    status: AuditStatus = AuditStatus.PENDING
    rejection_reason: str | None = None
    override_answer: int | float | list[int] | None = None
    reviewer_notes: str = ""


class QAAuditSceneEntry(BaseModel):
    """Per-scene entry inside `qa_audit_manifest.json`."""

    model_config = ConfigDict(extra="forbid")

    scene_id: str = Field(..., min_length=1)
    overlay_image_path: str = ""
    markers: list[QAAuditMarkerEntry] = Field(default_factory=list)
    question_overrides: list[QAAuditQuestionOverride] = Field(default_factory=list)


class QAAuditManifest(BaseModel):
    """Canonical `qa_audit_manifest.json` schema for manual QA approval/rejection/override."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    created_at_iso8601: str = ""
    min_confidence: int = Field(2, ge=0, le=2)
    min_valid_pixels: int = Field(5, ge=1)
    min_valid_ratio: float = Field(0.25, ge=0.0, le=1.0)
    min_ordinal_margin_m: float = Field(0.05, ge=0.0)
    scenes: list[QAAuditSceneEntry] = Field(default_factory=list)


class VQAPredictionRecord(BaseModel):
    """Unified `vqa_predictions.jsonl` record across device_measured, offline_quantized, and cloud_api."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    prediction_id: str = Field(..., min_length=1)
    scene_id: str = Field(..., min_length=1)
    question_id: str = Field(..., min_length=1)
    template: TemplateType
    ablation_cell: AblationCell
    depth_source: DepthSource
    representation: RepresentationType
    model_id: str = Field(..., min_length=1)
    provider: str = Field(..., min_length=1)
    provenance: Provenance
    prompt_hash: str = Field(..., min_length=1)
    raw_response: str = ""
    latency_ms: float | None = Field(default=None, ge=0.0)
    ttft_ms: float | None = Field(default=None, ge=0.0)
    decode_tok_per_sec: float | None = Field(default=None, ge=0.0)
    peak_ram_mb: float | None = Field(default=None, ge=0.0)
    visual_tokens: int | None = Field(default=None, ge=0)
    text_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    status: RunStatus = RunStatus.COMPLETED
    error_message: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_cell_consistency(self) -> "VQAPredictionRecord":
        expected = AblationCell.from_pair(self.representation, self.depth_source)
        if expected != self.ablation_cell:
            raise ValueError(
                f"ablation_cell={self.ablation_cell.value!r} inconsistent with "
                f"({self.representation.value!r}, {self.depth_source.value!r})"
            )
        return self


TModel = TypeVar("TModel", bound=BaseModel)


def write_jsonl_records(path: str | Path, records: Iterable[BaseModel]) -> Path:
    """Atomically write Pydantic records as deterministic JSONL."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    lines = [
        json.dumps(rec.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        for rec in records
    ]
    content = ("\n".join(lines) + "\n") if lines else ""
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(dest)
    return dest


def read_jsonl_records(path: str | Path, model_cls: type[TModel]) -> list[TModel]:
    """Read and validate JSONL records into `model_cls` instances."""
    src = Path(path)
    records: list[TModel] = []
    for line_no, raw_line in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            records.append(model_cls.model_validate_json(stripped))
        except Exception as exc:
            raise ValueError(f"Invalid {model_cls.__name__} at {src}:{line_no}: {exc}") from exc
    return records


def write_json_model(path: str | Path, model: BaseModel) -> Path:
    """Atomically write a Pydantic model as sorted-key pretty JSON."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(model.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(dest)
    return dest


def read_json_model(path: str | Path, model_cls: type[TModel]) -> TModel:
    """Read and validate a JSON file into `model_cls`."""
    src = Path(path)
    return model_cls.model_validate_json(src.read_text(encoding="utf-8"))


def load_som_markers(bundle_dir: str | Path) -> SoMAnnotationFile:
    """Load and validate `som_markers.json` from a Scene Bundle v1 directory."""
    path = Path(bundle_dir) / "som_markers.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing som_markers.json in {bundle_dir}")
    return read_json_model(path, SoMAnnotationFile)
