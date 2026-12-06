"""Tests for Spatial Reasoning Benchmark schemas, LiDAR ground-truth extraction, and SoM suite generation (Tasks 1.1-1.3)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from focusfusion_vqa.ground_truth import GroundTruthConfig, extract_scene_ground_truth
from focusfusion_vqa.schemas import (
    AblationCell,
    AuditStatus,
    DepthSource,
    Provenance,
    QAAuditManifest,
    RepresentationType,
    TemplateType,
    VQAPredictionRecord,
    VQAQuestionRecord,
    read_json_model,
    read_jsonl_records,
    write_jsonl_records,
)
from focusfusion_vqa.suite_generator import apply_qa_audit_manifest, generate_vqa_suite


def make_vqa_bundle(
    root: Path,
    scene_id: str = "scene_20261205_010001_vqa",
    *,
    rgb_size: tuple[int, int] = (160, 120),
    lidar_size: tuple[int, int] = (80, 60),
    marker_depths_m: tuple[float, float, float] = (0.85, 1.50, 2.40),
    dff_depths_m: tuple[float, float, float] | None = (0.88, 1.46, 2.35),
    mono_depths_m: tuple[float, float, float] | None = (0.90, 1.55, 2.28),
    low_conf_marker_idx: int | None = None,
    patch_radius: int = 10,
) -> Path:
    bundle_dir = root / scene_id
    bundle_dir.mkdir(parents=True, exist_ok=True)
    w, h = rgb_size
    lw, lh = lidar_size

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    luma = 0.5 + 0.25 * np.sin(xx * 0.17) * np.cos(yy * 0.13)
    rgb = np.repeat(np.clip(luma * 255.0, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    cv2.imwrite(str(bundle_dir / "rgb_reference.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    # Divide image horizontally into 3 vertical strips for markers [1], [2], [3]
    centers_x = (0.16, 0.50, 0.84)
    center_y = 0.50

    def _fill_strips(vals: tuple[float, float, float], width: int, height: int) -> np.ndarray:
        xs = np.arange(width)[None, :]
        arr = np.where(xs < width // 3, vals[0], np.where(xs < (2 * width) // 3, vals[1], vals[2]))
        return np.broadcast_to(arr, (height, width)).astype("<f4").copy()

    lidar_depth = _fill_strips(marker_depths_m, lw, lh)
    lidar_conf = np.full((lh, lw), 2, dtype=np.uint8)
    if low_conf_marker_idx is not None:
        x_lo = (low_conf_marker_idx * lw) // 3
        x_hi = ((low_conf_marker_idx + 1) * lw) // 3
        lidar_conf[:, x_lo:x_hi] = 0

    lidar_depth.tofile(bundle_dir / "lidar_depth.bin")
    lidar_conf.tofile(bundle_dir / "lidar_confidence.bin")

    if dff_depths_m is not None:
        _fill_strips(dff_depths_m, w, h).tofile(bundle_dir / "dff_depth.bin")
    if mono_depths_m is not None:
        _fill_strips(mono_depths_m, w, h).tofile(bundle_dir / "mono_fm_depth.bin")

    metadata = {
        "schema_version": "1.0",
        "scene_id": scene_id,
        "created_at_iso8601": "2026-12-05T00:00:00.000Z",
        "capture_mode": "single_session",
        "intrinsics": {
            "rgb": {
                "width": w,
                "height": h,
                "matrix_3x3_row_major": [float(w), 0.0, w / 2.0, 0.0, float(w), h / 2.0, 0.0, 0.0, 1.0],
                "reference_dimensions": [w, h],
            },
            "lidar": {
                "width": lw,
                "height": lh,
                "matrix_3x3_row_major": [float(w), 0.0, w / 2.0, 0.0, float(w), h / 2.0, 0.0, 0.0, 1.0],
                "reference_dimensions": [w, h],
            },
        },
        "focal_sweep": {"frame_count": 0, "diopter_range": [4.0, 0.2], "frames": []},
        "lidar": {
            "depth_file": "lidar_depth.bin",
            "confidence_file": "lidar_confidence.bin",
            "reference_rgb_file": "rgb_reference.png",
            "width": lw,
            "height": lh,
            "depth_dtype": "float32_le",
            "depth_unit": "meters",
            "confidence_dtype": "uint8",
        },
    }
    (bundle_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    som = {
        "schema_version": "1.0",
        "scene_id": scene_id,
        "reference_width": w,
        "reference_height": h,
        "default_patch_radius": patch_radius,
        "updated_at_iso8601": "2026-12-05T00:00:00.000Z",
        "markers": [
            {
                "id": idx + 1,
                "normalized_xy": [centers_x[idx], center_y],
                "patch_radius": patch_radius,
                "dff_depth_m": float(dff_depths_m[idx]) if dff_depths_m else None,
                "lidar_depth_m": float(marker_depths_m[idx]),
            }
            for idx in range(3)
        ],
    }
    (bundle_dir / "som_markers.json").write_text(json.dumps(som, indent=2), encoding="utf-8")
    return bundle_dir


def test_canonical_schemas_and_provenance_validation(tmp_path: Path) -> None:
    pred = VQAPredictionRecord(
        prediction_id="p1",
        scene_id="s1",
        question_id="q1",
        template=TemplateType.METRIC_DISTANCE,
        ablation_cell=AblationCell.DFF_METRIC_PROMPT,
        depth_source=DepthSource.DFF,
        representation=RepresentationType.METRIC_PROMPT,
        model_id="google/gemini-2.5-pro",
        provider="openrouter",
        provenance=Provenance.CLOUD_API,
        prompt_hash="abc123",
        raw_response='{"answer": 1.25}',
        latency_ms=420.0,
        visual_tokens=256,
        text_tokens=32,
        completion_tokens=8,
        total_tokens=296,
    )
    out_p = write_jsonl_records(tmp_path / "preds.jsonl", [pred])
    reloaded = read_jsonl_records(out_p, VQAPredictionRecord)
    assert reloaded == [pred]

    # Mismatched ablation_cell vs (representation, depth_source) must fail validation
    with pytest.raises(ValidationError, match="inconsistent"):
        VQAPredictionRecord(
            prediction_id="p2",
            scene_id="s1",
            question_id="q1",
            template=TemplateType.METRIC_DISTANCE,
            ablation_cell=AblationCell.RGB_ONLY,
            depth_source=DepthSource.DFF,
            representation=RepresentationType.METRIC_PROMPT,
            model_id="m",
            provider="mlx_ios",
            provenance=Provenance.DEVICE_MEASURED,
            prompt_hash="abc",
        )


def test_lidar_ground_truth_valid_sparse_and_near_tie(tmp_path: Path) -> None:
    b_valid = make_vqa_bundle(tmp_path, "scene_valid", marker_depths_m=(0.80, 1.50, 2.40))
    _som, gts, _rgb, _ld, _lc = extract_scene_ground_truth(b_valid)
    assert len(gts) == 3
    assert all(m.is_valid for m in gts.values())
    assert gts[1].lidar_depth_m == pytest.approx(0.80, abs=1e-4)
    assert gts[2].lidar_depth_m == pytest.approx(1.50, abs=1e-4)
    assert gts[3].lidar_depth_m == pytest.approx(2.40, abs=1e-4)
    assert gts[1].valid_pixel_ratio == pytest.approx(1.0)

    # Sparse confidence marker [2] (idx=1)
    b_sparse = make_vqa_bundle(tmp_path, "scene_sparse", low_conf_marker_idx=1)
    _, gts_sparse, _, _, _ = extract_scene_ground_truth(
        b_sparse, config=GroundTruthConfig(min_confidence=2)
    )
    assert gts_sparse[1].is_valid is True
    assert gts_sparse[2].is_valid is False
    assert gts_sparse[2].valid_pixel_count == 0
    assert "zero_high_conf_lidar_pixels" in (gts_sparse[2].rejection_reason or "")


def test_suite_generation_templates_tie_guard_and_determinism(tmp_path: Path) -> None:
    # Markers [1]=1.00m and [2]=1.02m are within default 0.05m tie margin; [3]=2.20m is far
    b_tie = make_vqa_bundle(tmp_path, "scene_tie", marker_depths_m=(1.00, 1.02, 2.20))
    b_sparse = make_vqa_bundle(tmp_path, "scene_sparse", low_conf_marker_idx=2)

    out1 = tmp_path / "suite_1"
    out2 = tmp_path / "suite_2"
    res1 = generate_vqa_suite([b_tie, b_sparse], out1)
    res2 = generate_vqa_suite([b_tie, b_sparse], out2)

    # 3 metric_distance + 3 relative_ordinal + 3 depth_gap + 1 multi_object_ordering = 10 per scene
    assert res1.question_count == 20
    assert res1.rejected_count > 0

    # Deterministic SHA-256 across repeated runs
    h1_q = hashlib.sha256(res1.questions_path.read_bytes()).hexdigest()
    h2_q = hashlib.sha256(res2.questions_path.read_bytes()).hexdigest()
    h1_m = hashlib.sha256(res1.manifest_path.read_bytes()).hexdigest()
    h2_m = hashlib.sha256(res2.manifest_path.read_bytes()).hexdigest()
    assert h1_q == h2_q
    assert h1_m == h2_m
    assert len(res1.overlay_paths) == 2
    assert all(p.is_file() for p in res1.overlay_paths)

    questions = read_jsonl_records(res1.questions_path, VQAQuestionRecord)
    tie_qs = {q.question_id: q for q in questions if q.scene_id == "scene_tie"}
    # Near-tie (1, 2) must be ambiguous for relative_ordinal and multi_object_ordering, but retained for depth_gap & metric_distance
    assert tie_qs["scene_tie__relative_ordinal__1-2"].is_ambiguous is True
    assert tie_qs["scene_tie__relative_ordinal__1-2"].ground_truth.answer is None
    assert tie_qs["scene_tie__multi_object_ordering__1-2-3"].is_ambiguous is True
    assert tie_qs["scene_tie__relative_ordinal__1-3"].is_ambiguous is False
    assert tie_qs["scene_tie__relative_ordinal__1-3"].ground_truth.answer == 1
    assert tie_qs["scene_tie__depth_gap__1-2"].is_ambiguous is False
    assert tie_qs["scene_tie__depth_gap__1-2"].ground_truth.answer == pytest.approx(0.02, abs=1e-4)
    assert tie_qs["scene_tie__metric_distance__1"].ground_truth.answer == pytest.approx(1.00, abs=1e-4)

    # Sparse marker [3] in scene_sparse marks affected questions audit_rejected
    sparse_qs = {q.question_id: q for q in questions if q.scene_id == "scene_sparse"}
    assert sparse_qs["scene_sparse__metric_distance__3"].audit_status == AuditStatus.AUDIT_REJECTED
    assert sparse_qs["scene_sparse__metric_distance__1"].audit_status == AuditStatus.PENDING

    # Test manual QA manifest override & rejection reconciliation
    manifest = read_json_model(res1.manifest_path, QAAuditManifest)
    for sc in manifest.scenes:
        if sc.scene_id == "scene_tie":
            for m in sc.markers:
                if m.marker_id == 1:
                    m.status = AuditStatus.OVERRIDDEN
                    m.override_depth_m = 0.50
                elif m.marker_id == 2:
                    m.status = AuditStatus.APPROVED
                elif m.marker_id == 3:
                    m.status = AuditStatus.AUDIT_REJECTED
                    m.rejection_reason = "background_bleed"

    reconciled = apply_qa_audit_manifest(questions, manifest)
    rec_tie = {q.question_id: q for q in reconciled if q.scene_id == "scene_tie"}
    # Marker 1 overridden to 0.50m resolves the 1-2 tie!
    assert rec_tie["scene_tie__metric_distance__1"].audit_status == AuditStatus.OVERRIDDEN
    assert rec_tie["scene_tie__metric_distance__1"].ground_truth.answer == pytest.approx(0.50)
    assert rec_tie["scene_tie__relative_ordinal__1-2"].is_ambiguous is False
    assert rec_tie["scene_tie__relative_ordinal__1-2"].ground_truth.answer == 1
    assert rec_tie["scene_tie__depth_gap__1-2"].ground_truth.answer == pytest.approx(0.52, abs=1e-4)
    # Any question referencing marker 3 becomes audit_rejected
    assert rec_tie["scene_tie__metric_distance__3"].audit_status == AuditStatus.AUDIT_REJECTED
    assert rec_tie["scene_tie__multi_object_ordering__1-2-3"].audit_status == AuditStatus.AUDIT_REJECTED
