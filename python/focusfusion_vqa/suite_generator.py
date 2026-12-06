"""Deterministic SoM VQA question generator and QA audit overlay/manifest exporter."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from .ground_truth import (
    GroundTruthConfig,
    extract_scene_ground_truth,
    is_ordinal_ambiguous,
)
from .rendering import (
    RenderMarker,
    colorize_depth_turbo,
    draw_som_markers,
    encode_png_bytes,
    make_side_by_side_composite,
)
from .scene_io import discover_vqa_bundle_dirs
from .schemas import (
    AuditStatus,
    GroundTruthPayload,
    MarkerGroundTruth,
    QAAuditManifest,
    QAAuditMarkerEntry,
    QAAuditSceneEntry,
    TemplateType,
    VQAQuestionRecord,
    write_json_model,
    write_jsonl_records,
)


@dataclass(frozen=True)
class SuiteGenerationResult:
    """Artifacts produced by `generate_vqa_suite`."""

    questions_path: Path
    manifest_path: Path
    overlay_paths: tuple[Path, ...]
    question_count: int
    ambiguous_count: int
    rejected_count: int


def _render_qa_overlay(
    rgb_reference: np.ndarray,
    lidar_depth_m: np.ndarray,
    lidar_conf: np.ndarray,
    marker_gts: Sequence[MarkerGroundTruth],
    *,
    reference_width: int,
    min_confidence: int,
) -> Image.Image:
    rgb_img = Image.fromarray(rgb_reference, mode="RGB")
    render_markers = [
        RenderMarker(
            marker_id=m.marker_id,
            normalized_xy=m.normalized_xy,
            patch_radius=m.patch_radius,
            annotation_text=(
                f"{m.lidar_depth_m:.2f}m"
                if m.is_valid and m.lidar_depth_m is not None
                else "LOW_CONF"
            ),
            is_rejected=not m.is_valid,
        )
        for m in marker_gts
    ]
    marked_rgb = draw_som_markers(rgb_img, render_markers, reference_width=reference_width)

    valid_vals = lidar_depth_m[
        (lidar_conf >= min_confidence) & np.isfinite(lidar_depth_m) & (lidar_depth_m > 0.0)
    ]
    if valid_vals.size > 0:
        vmin = float(np.percentile(valid_vals, 2.0))
        vmax = max(float(np.percentile(valid_vals, 98.0)), vmin + 0.1)
    else:
        vmin, vmax = 0.25, 5.0

    depth_img, _, _ = colorize_depth_turbo(
        lidar_depth_m,
        confidence=lidar_conf,
        min_confidence=min_confidence,
        vmin=vmin,
        vmax=vmax,
        source_label=f"LiDAR (conf>={min_confidence})",
        markers=render_markers,
        reference_width=reference_width,
        output_size=rgb_img.size,
    )
    return make_side_by_side_composite(marked_rgb, depth_img)


def generate_scene_vqa_items(
    scene_id: str,
    marker_gt_by_id: dict[int, MarkerGroundTruth],
    *,
    config: GroundTruthConfig | None = None,
    target_marker_ids: tuple[int, ...] = (1, 2, 3),
) -> list[VQAQuestionRecord]:
    """Generate deterministic 4-template VQA items for one scene from extracted marker ground truth."""
    cfg = config or GroundTruthConfig()
    present_ids = [mid for mid in target_marker_ids if mid in marker_gt_by_id]
    if not present_ids:
        return []

    questions: list[VQAQuestionRecord] = []

    def _audit_for(mids: Sequence[int]) -> tuple[AuditStatus, str | None]:
        reasons = [
            f"[{mid}]: {marker_gt_by_id[mid].rejection_reason}"
            for mid in mids
            if not marker_gt_by_id[mid].is_valid
        ]
        if reasons:
            return AuditStatus.AUDIT_REJECTED, "; ".join(reasons)
        return AuditStatus.PENDING, None

    # 1. Per-marker metric_distance
    for mid in present_ids:
        m = marker_gt_by_id[mid]
        audit_status, rej_reason = _audit_for([mid])
        gt_val = round(float(m.lidar_depth_m), 4) if m.lidar_depth_m is not None else None
        depths_map = {str(mid): round(float(m.lidar_depth_m), 4)} if m.lidar_depth_m is not None else {}
        questions.append(
            VQAQuestionRecord(
                question_id=f"{scene_id}__metric_distance__{mid}",
                scene_id=scene_id,
                template=TemplateType.METRIC_DISTANCE,
                marker_ids=[mid],
                question_text=(
                    f"Estimate the metric distance in meters from the camera to marker [{mid}]. "
                    f'Respond strictly with JSON: {{"answer": <distance_meters>}}.'
                ),
                expected_json_schema={
                    "type": "object",
                    "properties": {"answer": {"type": "number", "exclusiveMinimum": 0}},
                    "required": ["answer"],
                },
                ground_truth=GroundTruthPayload(
                    answer=gt_val,
                    unit="m",
                    marker_depths_m=depths_map,
                    min_separation_m=None,
                ),
                marker_stats=[m],
                is_ambiguous=False,
                ambiguity_reason=None,
                audit_status=audit_status,
                rejection_reason=rej_reason,
            )
        )

    # 2. Pairwise relative_ordinal and depth_gap
    for m_a, m_b in itertools.combinations(present_ids, 2):
        gt_a = marker_gt_by_id[m_a]
        gt_b = marker_gt_by_id[m_b]
        audit_status, rej_reason = _audit_for([m_a, m_b])

        depths_map: dict[str, float] = {}
        if gt_a.lidar_depth_m is not None:
            depths_map[str(m_a)] = round(float(gt_a.lidar_depth_m), 4)
        if gt_b.lidar_depth_m is not None:
            depths_map[str(m_b)] = round(float(gt_b.lidar_depth_m), 4)

        if gt_a.lidar_depth_m is not None and gt_b.lidar_depth_m is not None:
            sep = abs(float(gt_a.lidar_depth_m) - float(gt_b.lidar_depth_m))
            ambig, _ = is_ordinal_ambiguous([gt_a.lidar_depth_m, gt_b.lidar_depth_m], cfg.min_ordinal_margin_m)
            closer = m_a if gt_a.lidar_depth_m < gt_b.lidar_depth_m else m_b
            ord_answer: int | None = None if ambig else closer
            ord_reason = (
                f"separation_m={sep:.4f}<min_ordinal_margin_m={cfg.min_ordinal_margin_m:.4f}"
                if ambig
                else None
            )
            gap_answer: float | None = round(sep, 4)
        else:
            sep = None
            ambig = True
            ord_answer = None
            ord_reason = "missing_lidar_depth"
            gap_answer = None

        questions.append(
            VQAQuestionRecord(
                question_id=f"{scene_id}__relative_ordinal__{m_a}-{m_b}",
                scene_id=scene_id,
                template=TemplateType.RELATIVE_ORDINAL,
                marker_ids=[m_a, m_b],
                question_text=(
                    f"Which marker is closer to the camera, [{m_a}] or [{m_b}]? "
                    f'Respond strictly with JSON: {{"answer": <marker_id_int>}}.'
                ),
                expected_json_schema={
                    "type": "object",
                    "properties": {"answer": {"type": "integer", "enum": [m_a, m_b]}},
                    "required": ["answer"],
                },
                ground_truth=GroundTruthPayload(
                    answer=ord_answer,
                    unit="marker_id",
                    marker_depths_m=depths_map,
                    min_separation_m=round(sep, 4) if sep is not None else None,
                ),
                marker_stats=[gt_a, gt_b],
                is_ambiguous=ambig,
                ambiguity_reason=ord_reason,
                audit_status=audit_status,
                rejection_reason=rej_reason,
            )
        )

        questions.append(
            VQAQuestionRecord(
                question_id=f"{scene_id}__depth_gap__{m_a}-{m_b}",
                scene_id=scene_id,
                template=TemplateType.DEPTH_GAP,
                marker_ids=[m_a, m_b],
                question_text=(
                    f"Estimate the absolute depth separation in meters between marker [{m_a}] and marker [{m_b}]. "
                    f'Respond strictly with JSON: {{"answer": <gap_meters>}}.'
                ),
                expected_json_schema={
                    "type": "object",
                    "properties": {"answer": {"type": "number", "minimum": 0}},
                    "required": ["answer"],
                },
                ground_truth=GroundTruthPayload(
                    answer=gap_answer,
                    unit="m",
                    marker_depths_m=depths_map,
                    min_separation_m=round(sep, 4) if sep is not None else None,
                ),
                marker_stats=[gt_a, gt_b],
                is_ambiguous=False,
                ambiguity_reason=None,
                audit_status=audit_status,
                rejection_reason=rej_reason,
            )
        )

    # 3. Three-marker multi_object_ordering
    if len(present_ids) >= 3:
        mids = list(present_ids[:3])
        gts = [marker_gt_by_id[mid] for mid in mids]
        audit_status, rej_reason = _audit_for(mids)
        depths_map = {
            str(mid): round(float(marker_gt_by_id[mid].lidar_depth_m), 4)
            for mid in mids
            if marker_gt_by_id[mid].lidar_depth_m is not None
        }
        if all(marker_gt_by_id[mid].lidar_depth_m is not None for mid in mids):
            depth_vals = [float(marker_gt_by_id[mid].lidar_depth_m) for mid in mids]
            ambig, min_sep = is_ordinal_ambiguous(depth_vals, cfg.min_ordinal_margin_m)
            ordered = [mid for mid, _ in sorted(zip(mids, depth_vals), key=lambda x: (x[1], x[0]))]
            order_answer: list[int] | None = None if ambig else ordered
            order_reason = (
                f"min_separation_m={min_sep:.4f}<min_ordinal_margin_m={cfg.min_ordinal_margin_m:.4f}"
                if ambig and min_sep is not None
                else None
            )
        else:
            ambig = True
            min_sep = None
            order_answer = None
            order_reason = "missing_lidar_depth"

        marker_tag = "-".join(str(x) for x in mids)
        questions.append(
            VQAQuestionRecord(
                question_id=f"{scene_id}__multi_object_ordering__{marker_tag}",
                scene_id=scene_id,
                template=TemplateType.MULTI_OBJECT_ORDERING,
                marker_ids=mids,
                question_text=(
                    f"Order markers [{mids[0]}], [{mids[1]}], and [{mids[2]}] from closest to farthest from the camera. "
                    f'Respond strictly with JSON: {{"answer": [<closest_id>, <middle_id>, <farthest_id>]}}.'
                ),
                expected_json_schema={
                    "type": "object",
                    "properties": {
                        "answer": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 3,
                            "maxItems": 3,
                        }
                    },
                    "required": ["answer"],
                },
                ground_truth=GroundTruthPayload(
                    answer=order_answer,
                    unit="marker_order",
                    marker_depths_m=depths_map,
                    min_separation_m=round(min_sep, 4) if min_sep is not None else None,
                ),
                marker_stats=gts,
                is_ambiguous=ambig,
                ambiguity_reason=order_reason,
                audit_status=audit_status,
                rejection_reason=rej_reason,
            )
        )

    return questions


def generate_vqa_suite(
    bundle_inputs: Sequence[str | Path],
    output_dir: str | Path,
    *,
    config: GroundTruthConfig | None = None,
    created_at_iso8601: str = "2026-01-01T00:00:00Z",
) -> SuiteGenerationResult:
    """Generate `vqa_questions.jsonl`, `qa_audit_manifest.json`, and visual QA overlays."""
    cfg = config or GroundTruthConfig()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    overlays_dir = out_root / "qa_overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    bundle_dirs = discover_vqa_bundle_dirs(list(bundle_inputs))
    all_questions: list[VQAQuestionRecord] = []
    manifest_scenes: list[QAAuditSceneEntry] = []
    overlay_paths: list[Path] = []

    for bdir in sorted(bundle_dirs, key=lambda p: p.name):
        som, marker_gt, rgb_ref, lidar_depth, lidar_conf = extract_scene_ground_truth(
            bdir, config=cfg
        )
        scene_questions = generate_scene_vqa_items(
            som.scene_id,
            marker_gt,
            config=cfg,
        )
        all_questions.extend(scene_questions)

        ordered_gts = [marker_gt[mid] for mid in sorted(marker_gt)]
        overlay_img = _render_qa_overlay(
            rgb_ref,
            lidar_depth,
            lidar_conf,
            ordered_gts,
            reference_width=som.reference_width,
            min_confidence=cfg.min_confidence,
        )
        overlay_path = overlays_dir / f"{som.scene_id}_qa.png"
        overlay_path.write_bytes(encode_png_bytes(overlay_img))
        overlay_paths.append(overlay_path)

        marker_entries: list[QAAuditMarkerEntry] = []
        for m in ordered_gts:
            q_ids = [q.question_id for q in scene_questions if m.marker_id in q.marker_ids]
            marker_entries.append(
                QAAuditMarkerEntry(
                    marker_id=m.marker_id,
                    normalized_xy=m.normalized_xy,
                    patch_radius=m.patch_radius,
                    lidar_depth_m=round(m.lidar_depth_m, 4) if m.lidar_depth_m is not None else None,
                    lidar_iqr_m=round(m.lidar_iqr_m, 4) if m.lidar_iqr_m is not None else None,
                    valid_pixel_count=m.valid_pixel_count,
                    total_pixel_count=m.total_pixel_count,
                    valid_pixel_ratio=round(m.valid_pixel_ratio, 4),
                    status=AuditStatus.PENDING if m.is_valid else AuditStatus.AUDIT_REJECTED,
                    rejection_reason=m.rejection_reason,
                    override_depth_m=None,
                    reviewer_notes="",
                    question_ids=q_ids,
                )
            )

        manifest_scenes.append(
            QAAuditSceneEntry(
                scene_id=som.scene_id,
                overlay_image_path=f"qa_overlays/{som.scene_id}_qa.png",
                markers=marker_entries,
            )
        )

    all_questions.sort(key=lambda q: (q.scene_id, q.question_id))
    manifest_scenes.sort(key=lambda s: s.scene_id)

    manifest = QAAuditManifest(
        created_at_iso8601=created_at_iso8601,
        min_confidence=cfg.min_confidence,
        min_valid_pixels=cfg.min_valid_pixels,
        min_valid_ratio=cfg.min_valid_ratio,
        min_ordinal_margin_m=cfg.min_ordinal_margin_m,
        scenes=manifest_scenes,
    )

    questions_path = write_jsonl_records(out_root / "vqa_questions.jsonl", all_questions)
    manifest_path = write_json_model(out_root / "qa_audit_manifest.json", manifest)

    return SuiteGenerationResult(
        questions_path=questions_path,
        manifest_path=manifest_path,
        overlay_paths=tuple(overlay_paths),
        question_count=len(all_questions),
        ambiguous_count=sum(1 for q in all_questions if q.is_ambiguous),
        rejected_count=sum(1 for q in all_questions if q.audit_status == AuditStatus.AUDIT_REJECTED),
    )


def apply_qa_audit_manifest(
    questions: Sequence[VQAQuestionRecord],
    manifest: QAAuditManifest,
) -> list[VQAQuestionRecord]:
    """Apply marker-level and question-level QA audit decisions/overrides onto VQA questions."""
    scene_map = {s.scene_id: s for s in manifest.scenes}
    updated: list[VQAQuestionRecord] = []

    for q in questions:
        scene_entry = scene_map.get(q.scene_id)
        if scene_entry is None:
            updated.append(q)
            continue

        marker_entries = {m.marker_id: m for m in scene_entry.markers}
        q_override_map = {ov.question_id: ov for ov in scene_entry.question_overrides}

        # Check marker-level rejections or overrides
        rej_reasons: list[str] = []
        all_approved = True
        any_overridden = False
        new_depths = dict(q.ground_truth.marker_depths_m)

        for mid in q.marker_ids:
            me = marker_entries.get(mid)
            if me is None:
                all_approved = False
                continue
            if me.status == AuditStatus.AUDIT_REJECTED:
                rej_reasons.append(f"[{mid}]: {me.rejection_reason or me.reviewer_notes or 'audit_rejected'}")
                all_approved = False
            elif me.status == AuditStatus.OVERRIDDEN and me.override_depth_m is not None:
                new_depths[str(mid)] = round(float(me.override_depth_m), 4)
                any_overridden = True
            elif me.status == AuditStatus.PENDING:
                all_approved = False

        new_gt = q.ground_truth.model_copy(deep=True)
        new_gt.marker_depths_m = new_depths
        new_is_ambig = q.is_ambiguous
        new_ambig_reason = q.ambiguity_reason

        if any_overridden and not rej_reasons:
            if new_gt.original_answer is None:
                new_gt.original_answer = q.ground_truth.answer
            if q.template == TemplateType.METRIC_DISTANCE:
                mid = q.marker_ids[0]
                if str(mid) in new_depths:
                    new_gt.answer = round(float(new_depths[str(mid)]), 4)
            elif q.template == TemplateType.DEPTH_GAP:
                m_a, m_b = q.marker_ids[0], q.marker_ids[1]
                if str(m_a) in new_depths and str(m_b) in new_depths:
                    sep = abs(new_depths[str(m_a)] - new_depths[str(m_b)])
                    new_gt.answer = round(sep, 4)
                    new_gt.min_separation_m = round(sep, 4)
            elif q.template == TemplateType.RELATIVE_ORDINAL:
                m_a, m_b = q.marker_ids[0], q.marker_ids[1]
                if str(m_a) in new_depths and str(m_b) in new_depths:
                    d_a, d_b = new_depths[str(m_a)], new_depths[str(m_b)]
                    sep = abs(d_a - d_b)
                    new_is_ambig = sep < manifest.min_ordinal_margin_m
                    new_gt.min_separation_m = round(sep, 4)
                    if new_is_ambig:
                        new_gt.answer = None
                        new_ambig_reason = f"separation_m={sep:.4f}<min_ordinal_margin_m={manifest.min_ordinal_margin_m:.4f}"
                    else:
                        new_gt.answer = m_a if d_a < d_b else m_b
                        new_ambig_reason = None
            elif q.template == TemplateType.MULTI_OBJECT_ORDERING:
                if all(str(mid) in new_depths for mid in q.marker_ids):
                    vals = [new_depths[str(mid)] for mid in q.marker_ids]
                    new_is_ambig, min_sep = is_ordinal_ambiguous(vals, manifest.min_ordinal_margin_m)
                    new_gt.min_separation_m = round(min_sep, 4) if min_sep is not None else None
                    if new_is_ambig:
                        new_gt.answer = None
                        new_ambig_reason = (
                            f"min_separation_m={min_sep:.4f}<min_ordinal_margin_m={manifest.min_ordinal_margin_m:.4f}"
                            if min_sep is not None
                            else "missing_depth"
                        )
                    else:
                        new_gt.answer = [
                            mid for mid, _ in sorted(zip(q.marker_ids, vals), key=lambda x: (x[1], x[0]))
                        ]
                        new_ambig_reason = None

        # Question-level override takes precedence if present
        q_ov = q_override_map.get(q.question_id)
        if q_ov is not None:
            if q_ov.status == AuditStatus.AUDIT_REJECTED:
                status = AuditStatus.AUDIT_REJECTED
                rej_reason = q_ov.rejection_reason or q_ov.reviewer_notes or "question_audit_rejected"
            elif q_ov.status == AuditStatus.OVERRIDDEN:
                status = AuditStatus.OVERRIDDEN
                rej_reason = None
                if q_ov.override_answer is not None:
                    if new_gt.original_answer is None:
                        new_gt.original_answer = q.ground_truth.answer
                    new_gt.answer = q_ov.override_answer
                    new_is_ambig = False
                    new_ambig_reason = None
            elif q_ov.status == AuditStatus.APPROVED:
                status = AuditStatus.APPROVED if not rej_reasons else AuditStatus.AUDIT_REJECTED
                rej_reason = "; ".join(rej_reasons) if rej_reasons else None
            else:
                status = AuditStatus.PENDING
                rej_reason = None
        else:
            if rej_reasons:
                status = AuditStatus.AUDIT_REJECTED
                rej_reason = "; ".join(rej_reasons)
            elif any_overridden:
                status = AuditStatus.OVERRIDDEN
                rej_reason = None
            elif all_approved and scene_entry.markers:
                status = AuditStatus.APPROVED
                rej_reason = None
            else:
                status = q.audit_status
                rej_reason = q.rejection_reason

        updated.append(
            q.model_copy(
                update={
                    "ground_truth": new_gt,
                    "is_ambiguous": new_is_ambig,
                    "ambiguity_reason": new_ambig_reason,
                    "audit_status": status,
                    "rejection_reason": rej_reason,
                }
            )
        )

    return updated
