"""Ingestion adapter converting iPhone 13 Pro `ondevice_vlm_runs.json` into unified VQA predictions."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Sequence

from .ablation_builder import estimate_text_tokens
from .scene_io import discover_vqa_bundle_dirs
from .schemas import (
    AblationCell,
    DepthSource,
    Provenance,
    RepresentationType,
    RunStatus,
    TemplateType,
    VQAPredictionRecord,
    VQAQuestionRecord,
)


_WS_RE = re.compile(r"\s+")
_JSON_SUFFIX_RE = re.compile(r"\s*Respond strictly with JSON:.*$", re.IGNORECASE)


def _normalize_question(text: str) -> str:
    return _WS_RE.sub(" ", text.strip()).lower()


def _strip_json_suffix(text: str) -> str:
    return _WS_RE.sub(" ", _JSON_SUFFIX_RE.sub("", text.strip())).lower()


def _infer_template_from_question(question: str) -> TemplateType:
    low = question.lower()
    if "order markers" in low or "closest to farthest" in low:
        return TemplateType.MULTI_OBJECT_ORDERING
    if "depth separation" in low or "depth gap" in low or "between marker" in low:
        return TemplateType.DEPTH_GAP
    if "which marker is closer" in low or "which is closer" in low:
        return TemplateType.RELATIVE_ORDINAL
    return TemplateType.METRIC_DISTANCE


def _match_question(
    raw_run: dict[str, Any],
    questions_by_id: dict[str, VQAQuestionRecord],
    questions_by_scene: dict[str, list[VQAQuestionRecord]],
) -> tuple[str, TemplateType]:
    explicit_qid = raw_run.get("question_id")
    if isinstance(explicit_qid, str) and explicit_qid in questions_by_id:
        q = questions_by_id[explicit_qid]
        return q.question_id, q.template

    scene_id = str(raw_run.get("scene_id", ""))
    q_text = str(raw_run.get("question", ""))
    norm_q = _normalize_question(q_text)
    stripped_q = _strip_json_suffix(q_text)

    for q in questions_by_scene.get(scene_id, []):
        if _normalize_question(q.question_text) == norm_q:
            return q.question_id, q.template
    for q in questions_by_scene.get(scene_id, []):
        if _strip_json_suffix(q.question_text) == stripped_q:
            return q.question_id, q.template

    explicit_tpl = raw_run.get("template")
    tpl = TemplateType(explicit_tpl) if isinstance(explicit_tpl, str) else _infer_template_from_question(q_text)
    if isinstance(explicit_qid, str) and explicit_qid.strip():
        return explicit_qid.strip(), tpl
    q_digest = hashlib.sha256(f"{scene_id}\x00{norm_q}".encode("utf-8")).hexdigest()[:12]
    return f"{scene_id}__unmatched__{q_digest}", tpl


def ingest_ondevice_run_file(
    run_log_path: str | Path,
    *,
    questions: Sequence[VQAQuestionRecord] = (),
    include_simulator: bool = False,
) -> list[VQAPredictionRecord]:
    """Ingest one `ondevice_vlm_runs.json` file into unified `VQAPredictionRecord` objects."""
    src = Path(run_log_path)
    if not src.is_file():
        raise FileNotFoundError(f"Missing ondevice_vlm_runs.json: {src}")

    payload = json.loads(src.read_text(encoding="utf-8"))
    if str(payload.get("schema_version", "1.0")) != "1.0":
        raise ValueError(f"Unsupported ondevice_vlm_runs schema_version in {src}")
    runs = payload.get("runs", [])
    if not isinstance(runs, list):
        raise ValueError(f"Invalid runs array in {src}")

    questions_by_id = {q.question_id: q for q in questions}
    questions_by_scene: dict[str, list[VQAQuestionRecord]] = {}
    for q in questions:
        questions_by_scene.setdefault(q.scene_id, []).append(q)

    records: list[VQAPredictionRecord] = []
    for raw in runs:
        if not isinstance(raw, dict):
            continue
        prov_raw = str(raw.get("provenance", "device_measured")).strip()
        provenance = Provenance(prov_raw)
        if provenance == Provenance.SIMULATOR and not include_simulator:
            continue

        condition = RepresentationType(str(raw["condition"]))
        depth_source = DepthSource(str(raw["depth_source"]))
        cell = AblationCell.from_pair(condition, depth_source)

        question_id, template = _match_question(raw, questions_by_id, questions_by_scene)
        scene_id = str(raw.get("scene_id") or payload.get("scene_id") or src.parent.name)
        formatted_prompt = str(raw.get("formatted_prompt") or raw.get("question") or "")
        prompt_hash = hashlib.sha256(
            f"{question_id}\x00{cell.value}\x00{formatted_prompt}".encode("utf-8")
        ).hexdigest()

        prompt_tokens_raw = raw.get("prompt_tokens")
        prompt_tokens = int(prompt_tokens_raw) if prompt_tokens_raw is not None else None
        generated_tokens = int(raw.get("generated_tokens", 0) or 0)

        explicit_vis = raw.get("visual_tokens")
        explicit_txt = raw.get("text_tokens")
        token_split_estimated = False
        if explicit_vis is not None and explicit_txt is not None:
            visual_tokens: int | None = int(explicit_vis)
            text_tokens: int | None = int(explicit_txt)
        elif prompt_tokens is not None:
            est_text = min(prompt_tokens, estimate_text_tokens(formatted_prompt))
            text_tokens = est_text
            visual_tokens = max(0, prompt_tokens - est_text)
            token_split_estimated = True
        else:
            text_tokens = estimate_text_tokens(formatted_prompt)
            visual_tokens = None
            token_split_estimated = True

        total_tokens = (
            (prompt_tokens + generated_tokens)
            if prompt_tokens is not None
            else ((text_tokens or 0) + (visual_tokens or 0) + generated_tokens)
        )

        run_id = str(raw.get("run_id") or hashlib.sha256(
            f"{scene_id}\x00{question_id}\x00{cell.value}\x00{raw.get('timestamp_iso8601', '')}".encode("utf-8")
        ).hexdigest()[:16])

        records.append(
            VQAPredictionRecord(
                prediction_id=f"ondevice__{run_id}",
                scene_id=scene_id,
                question_id=question_id,
                template=template,
                ablation_cell=cell,
                depth_source=depth_source,
                representation=condition,
                model_id=str(raw["model_id"]),
                provider="mlx_ios",
                provenance=provenance,
                prompt_hash=prompt_hash,
                raw_response=str(raw.get("response_text", "")),
                latency_ms=float(raw["total_latency_ms"]) if raw.get("total_latency_ms") is not None else None,
                ttft_ms=float(raw["ttft_ms"]) if raw.get("ttft_ms") is not None else None,
                decode_tok_per_sec=(
                    float(raw["decode_tok_per_sec"]) if raw.get("decode_tok_per_sec") is not None else None
                ),
                peak_ram_mb=(
                    float(raw["peak_phys_footprint_mb"])
                    if raw.get("peak_phys_footprint_mb") is not None
                    else None
                ),
                visual_tokens=visual_tokens,
                text_tokens=text_tokens,
                completion_tokens=generated_tokens,
                total_tokens=total_tokens,
                cost_usd=None,
                status=RunStatus(str(raw.get("status", "completed"))),
                error_message=raw.get("error_message"),
                metadata={
                    "run_id": run_id,
                    "timestamp_iso8601": raw.get("timestamp_iso8601"),
                    "metric_summary": raw.get("metric_summary"),
                    "is_composite_image": bool(raw.get("is_composite_image", False)),
                    "start_phys_footprint_mb": raw.get("start_phys_footprint_mb"),
                    "end_phys_footprint_mb": raw.get("end_phys_footprint_mb"),
                    "start_available_memory_mb": raw.get("start_available_memory_mb"),
                    "min_available_memory_mb": raw.get("min_available_memory_mb"),
                    "end_available_memory_mb": raw.get("end_available_memory_mb"),
                    "thermal_state_start": raw.get("thermal_state_start"),
                    "thermal_state_peak": raw.get("thermal_state_peak"),
                    "thermal_state_end": raw.get("thermal_state_end"),
                    "token_split_estimated": token_split_estimated,
                    "source_file": str(src),
                },
            )
        )
    return records


def ingest_ondevice_runs_from_bundles(
    inputs: Sequence[str | Path],
    *,
    questions: Sequence[VQAQuestionRecord] = (),
    include_simulator: bool = False,
) -> list[VQAPredictionRecord]:
    """Discover `ondevice_vlm_runs.json` files across bundle dirs or direct JSON file paths."""
    records: list[VQAPredictionRecord] = []
    seen_files: set[Path] = set()
    for raw in inputs:
        p = Path(raw).resolve()
        if p.is_file() and p.suffix == ".json":
            if p not in seen_files:
                seen_files.add(p)
                records.extend(
                    ingest_ondevice_run_file(
                        p, questions=questions, include_simulator=include_simulator
                    )
                )
        else:
            for bdir in discover_vqa_bundle_dirs([p]):
                run_file = bdir / "ondevice_vlm_runs.json"
                if run_file.is_file() and run_file not in seen_files:
                    seen_files.add(run_file)
                    records.extend(
                        ingest_ondevice_run_file(
                            run_file, questions=questions, include_simulator=include_simulator
                        )
                    )
    return records
