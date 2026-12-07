"""CLI entrypoint for the FocusFusion Spatial Reasoning Benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .ablation_builder import AblationConfig
from .correlation import run_track_b_correlation
from .ground_truth import GroundTruthConfig
from .ondevice_ingestion import ingest_ondevice_runs_from_bundles
from .pareto_and_reporting import export_vqa_reports
from .parser_and_scorer import score_predictions
from .runners import (
    OPENROUTER_FRONTIER_PRESETS,
    OfflineQuantizedVLMRunner,
    OpenRouterConfig,
    OpenRouterVLMRunner,
    fetch_openrouter_vision_models,
    resolve_openrouter_model_id,
)
from .scene_io import VQASceneAssets, discover_vqa_bundle_dirs, load_vqa_scene_assets
from .schemas import (
    ALL_SEVEN_ABLATION_CELLS,
    AblationCell,
    QAAuditManifest,
    VQAPredictionRecord,
    VQAQuestionRecord,
    read_json_model,
    read_jsonl_records,
    write_jsonl_records,
)
from .suite_generator import apply_qa_audit_manifest, generate_vqa_suite


def _load_scenes_map(inputs: Sequence[Path]) -> dict[str, VQASceneAssets]:
    scenes: dict[str, VQASceneAssets] = {}
    for bdir in discover_vqa_bundle_dirs(list(inputs)):
        assets = load_vqa_scene_assets(bdir)
        scenes[assets.scene_id] = assets
    return scenes


def _cmd_generate(args: argparse.Namespace) -> int:
    cfg = GroundTruthConfig(
        min_confidence=args.min_confidence,
        min_valid_pixels=args.min_valid_pixels,
        min_valid_ratio=args.min_valid_ratio,
        min_ordinal_margin_m=args.min_ordinal_margin_m,
    )
    res = generate_vqa_suite(args.bundles, args.out_dir, config=cfg)
    print(
        f"[Spatial Reasoning Benchmark] generated {res.question_count} questions "
        f"(ambiguous={res.ambiguous_count}, rejected={res.rejected_count}) -> {res.questions_path}"
    )
    return 0


def _cmd_apply_audit(args: argparse.Namespace) -> int:
    questions = read_jsonl_records(args.questions, VQAQuestionRecord)
    manifest = read_json_model(args.manifest, QAAuditManifest)
    updated = apply_qa_audit_manifest(questions, manifest)
    out_path = write_jsonl_records(args.out or args.questions, updated)
    print(f"[Spatial Reasoning Benchmark] updated {len(updated)} questions -> {out_path}")
    return 0


def _cmd_list_openrouter(args: argparse.Namespace) -> int:
    print("Built-in OpenRouter frontier presets (pass alias or any OpenRouter org/model slug):")
    for alias, slug in sorted(OPENROUTER_FRONTIER_PRESETS.items()):
        print(f"  {alias:22s} -> {slug}")
    if args.live:
        models = fetch_openrouter_vision_models()
        if args.filter:
            q = args.filter.lower()
            models = [m for m in models if q in str(m.get("id", "")).lower() or q in str(m.get("name", "")).lower()]
        print(f"\nLive OpenRouter vision models ({len(models)} matching):")
        for m in models:
            print(f"  {m.get('id')}  (ctx={m.get('context_length')})")
    return 0


def _cmd_run_cloud(args: argparse.Namespace) -> int:
    scenes = _load_scenes_map(args.bundles)
    questions = read_jsonl_records(args.questions, VQAQuestionRecord)
    cells = [AblationCell(c) for c in args.cells] if args.cells else list(ALL_SEVEN_ABLATION_CELLS)
    resolved_models = [resolve_openrouter_model_id(m) for m in args.models]

    runner = OpenRouterVLMRunner(
        cache_dir=args.cache_dir,
        config=OpenRouterConfig(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_concurrency=args.concurrency,
            use_json_mode=not args.no_json_mode,
            reasoning_effort=args.reasoning_effort,
        ),
    )
    ab_cfg = AblationConfig(
        supports_multiple_images=not args.single_image,
        max_long_edge=args.max_long_edge,
    )
    preds = runner.run_matrix(
        scenes,
        questions,
        resolved_models,
        cells,
        ablation_config=ab_cfg,
        skip_audit_rejected=not args.include_rejected,
    )
    out_path = write_jsonl_records(args.out_predictions, preds)
    print(f"[Spatial Reasoning Benchmark] OpenRouter evaluated {len(preds)} predictions across {resolved_models} -> {out_path}")
    return 0


def _cmd_run_offline(args: argparse.Namespace) -> int:
    scenes = _load_scenes_map(args.bundles)
    questions = read_jsonl_records(args.questions, VQAQuestionRecord)
    cells = [AblationCell(c) for c in args.cells] if args.cells else list(ALL_SEVEN_ABLATION_CELLS)
    runner = OfflineQuantizedVLMRunner(
        model_id=args.model,
        cache_dir=args.cache_dir,
        device=args.device,
        max_new_tokens=args.max_tokens,
    )
    ab_cfg = AblationConfig(
        supports_multiple_images=not args.single_image,
        max_long_edge=args.max_long_edge,
    )
    preds = runner.run_matrix(
        scenes,
        questions,
        cells,
        ablation_config=ab_cfg,
        skip_audit_rejected=not args.include_rejected,
    )
    out_path = write_jsonl_records(args.out_predictions, preds)
    print(f"[Spatial Reasoning Benchmark] Offline quantized evaluated {len(preds)} predictions -> {out_path}")
    return 0


def _cmd_ingest_ondevice(args: argparse.Namespace) -> int:
    questions = read_jsonl_records(args.questions, VQAQuestionRecord) if args.questions else []
    preds = ingest_ondevice_runs_from_bundles(
        args.bundles,
        questions=questions,
        include_simulator=args.include_simulator,
    )
    out_path = write_jsonl_records(args.out_predictions, preds)
    print(f"[Spatial Reasoning Benchmark] Ingested {len(preds)} on-device records -> {out_path}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    questions = read_jsonl_records(args.questions, VQAQuestionRecord)
    if args.manifest:
        manifest = read_json_model(args.manifest, QAAuditManifest)
        questions = apply_qa_audit_manifest(questions, manifest)

    preds: list[VQAPredictionRecord] = []
    for pred_path in args.predictions:
        preds.extend(read_jsonl_records(pred_path, VQAPredictionRecord))

    scored = score_predictions(
        preds, questions, require_approved=args.require_approved
    )
    rep = export_vqa_reports(scored, args.out_dir)

    corr_msg = ""
    if args.bundles:
        scenes = _load_scenes_map(args.bundles)
        corr = run_track_b_correlation(
            scored,
            scenes,
            args.out_dir,
            track_b_manifest_path=args.track_b_manifest,
        )
        corr_msg = f" | correlation_samples={corr.joined_rows_count}"

    print(
        f"[Spatial Reasoning Benchmark] scored={len(scored)} predictions -> {rep.pareto_csv}{corr_msg}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FocusFusion Spatial Reasoning Benchmark CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate vqa_questions.jsonl and qa_audit_manifest.json")
    p_gen.add_argument("bundles", nargs="+", type=Path)
    p_gen.add_argument("--out-dir", type=Path, required=True)
    p_gen.add_argument("--min-confidence", type=int, default=2)
    p_gen.add_argument("--min-valid-pixels", type=int, default=5)
    p_gen.add_argument("--min-valid-ratio", type=float, default=0.25)
    p_gen.add_argument("--min-ordinal-margin-m", type=float, default=0.05)
    p_gen.set_defaults(func=_cmd_generate)

    p_aud = sub.add_parser("apply-audit", help="Apply qa_audit_manifest.json decisions onto vqa_questions.jsonl")
    p_aud.add_argument("--questions", type=Path, required=True)
    p_aud.add_argument("--manifest", type=Path, required=True)
    p_aud.add_argument("--out", type=Path, default=None)
    p_aud.set_defaults(func=_cmd_apply_audit)

    p_list = sub.add_parser("list-openrouter-models", help="List OpenRouter vision-capable frontier models")
    p_list.add_argument("--live", action="store_true", help="Query OpenRouter /models API")
    p_list.add_argument("--filter", type=str, default=None)
    p_list.set_defaults(func=_cmd_list_openrouter)

    p_cloud = sub.add_parser("run-cloud", help="Run OpenRouter frontier VLMs across the 7 ablation cells")
    p_cloud.add_argument("bundles", nargs="+", type=Path)
    p_cloud.add_argument("--questions", type=Path, required=True)
    p_cloud.add_argument("--models", nargs="+", required=True, help="OpenRouter aliases or org/model slugs")
    p_cloud.add_argument("--cells", nargs="*", choices=[c.value for c in ALL_SEVEN_ABLATION_CELLS], default=None)
    p_cloud.add_argument("--cache-dir", type=Path, required=True)
    p_cloud.add_argument("--out-predictions", type=Path, required=True)
    p_cloud.add_argument("--temperature", type=float, default=0.0)
    p_cloud.add_argument("--max-tokens", type=int, default=256)
    p_cloud.add_argument("--concurrency", type=int, default=4)
    p_cloud.add_argument("--max-long-edge", type=int, default=896)
    p_cloud.add_argument("--single-image", action="store_true")
    p_cloud.add_argument("--no-json-mode", action="store_true")
    p_cloud.add_argument("--reasoning-effort", choices=["minimal", "low", "medium", "high"], default=None)
    p_cloud.add_argument("--include-rejected", action="store_true")
    p_cloud.set_defaults(func=_cmd_run_cloud)

    p_off = sub.add_parser("run-offline", help="Run optional offline_quantized local VLM baseline")
    p_off.add_argument("bundles", nargs="+", type=Path)
    p_off.add_argument("--questions", type=Path, required=True)
    p_off.add_argument("--model", required=True)
    p_off.add_argument("--cells", nargs="*", choices=[c.value for c in ALL_SEVEN_ABLATION_CELLS], default=None)
    p_off.add_argument("--cache-dir", type=Path, required=True)
    p_off.add_argument("--out-predictions", type=Path, required=True)
    p_off.add_argument("--device", default="auto")
    p_off.add_argument("--max-tokens", type=int, default=128)
    p_off.add_argument("--max-long-edge", type=int, default=896)
    p_off.add_argument("--single-image", action="store_true")
    p_off.add_argument("--include-rejected", action="store_true")
    p_off.set_defaults(func=_cmd_run_offline)

    p_ing = sub.add_parser("ingest-ondevice", help="Ingest ondevice_vlm_runs.json into vqa_predictions.jsonl")
    p_ing.add_argument("bundles", nargs="+", type=Path)
    p_ing.add_argument("--questions", type=Path, default=None)
    p_ing.add_argument("--out-predictions", type=Path, required=True)
    p_ing.add_argument("--include-simulator", action="store_true")
    p_ing.set_defaults(func=_cmd_ingest_ondevice)

    p_eval = sub.add_parser("evaluate", help="Score Spatial Reasoning Benchmark predictions, emit Pareto tables/plots, and compute Depth & 3D Benchmark correlation")
    p_eval.add_argument("--questions", type=Path, required=True)
    p_eval.add_argument("--predictions", nargs="+", type=Path, required=True)
    p_eval.add_argument("--out-dir", type=Path, required=True)
    p_eval.add_argument("--manifest", type=Path, default=None)
    p_eval.add_argument("--bundles", nargs="*", type=Path, default=[])
    p_eval.add_argument("--track-b-manifest", type=Path, default=None)
    p_eval.add_argument("--require-approved", action="store_true")
    p_eval.set_defaults(func=_cmd_evaluate)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
