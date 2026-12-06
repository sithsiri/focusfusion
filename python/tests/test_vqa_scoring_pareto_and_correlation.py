"""Tests for Spatial Reasoning Benchmark scoring, Depth & 3D Benchmark correlation, and CLI (Tasks 3.1-3.3)."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from focusfusion_vqa.correlation import run_track_b_correlation
from focusfusion_vqa.pareto_and_reporting import compute_pareto_frontier_flags, export_vqa_reports
from focusfusion_vqa.parser_and_scorer import (
    parse_vqa_response,
    score_predictions,
    summarize_scored_predictions,
)
from focusfusion_vqa.scene_io import load_vqa_scene_assets
from focusfusion_vqa.schemas import (
    AblationCell,
    AuditStatus,
    ParseStatus,
    Provenance,
    RunStatus,
    TemplateType,
    VQAPredictionRecord,
    VQAQuestionRecord,
    read_jsonl_records,
    write_jsonl_records,
)
from focusfusion_vqa.suite_generator import generate_vqa_suite
from tests.test_vqa_schemas_and_gt import make_vqa_bundle


def test_two_stage_parser_json_regex_units_and_failures() -> None:
    # Strict JSON & fenced JSON
    p1 = parse_vqa_response('```json\n{"answer": 2}\n```', TemplateType.RELATIVE_ORDINAL, expected_marker_ids=[1, 2])
    assert p1.parse_status == ParseStatus.JSON_OK and p1.parsed_answer == 2

    p2 = parse_vqa_response('{"answer": "142 cm"}', TemplateType.METRIC_DISTANCE)
    assert p2.parse_status == ParseStatus.JSON_OK and p2.parsed_answer == pytest.approx(1.42)

    p3 = parse_vqa_response('{"answer": [3, 1, 2]}', TemplateType.MULTI_OBJECT_ORDERING, expected_marker_ids=[1, 2, 3])
    assert p3.parse_status == ParseStatus.JSON_OK and p3.parsed_answer == [3, 1, 2]

    # Malformed JSON -> regex fallback with cm -> m conversion
    p4 = parse_vqa_response('{"answer": 85 cm', TemplateType.METRIC_DISTANCE)
    assert p4.parse_status == ParseStatus.REGEX_FALLBACK and p4.parsed_answer == pytest.approx(0.85)

    p5 = parse_vqa_response("The closer object is marker [2] because it is nearer than [1].", TemplateType.RELATIVE_ORDINAL, expected_marker_ids=[1, 2])
    assert p5.parse_status == ParseStatus.REGEX_FALLBACK and p5.parsed_answer == 2

    p6 = parse_vqa_response("Closest to farthest: [2] -> [3] -> [1]", TemplateType.MULTI_OBJECT_ORDERING, expected_marker_ids=[1, 2, 3])
    assert p6.parse_status == ParseStatus.REGEX_FALLBACK and p6.parsed_answer == [2, 3, 1]

    # Unparseable / ambiguous -> parse_failed
    p7 = parse_vqa_response("I cannot tell from this photo.", TemplateType.METRIC_DISTANCE)
    assert p7.parse_status == ParseStatus.PARSE_FAILED and p7.parsed_answer is None

    p8 = parse_vqa_response("Both [1] and [2] look similar.", TemplateType.RELATIVE_ORDINAL, expected_marker_ids=[1, 2])
    assert p8.parse_status == ParseStatus.PARSE_FAILED and p8.parsed_answer is None


def test_failure_inclusive_scoring_and_pareto_reporting(tmp_path: Path) -> None:
    bdir = make_vqa_bundle(tmp_path, "scene_score", marker_depths_m=(0.80, 1.50, 2.50))
    suite = generate_vqa_suite([bdir], tmp_path / "suite")
    questions = read_jsonl_records(suite.questions_path, VQAQuestionRecord)

    # Mark 1 question audit_rejected to verify exclusion count
    q_list = list(questions)
    q_list[-1] = q_list[-1].model_copy(update={"audit_status": AuditStatus.AUDIT_REJECTED})

    preds: list[VQAPredictionRecord] = []
    for idx, q in enumerate(q_list):
        # Cloud model: accurate, higher latency
        ans_cloud = json.dumps({"answer": q.ground_truth.answer})
        preds.append(
            VQAPredictionRecord(
                prediction_id=f"c_{idx}",
                scene_id=q.scene_id,
                question_id=q.question_id,
                template=q.template,
                ablation_cell=AblationCell.DFF_METRIC_PROMPT,
                depth_source=AblationCell.DFF_METRIC_PROMPT.depth_source,
                representation=AblationCell.DFF_METRIC_PROMPT.representation,
                model_id="google/gemini-2.5-pro",
                provider="openrouter",
                provenance=Provenance.CLOUD_API,
                prompt_hash="h",
                raw_response=ans_cloud,
                latency_ms=800.0,
                visual_tokens=256,
                text_tokens=40,
                completion_tokens=6,
                total_tokens=302,
            )
        )
        # On-device model: 1 parse failure on first item -> must count in denominator
        raw_dev = "garbled unparseable output" if idx == 0 else json.dumps({"answer": q.ground_truth.answer})
        preds.append(
            VQAPredictionRecord(
                prediction_id=f"d_{idx}",
                scene_id=q.scene_id,
                question_id=q.question_id,
                template=q.template,
                ablation_cell=AblationCell.DFF_METRIC_PROMPT,
                depth_source=AblationCell.DFF_METRIC_PROMPT.depth_source,
                representation=AblationCell.DFF_METRIC_PROMPT.representation,
                model_id="SmolVLM2-500M-4bit",
                provider="mlx_ios",
                provenance=Provenance.DEVICE_MEASURED,
                prompt_hash="h",
                raw_response=raw_dev,
                latency_ms=350.0,
                peak_ram_mb=1350.0,
                visual_tokens=128,
                text_tokens=36,
                completion_tokens=6,
                total_tokens=170,
            )
        )
        # Offline quantized baseline
        preds.append(
            VQAPredictionRecord(
                prediction_id=f"o_{idx}",
                scene_id=q.scene_id,
                question_id=q.question_id,
                template=q.template,
                ablation_cell=AblationCell.RGB_ONLY,
                depth_source=AblationCell.RGB_ONLY.depth_source,
                representation=AblationCell.RGB_ONLY.representation,
                model_id="Qwen2.5-VL-3B-4bit",
                provider="hf_local",
                provenance=Provenance.OFFLINE_QUANTIZED,
                prompt_hash="h",
                raw_response="bad output",
                latency_ms=1100.0,
                peak_ram_mb=2400.0,
                visual_tokens=256,
                text_tokens=24,
                completion_tokens=4,
                total_tokens=284,
            )
        )

    scored = score_predictions(preds, q_list)
    summary = summarize_scored_predictions(scored)
    dev_all = next(
        r
        for r in summary
        if r["provenance"] == "device_measured" and r["template"] == "all"
    )
    assert dev_all["audit_rejected_count"] == 1
    assert dev_all["evaluated_count"] == len(q_list) - 1
    assert dev_all["parse_failed_rate"] == pytest.approx(1.0 / (len(q_list) - 1))
    # Failure-inclusive accuracy cannot be 1.0 when 1 item failed parsing
    assert dev_all["overall_accuracy"] < 1.0

    rep = export_vqa_reports(scored, tmp_path / "reports")
    assert rep.ablation_csv.is_file()
    assert rep.ablation_md.is_file()
    assert rep.pareto_csv.is_file()
    assert rep.pareto_json.is_file()
    assert rep.pareto_md.is_file()
    assert len(rep.plot_paths) == 4
    assert all(p.is_file() for p in rep.plot_paths)

    with rep.pareto_csv.open(encoding="utf-8") as f:
        pareto_rows = list(csv.DictReader(f))
    assert {r["provenance"] for r in pareto_rows} == {
        "cloud_api",
        "device_measured",
        "offline_quantized",
    }
    # Each isolated provenance partition has its own Pareto-optimal point
    assert all(r["is_pareto_latency"] == "True" for r in pareto_rows)

    # Direct Pareto frontier check with dominated point
    flags = compute_pareto_frontier_flags([(100.0, 0.8), (200.0, 0.7), (300.0, 0.9)])
    assert flags == [True, False, True]


def test_track_b_correlation_monotonic_and_cli_smoke(tmp_path: Path) -> None:
    # Create 5 scenes with monotonically increasing DfF depth error and monotonically decreasing VQA accuracy
    bundle_dirs: list[Path] = []
    scenes_by_id = {}
    dff_biases = (0.01, 0.05, 0.15, 0.35, 0.70)

    for i, bias in enumerate(dff_biases):
        sid = f"scene_corr_{i}"
        gt_d = (0.80, 1.50, 2.40)
        dff_d = (gt_d[0] + bias, gt_d[1] + bias, gt_d[2] + bias)
        bdir = make_vqa_bundle(
            tmp_path / "bundles",
            sid,
            marker_depths_m=gt_d,
            dff_depths_m=dff_d,
            mono_depths_m=gt_d,
        )
        bundle_dirs.append(bdir)
        scenes_by_id[sid] = load_vqa_scene_assets(bdir)

    suite = generate_vqa_suite([tmp_path / "bundles"], tmp_path / "suite")
    questions = read_jsonl_records(suite.questions_path, VQAQuestionRecord)

    # For each scene i, give (5 - i) / 5 fraction of questions correct answers
    preds: list[VQAPredictionRecord] = []
    qs_by_scene: dict[str, list[VQAQuestionRecord]] = {}
    for q in questions:
        qs_by_scene.setdefault(q.scene_id, []).append(q)

    for i in range(5):
        sid = f"scene_corr_{i}"
        s_qs = sorted(qs_by_scene[sid], key=lambda x: x.question_id)
        correct_budget = max(1, len(s_qs) - i * 2)
        for j, q in enumerate(s_qs):
            is_right = j < correct_budget
            if q.template in (TemplateType.METRIC_DISTANCE, TemplateType.DEPTH_GAP):
                ans_val = q.ground_truth.answer if is_right else float(q.ground_truth.answer or 1.0) + dff_biases[i] + 0.5
            elif q.template == TemplateType.RELATIVE_ORDINAL:
                ans_val = q.ground_truth.answer if is_right else (
                    q.marker_ids[1] if q.ground_truth.answer == q.marker_ids[0] else q.marker_ids[0]
                )
            else:
                ans_val = q.ground_truth.answer if is_right else list(reversed(q.ground_truth.answer or [1, 2, 3]))
            preds.append(
                VQAPredictionRecord(
                    prediction_id=f"corr_{sid}_{j}",
                    scene_id=sid,
                    question_id=q.question_id,
                    template=q.template,
                    ablation_cell=AblationCell.DFF_METRIC_PROMPT,
                    depth_source=AblationCell.DFF_METRIC_PROMPT.depth_source,
                    representation=AblationCell.DFF_METRIC_PROMPT.representation,
                    model_id="google/gemini-2.5-pro",
                    provider="openrouter",
                    provenance=Provenance.CLOUD_API,
                    prompt_hash="h",
                    raw_response=json.dumps({"answer": ans_val}),
                    latency_ms=400.0,
                    visual_tokens=200,
                    text_tokens=30,
                    completion_tokens=6,
                    total_tokens=236,
                    status=RunStatus.COMPLETED,
                )
            )

    scored = score_predictions(preds, questions)
    corr_out = tmp_path / "corr_out"
    corr_res = run_track_b_correlation(scored, scenes_by_id, corr_out, n_quantiles=3)
    assert corr_res.joined_rows_count == 5
    assert corr_res.summary_csv.is_file()
    assert corr_res.summary_json.is_file()
    assert corr_res.quantile_csv.is_file()
    assert corr_res.report_md.is_file()
    assert corr_res.report_md.read_text(encoding="utf-8").startswith(
        "# Depth & 3D Benchmark Depth-Error vs. Spatial Reasoning Benchmark Correlation Report"
    )
    assert corr_res.plot_path is not None and corr_res.plot_path.is_file()

    payload = json.loads(corr_res.summary_json.read_text(encoding="utf-8"))
    overall = next(
        r for r in payload["summary"] if r["depth_source"] == "dff" and r["representation"] == "metric_prompt" and r["model_id"] == "all"
    )
    # Higher depth RMSE -> lower VQA accuracy (negative correlation)
    assert overall["pearson_r_rmse_vs_acc"] < -0.7
    assert overall["spearman_rho_rmse_vs_acc"] < -0.7

    # Noisy / constant-accuracy edge case should not crash and reports None correlation when std == 0
    const_preds = [
        p.model_copy(update={"raw_response": json.dumps({"answer": questions[0].ground_truth.answer})})
        for p in preds
    ]
    const_scored = score_predictions(const_preds, questions)
    const_res = run_track_b_correlation(const_scored, scenes_by_id, tmp_path / "corr_const", n_quantiles=2)
    assert const_res.summary_json.is_file()

    # CLI end-to-end smoke test for generate + list-openrouter-models + evaluate
    pred_file = write_jsonl_records(tmp_path / "preds.jsonl", preds)
    cli_gen_out = tmp_path / "cli_gen"
    cli_eval_out = tmp_path / "cli_eval"
    python_root = Path(__file__).resolve().parents[1]
    env = {"PYTHONPATH": str(python_root), "PATH": "/usr/bin:/bin:/opt/homebrew/bin"}
    cli_help = subprocess.run(
        [sys.executable, "-m", "focusfusion_vqa.cli", "--help"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert "FocusFusion Spatial Reasoning Benchmark CLI" in cli_help.stdout
    assert "Depth & 3D Benchmark correlation" in " ".join(cli_help.stdout.split())
    subprocess.run(
        [
            sys.executable,
            "-m",
            "focusfusion_vqa.cli",
            "generate",
            str(tmp_path / "bundles"),
            "--out-dir",
            str(cli_gen_out),
        ],
        check=True,
        env=env,
    )
    assert (cli_gen_out / "vqa_questions.jsonl").is_file()
    assert (cli_gen_out / "qa_audit_manifest.json").is_file()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "focusfusion_vqa.cli",
            "list-openrouter-models",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "focusfusion_vqa.cli",
            "evaluate",
            "--questions",
            str(suite.questions_path),
            "--predictions",
            str(pred_file),
            "--bundles",
            str(tmp_path / "bundles"),
            "--out-dir",
            str(cli_eval_out),
        ],
        check=True,
        env=env,
    )
    assert (cli_eval_out / "pareto_summary.csv").is_file()
    assert (cli_eval_out / "track_b_correlation_summary.json").is_file()
