"""Tests for 7-cell ablation builder, on-device log ingestion, and OpenRouter/offline runners (Tasks 2.1-2.3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from focusfusion_vqa.ablation_builder import AblationConfig, AblationInputBuilder
from focusfusion_vqa.ondevice_ingestion import ingest_ondevice_runs_from_bundles
from focusfusion_vqa.runners import (
    OfflineQuantizedVLMRunner,
    OpenRouterConfig,
    OpenRouterHTTPError,
    OpenRouterVLMRunner,
    resolve_openrouter_model_id,
)
from focusfusion_vqa.scene_io import load_vqa_scene_assets
from focusfusion_vqa.schemas import (
    ALL_SEVEN_ABLATION_CELLS,
    AblationCell,
    Provenance,
    RunStatus,
    VQAQuestionRecord,
    read_jsonl_records,
)
from focusfusion_vqa.suite_generator import generate_vqa_suite
from tests.test_vqa_schemas_and_gt import make_vqa_bundle


def test_seven_cell_ablation_builder_multi_and_composite(tmp_path: Path) -> None:
    bdir = make_vqa_bundle(
        tmp_path,
        "scene_ablation",
        marker_depths_m=(0.80, 1.60, 2.80),
        dff_depths_m=(0.85, 1.55, 2.75),
        mono_depths_m=(0.90, 1.65, 2.70),
    )
    suite = generate_vqa_suite([bdir], tmp_path / "suite")
    questions = read_jsonl_records(suite.questions_path, VQAQuestionRecord)
    q = questions[0]
    assets = load_vqa_scene_assets(bdir)

    multi_builder = AblationInputBuilder(AblationConfig(supports_multiple_images=True, max_long_edge=160))
    comp_builder = AblationInputBuilder(AblationConfig(supports_multiple_images=False, max_long_edge=160))

    built_cells = {}
    for cell in ALL_SEVEN_ABLATION_CELLS:
        b = multi_builder.build(assets, q, cell)
        built_cells[cell] = b
        assert b.estimated_text_tokens > 0
        assert len(b.prompt_hash) == 64

    # rgb_only has 1 image and no metric summary
    assert len(built_cells[AblationCell.RGB_ONLY].images_png_bytes) == 1
    assert built_cells[AblationCell.RGB_ONLY].metric_summary is None

    # visual_colormap multi-image has 2 images (RGB + Turbo depth with legend)
    vis_dff = built_cells[AblationCell.DFF_VISUAL_COLORMAP]
    assert len(vis_dff.images_png_bytes) == 2
    assert vis_dff.is_composite_image is False
    assert vis_dff.image_sizes[1][1] == vis_dff.image_sizes[0][1] + 44

    # visual_colormap single-image composite has 1 wider image
    vis_comp = comp_builder.build(assets, q, AblationCell.MONO_FM_VISUAL_COLORMAP)
    assert len(vis_comp.images_png_bytes) == 1
    assert vis_comp.is_composite_image is True
    assert vis_comp.image_sizes[0][0] > assets.rgb_width

    # metric_prompt has 1 image + compact per-marker text encoding depths from the chosen source
    met_dff = built_cells[AblationCell.DFF_METRIC_PROMPT]
    met_mono = built_cells[AblationCell.MONO_FM_METRIC_PROMPT]
    met_lidar = built_cells[AblationCell.LIDAR_METRIC_PROMPT]
    assert len(met_dff.images_png_bytes) == 1
    assert "[1]: 0.85m" in (met_dff.metric_summary or "")
    assert "[1]: 0.90m" in (met_mono.metric_summary or "")
    assert "[1]: 0.80m" in (met_lidar.metric_summary or "")
    assert "Depths (DfF):" in met_dff.prompt_text


def test_ondevice_vlm_runs_ingestion_and_provenance(tmp_path: Path) -> None:
    bdir = make_vqa_bundle(tmp_path, "scene_ondev")
    suite = generate_vqa_suite([bdir], tmp_path / "suite")
    questions = read_jsonl_records(suite.questions_path, VQAQuestionRecord)
    target_q = next(q for q in questions if q.question_id == "scene_ondev__relative_ordinal__1-2")

    log_payload = {
        "schema_version": "1.0",
        "scene_id": "scene_ondev",
        "updated_at_iso8601": "2026-12-05T12:00:00.000Z",
        "runs": [
            {
                "run_id": "run-001",
                "timestamp_iso8601": "2026-12-05T12:00:00.000Z",
                "scene_id": "scene_ondev",
                "model_id": "mlx-community/SmolVLM2-500M-Video-Instruct-mlx-4bit",
                "condition": "metric_prompt",
                "depth_source": "dff",
                "question": target_q.question_text,
                "formatted_prompt": f"Depths (DfF): [1]: 0.88m, [2]: 1.46m\nQuestion: {target_q.question_text}",
                "metric_summary": "[1]: 0.88m, [2]: 1.46m",
                "is_composite_image": False,
                "status": "completed",
                "error_message": None,
                "response_text": '{"answer": 1}',
                "ttft_ms": 140.5,
                "decode_tok_per_sec": 24.2,
                "total_latency_ms": 620.0,
                "prompt_tokens": 310,
                "generated_tokens": 6,
                "start_phys_footprint_mb": 410.0,
                "peak_phys_footprint_mb": 1420.5,
                "end_phys_footprint_mb": 450.0,
                "start_available_memory_mb": 2600.0,
                "min_available_memory_mb": 1450.0,
                "end_available_memory_mb": 2500.0,
                "thermal_state_start": "nominal",
                "thermal_state_peak": "fair",
                "thermal_state_end": "nominal",
                "provenance": "device_measured",
            },
            {
                "run_id": "run-002-sim",
                "timestamp_iso8601": "2026-12-05T12:01:00.000Z",
                "scene_id": "scene_ondev",
                "model_id": "mlx-community/SmolVLM2-500M-Video-Instruct-mlx-4bit",
                "condition": "rgb_only",
                "depth_source": "rgb_only",
                "question": target_q.question_text,
                "formatted_prompt": target_q.question_text,
                "is_composite_image": False,
                "status": "aborted_memory",
                "error_message": "low headroom",
                "response_text": "",
                "total_latency_ms": 15.0,
                "generated_tokens": 0,
                "start_phys_footprint_mb": 300.0,
                "peak_phys_footprint_mb": 310.0,
                "end_phys_footprint_mb": 300.0,
                "start_available_memory_mb": 900.0,
                "min_available_memory_mb": 880.0,
                "end_available_memory_mb": 900.0,
                "thermal_state_start": "nominal",
                "thermal_state_peak": "nominal",
                "thermal_state_end": "nominal",
                "provenance": "simulator",
            },
        ],
    }
    (bdir / "ondevice_vlm_runs.json").write_text(json.dumps(log_payload, indent=2), encoding="utf-8")

    # By default simulator records are excluded so device_measured isn't polluted
    dev_only = ingest_ondevice_runs_from_bundles([bdir], questions=questions, include_simulator=False)
    assert len(dev_only) == 1
    r = dev_only[0]
    assert r.provenance == Provenance.DEVICE_MEASURED
    assert r.question_id == target_q.question_id
    assert r.ablation_cell == AblationCell.DFF_METRIC_PROMPT
    assert r.peak_ram_mb == pytest.approx(1420.5)
    assert r.latency_ms == pytest.approx(620.0)
    assert r.total_tokens == 316
    assert (r.visual_tokens or 0) + (r.text_tokens or 0) == 310

    with_sim = ingest_ondevice_runs_from_bundles([bdir], questions=questions, include_simulator=True)
    assert len(with_sim) == 2
    assert with_sim[1].provenance == Provenance.SIMULATOR
    assert with_sim[1].status == RunStatus.ABORTED_MEMORY


def test_openrouter_runner_caching_retry_and_offline_baseline(tmp_path: Path) -> None:
    bdir = make_vqa_bundle(tmp_path, "scene_cloud")
    suite = generate_vqa_suite([bdir], tmp_path / "suite")
    questions = read_jsonl_records(suite.questions_path, VQAQuestionRecord)[:2]
    assets = load_vqa_scene_assets(bdir)

    assert resolve_openrouter_model_id("gemini-2.5-pro") == "google/gemini-2.5-pro"
    assert resolve_openrouter_model_id("anthropic/claude-sonnet-4") == "anthropic/claude-sonnet-4"

    call_log: list[dict[str, Any]] = []
    attempts_for_first = 0

    def mock_transport(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: float,
    ) -> dict[str, Any]:
        nonlocal attempts_for_first
        call_log.append({"url": url, "model": payload["model"], "has_rf": "response_format" in payload})
        if len(call_log) == 1:
            attempts_for_first += 1
            raise OpenRouterHTTPError(429, "rate limited", retry_after_s=0.0)
        if len(call_log) == 2 and "response_format" in payload:
            raise OpenRouterHTTPError(400, "response_format json_object unsupported")

        return {
            "id": f"gen-{len(call_log)}",
            "model": payload["model"],
            "provider": "Google",
            "choices": [{"message": {"content": '{"answer": 0.85}'}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 320,
                "completion_tokens": 7,
                "total_tokens": 327,
                "cost": 0.0012,
                "prompt_tokens_details": {"image_tokens": 258, "text_tokens": 62},
            },
        }

    runner = OpenRouterVLMRunner(
        cache_dir=tmp_path / "cache",
        config=OpenRouterConfig(max_concurrency=1, max_retries=3),
        transport=mock_transport,
        sleep_fn=lambda _s: None,
    )

    preds_run1 = runner.run_matrix(
        {assets.scene_id: assets},
        questions,
        models=["gemini-2.5-pro"],
        cells=[AblationCell.RGB_ONLY, AblationCell.DFF_VISUAL_COLORMAP],
    )
    assert len(preds_run1) == 4
    assert all(p.provenance == Provenance.CLOUD_API for p in preds_run1)
    assert all(p.status == RunStatus.COMPLETED for p in preds_run1)
    assert all(p.metadata["cache_hit"] is False for p in preds_run1)
    assert preds_run1[0].visual_tokens == 258
    assert preds_run1[0].text_tokens == 62
    assert preds_run1[0].cost_usd == pytest.approx(0.0012)

    calls_after_run1 = len(call_log)
    assert calls_after_run1 == 6  # 4 items + 1 429 retry + 1 response_format fallback retry

    # Restarting with same cache_dir must hit disk cache with ZERO duplicate requests
    runner2 = OpenRouterVLMRunner(
        cache_dir=tmp_path / "cache",
        config=OpenRouterConfig(max_concurrency=2),
        transport=mock_transport,
        sleep_fn=lambda _s: None,
    )
    preds_run2 = runner2.run_matrix(
        {assets.scene_id: assets},
        questions,
        models=["google/gemini-2.5-pro"],
        cells=[AblationCell.RGB_ONLY, AblationCell.DFF_VISUAL_COLORMAP],
    )
    assert len(call_log) == calls_after_run1
    assert len(preds_run2) == 4
    assert all(p.metadata["cache_hit"] is True for p in preds_run2)

    # Verify optional offline_quantized runner provenance separation
    off_runner = OfflineQuantizedVLMRunner(
        model_id="Qwen/Qwen2.5-VL-3B-Instruct",
        cache_dir=tmp_path / "offline_cache",
        inference_fn=lambda built: {
            "raw_response": '{"answer": 0.85}',
            "prompt_tokens": 280,
            "completion_tokens": 6,
            "peak_ram_mb": 2200.0,
            "latency_ms": 950.0,
        },
    )
    off_preds = off_runner.run_matrix(
        {assets.scene_id: assets},
        questions,
        cells=[AblationCell.RGB_ONLY],
    )
    assert len(off_preds) == 2
    assert all(p.provenance == Provenance.OFFLINE_QUANTIZED for p in off_preds)
    assert off_preds[0].peak_ram_mb == pytest.approx(2200.0)

    # Verify exhausted retries record RunStatus.FAILED without crashing the batch
    def failing_transport(
        _url: str,
        _payload: dict[str, Any],
        _headers: dict[str, str],
        _timeout_s: float,
    ) -> dict[str, Any]:
        raise OpenRouterHTTPError(503, "upstream unavailable")

    fail_runner = OpenRouterVLMRunner(
        cache_dir=tmp_path / "fail_cache",
        config=OpenRouterConfig(max_concurrency=1, max_retries=1),
        transport=failing_transport,
        sleep_fn=lambda _s: None,
    )
    fail_preds = fail_runner.run_matrix(
        {assets.scene_id: assets},
        questions[:1],
        models=["openai/gpt-4o"],
        cells=[AblationCell.RGB_ONLY],
    )
    assert len(fail_preds) == 1
    assert fail_preds[0].status == RunStatus.FAILED
    assert "503" in (fail_preds[0].error_message or "")
