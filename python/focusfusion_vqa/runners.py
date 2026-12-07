"""Cloud (OpenRouter) and optional offline quantized VLM evaluation runners with disk caching."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .ablation_builder import AblationConfig, AblationInputBuilder, BuiltAblationInput
from .scene_io import VQASceneAssets
from .schemas import (
    AblationCell,
    AuditStatus,
    Provenance,
    RunStatus,
    VQAPredictionRecord,
    VQAQuestionRecord,
)


OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

# Convenient aliases for frontier vision models on OpenRouter; any raw "org/model" slug is also accepted.
OPENROUTER_FRONTIER_PRESETS: dict[str, str] = {
    "gemini-2.5-pro": "google/gemini-2.5-pro",
    "gemini-2.5-flash": "google/gemini-2.5-flash",
    "gpt-4o": "openai/gpt-4o",
    "gpt-4.1": "openai/gpt-4.1",
    "o4-mini": "openai/o4-mini",
    "claude-sonnet-4": "anthropic/claude-sonnet-4",
    "claude-3.7-sonnet": "anthropic/claude-3.7-sonnet",
    "qwen2.5-vl-72b": "qwen/qwen2.5-vl-72b-instruct",
    "llama-3.2-90b-vision": "meta-llama/llama-3.2-90b-vision-instruct",
}


def resolve_openrouter_model_id(model_name_or_alias: str) -> str:
    """Resolve a short alias or pass through an OpenRouter `provider/model` identifier."""
    cleaned = model_name_or_alias.strip()
    if cleaned.startswith("openrouter:"):
        cleaned = cleaned[len("openrouter:") :]
    return OPENROUTER_FRONTIER_PRESETS.get(cleaned, cleaned)


def _sanitize_slug(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in value)


def make_cache_key(
    *,
    scene_id: str,
    question_id: str,
    ablation_cell: AblationCell,
    prompt_hash: str,
    model_id: str,
) -> str:
    """Deterministic content-addressed key for VLM disk caching."""
    h = hashlib.sha256()
    for part in (scene_id, question_id, ablation_cell.value, prompt_hash, model_id):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


class DiskResponseCache:
    """Thread-safe atomic JSON response cache keyed by `(scene, question, cell, prompt_hash, model)`."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.root = Path(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, model_id: str, cache_key: str) -> Path:
        return self.root / _sanitize_slug(model_id) / f"{cache_key}.json"

    def get(self, model_id: str, cache_key: str) -> dict[str, Any] | None:
        p = self.path_for(model_id, cache_key)
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("cache_key") == cache_key:
                return data
        except Exception:
            return None
        return None

    def put(self, model_id: str, cache_key: str, payload: dict[str, Any]) -> Path:
        dest = self.path_for(model_id, cache_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(dest)
        return dest


class OpenRouterHTTPError(RuntimeError):
    """Structured HTTP error raised by the OpenRouter transport."""

    def __init__(self, status_code: int, body: str, retry_after_s: float | None = None) -> None:
        super().__init__(f"OpenRouter HTTP {status_code}: {body[:400]}")
        self.status_code = status_code
        self.body = body
        self.retry_after_s = retry_after_s


TransportFn = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]


def _default_urllib_transport(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
) -> dict[str, Any]:
    body_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        retry_after: float | None = None
        ra_hdr = exc.headers.get("Retry-After") if exc.headers else None
        if ra_hdr is not None:
            try:
                retry_after = float(ra_hdr)
            except ValueError:
                retry_after = None
        raise OpenRouterHTTPError(exc.code, err_body, retry_after_s=retry_after) from exc


def fetch_openrouter_vision_models(
    *,
    api_key: str | None = None,
    base_url: str = OPENROUTER_DEFAULT_BASE_URL,
    timeout_s: float = 20.0,
) -> list[dict[str, Any]]:
    """Query OpenRouter `/models` and return vision-capable models sorted by id."""
    url = f"{base_url.rstrip('/')}/models"
    headers = {"Accept": "application/json"}
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    models = data.get("data", []) if isinstance(data, dict) else []
    vision: list[dict[str, Any]] = []
    for m in models:
        if not isinstance(m, dict):
            continue
        arch = m.get("architecture") or {}
        input_mods = arch.get("input_modalities") or []
        modality = str(arch.get("modality", "")).lower()
        if "image" in input_mods or "image" in modality:
            vision.append(
                {
                    "id": m.get("id"),
                    "name": m.get("name"),
                    "context_length": m.get("context_length"),
                    "pricing": m.get("pricing"),
                }
            )
    vision.sort(key=lambda x: str(x.get("id", "")))
    return vision


@dataclass(frozen=True)
class OpenRouterConfig:
    """Configuration for OpenRouter Cloud Large VLM batch evaluation."""

    base_url: str = OPENROUTER_DEFAULT_BASE_URL
    api_key: str | None = None
    http_referer: str | None = None
    app_title: str = "FocusFusion-Benchmark"
    temperature: float = 0.0
    max_tokens: int = 256
    timeout_s: float = 90.0
    max_retries: int = 4
    initial_backoff_s: float = 1.0
    max_backoff_s: float = 30.0
    use_json_mode: bool = True
    max_concurrency: int = 4
    provider_preferences: dict[str, Any] | None = None
    reasoning_effort: str | None = None


def _extract_choice_text(resp_json: dict[str, Any]) -> str:
    choices = resp_json.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        return "".join(parts)
    return str(content)


def _extract_token_usage(
    resp_json: dict[str, Any],
    estimated_text_tokens: int,
) -> tuple[int | None, int | None, int | None, int | None, float | None, bool]:
    usage = resp_json.get("usage")
    if not isinstance(usage, dict):
        return None, estimated_text_tokens, None, None, None, True

    prompt_tokens = int(usage["prompt_tokens"]) if usage.get("prompt_tokens") is not None else None
    completion_tokens = (
        int(usage["completion_tokens"]) if usage.get("completion_tokens") is not None else None
    )
    total_tokens = int(usage["total_tokens"]) if usage.get("total_tokens") is not None else None
    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        total_tokens = prompt_tokens + completion_tokens

    cost_raw = usage.get("cost") if usage.get("cost") is not None else usage.get("total_cost")
    cost_usd = float(cost_raw) if cost_raw is not None else None

    details = usage.get("prompt_tokens_details") or {}
    explicit_img = details.get("image_tokens") if isinstance(details, dict) else None
    explicit_txt = details.get("text_tokens") if isinstance(details, dict) else None

    if explicit_img is not None:
        visual_tokens = int(explicit_img)
        text_tokens = int(explicit_txt) if explicit_txt is not None else (
            max(0, prompt_tokens - visual_tokens) if prompt_tokens is not None else estimated_text_tokens
        )
        return visual_tokens, text_tokens, completion_tokens, total_tokens, cost_usd, False

    if prompt_tokens is not None:
        text_tokens = min(prompt_tokens, estimated_text_tokens)
        visual_tokens = max(0, prompt_tokens - text_tokens)
        return visual_tokens, text_tokens, completion_tokens, total_tokens, cost_usd, True

    return None, estimated_text_tokens, completion_tokens, total_tokens, cost_usd, True


class OpenRouterVLMRunner:
    """Cached OpenRouter API runner for evaluating frontier VLMs across the 7 ablation cells."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        config: OpenRouterConfig | None = None,
        transport: TransportFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or OpenRouterConfig()
        self.cache = DiskResponseCache(cache_dir)
        self._transport = transport or _default_urllib_transport
        self._sleep = sleep_fn

    def _resolve_api_key(self) -> str:
        key = self.config.api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            if self._transport is not _default_urllib_transport:
                return "mock-openrouter-key"
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Export OPENROUTER_API_KEY or pass OpenRouterConfig(api_key=...)."
            )
        return key

    def _build_headers(self, api_key: str) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Title": os.environ.get("OPENROUTER_APP_TITLE", self.config.app_title),
        }
        referer = self.config.http_referer or os.environ.get("OPENROUTER_HTTP_REFERER")
        if referer:
            headers["HTTP-Referer"] = referer
        return headers

    def _build_payload(
        self,
        model_id: str,
        built: BuiltAblationInput,
        *,
        include_json_mode: bool,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": built.prompt_text}]
        for png_bytes in built.images_png_bytes:
            b64 = base64.b64encode(png_bytes).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if include_json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.config.provider_preferences:
            payload["provider"] = self.config.provider_preferences
        if self.config.reasoning_effort:
            payload["reasoning"] = {"effort": self.config.reasoning_effort}
        return payload

    def _request_with_retry(
        self,
        model_id: str,
        built: BuiltAblationInput,
    ) -> tuple[dict[str, Any], float]:
        api_key = self._resolve_api_key()
        headers = self._build_headers(api_key)
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"

        include_json_mode = self.config.use_json_mode
        attempt = 0
        while True:
            payload = self._build_payload(
                model_id, built, include_json_mode=include_json_mode
            )
            t0 = time.perf_counter()
            try:
                resp = self._transport(url, payload, headers, self.config.timeout_s)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return resp, latency_ms
            except OpenRouterHTTPError as exc:
                # Some providers on OpenRouter reject response_format={"type":"json_object"} with HTTP 400
                if (
                    exc.status_code == 400
                    and include_json_mode
                    and ("response_format" in exc.body.lower() or "json" in exc.body.lower())
                ):
                    include_json_mode = False
                    continue

                retryable = exc.status_code in {408, 429, 500, 502, 503, 504}
                if not retryable or attempt >= self.config.max_retries:
                    raise
                delay = (
                    exc.retry_after_s
                    if exc.retry_after_s is not None
                    else min(
                        self.config.max_backoff_s,
                        self.config.initial_backoff_s * (2.0 ** attempt) * (1.0 + 0.1 * random.random()),
                    )
                )
                self._sleep(delay)
                attempt += 1
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt >= self.config.max_retries:
                    raise
                delay = min(
                    self.config.max_backoff_s,
                    self.config.initial_backoff_s * (2.0 ** attempt),
                )
                self._sleep(delay)
                attempt += 1

    def evaluate_item(
        self,
        model_name_or_alias: str,
        question: VQAQuestionRecord,
        built: BuiltAblationInput,
    ) -> VQAPredictionRecord:
        """Evaluate one `(model, question, ablation_cell)` item using disk cache first."""
        model_id = resolve_openrouter_model_id(model_name_or_alias)
        cache_key = make_cache_key(
            scene_id=built.scene_id,
            question_id=built.question_id,
            ablation_cell=built.ablation_cell,
            prompt_hash=built.prompt_hash,
            model_id=model_id,
        )

        cached = self.cache.get(model_id, cache_key)
        if cached is not None:
            meta = dict(cached.get("raw_metadata") or {})
            meta["cache_hit"] = True
            meta["cache_key"] = cache_key
            return VQAPredictionRecord(
                prediction_id=f"cloud__{cache_key[:16]}",
                scene_id=built.scene_id,
                question_id=built.question_id,
                template=question.template,
                ablation_cell=built.ablation_cell,
                depth_source=built.depth_source,
                representation=built.representation,
                model_id=model_id,
                provider="openrouter",
                provenance=Provenance.CLOUD_API,
                prompt_hash=built.prompt_hash,
                raw_response=str(cached.get("raw_response", "")),
                latency_ms=cached.get("latency_ms"),
                ttft_ms=None,
                decode_tok_per_sec=None,
                peak_ram_mb=None,
                visual_tokens=cached.get("visual_tokens"),
                text_tokens=cached.get("text_tokens"),
                completion_tokens=cached.get("completion_tokens"),
                total_tokens=cached.get("total_tokens"),
                cost_usd=cached.get("cost_usd"),
                status=RunStatus(str(cached.get("status", "completed"))),
                error_message=cached.get("error_message"),
                metadata=meta,
            )

        try:
            resp_json, latency_ms = self._request_with_retry(model_id, built)
            raw_text = _extract_choice_text(resp_json)
            vis_tok, txt_tok, comp_tok, tot_tok, cost_usd, split_est = _extract_token_usage(
                resp_json, built.estimated_text_tokens
            )
            choices = resp_json.get("choices") or [{}]
            finish_reason = choices[0].get("finish_reason") if isinstance(choices[0], dict) else None
            raw_metadata: dict[str, Any] = {
                "openrouter_id": resp_json.get("id"),
                "served_model": resp_json.get("model", model_id),
                "provider_name": resp_json.get("provider"),
                "finish_reason": finish_reason,
                "usage": resp_json.get("usage"),
                "token_split_estimated": split_est,
                "image_sizes": [list(sz) for sz in built.image_sizes],
                "is_composite_image": built.is_composite_image,
                "metric_summary": built.metric_summary,
                "cache_key": cache_key,
                "cache_hit": False,
            }
            cache_entry = {
                "cache_key": cache_key,
                "scene_id": built.scene_id,
                "question_id": built.question_id,
                "ablation_cell": built.ablation_cell.value,
                "prompt_hash": built.prompt_hash,
                "model_id": model_id,
                "provider": "openrouter",
                "raw_response": raw_text,
                "latency_ms": latency_ms,
                "visual_tokens": vis_tok,
                "text_tokens": txt_tok,
                "completion_tokens": comp_tok,
                "total_tokens": tot_tok,
                "cost_usd": cost_usd,
                "status": RunStatus.COMPLETED.value,
                "error_message": None,
                "raw_metadata": raw_metadata,
            }
            self.cache.put(model_id, cache_key, cache_entry)
            return VQAPredictionRecord(
                prediction_id=f"cloud__{cache_key[:16]}",
                scene_id=built.scene_id,
                question_id=built.question_id,
                template=question.template,
                ablation_cell=built.ablation_cell,
                depth_source=built.depth_source,
                representation=built.representation,
                model_id=model_id,
                provider="openrouter",
                provenance=Provenance.CLOUD_API,
                prompt_hash=built.prompt_hash,
                raw_response=raw_text,
                latency_ms=latency_ms,
                ttft_ms=None,
                decode_tok_per_sec=None,
                peak_ram_mb=None,
                visual_tokens=vis_tok,
                text_tokens=txt_tok,
                completion_tokens=comp_tok,
                total_tokens=tot_tok,
                cost_usd=cost_usd,
                status=RunStatus.COMPLETED,
                error_message=None,
                metadata=raw_metadata,
            )
        except Exception as exc:
            # Do not permanently cache transient failures; record failure prediction cleanly.
            return VQAPredictionRecord(
                prediction_id=f"cloud__{cache_key[:16]}",
                scene_id=built.scene_id,
                question_id=built.question_id,
                template=question.template,
                ablation_cell=built.ablation_cell,
                depth_source=built.depth_source,
                representation=built.representation,
                model_id=model_id,
                provider="openrouter",
                provenance=Provenance.CLOUD_API,
                prompt_hash=built.prompt_hash,
                raw_response="",
                latency_ms=None,
                visual_tokens=None,
                text_tokens=built.estimated_text_tokens,
                completion_tokens=0,
                total_tokens=built.estimated_text_tokens,
                cost_usd=None,
                status=RunStatus.FAILED,
                error_message=str(exc),
                metadata={"cache_key": cache_key, "cache_hit": False},
            )

    def run_matrix(
        self,
        scenes_by_id: dict[str, VQASceneAssets],
        questions: Sequence[VQAQuestionRecord],
        models: Sequence[str],
        cells: Sequence[AblationCell],
        *,
        ablation_config: AblationConfig | None = None,
        skip_audit_rejected: bool = True,
    ) -> list[VQAPredictionRecord]:
        """Run `(models x questions x cells)` across scenes with deterministic result order."""
        builder = AblationInputBuilder(ablation_config)
        work_items: list[tuple[str, VQAQuestionRecord, BuiltAblationInput]] = []

        for q in questions:
            if skip_audit_rejected and q.audit_status == AuditStatus.AUDIT_REJECTED:
                continue
            assets = scenes_by_id.get(q.scene_id)
            if assets is None:
                continue
            for cell in cells:
                built = builder.build(assets, q, cell)
                for model in models:
                    work_items.append((model, q, built))

        if not work_items:
            return []

        max_workers = max(1, int(self.config.max_concurrency))
        results: list[VQAPredictionRecord | None] = [None] * len(work_items)
        if max_workers == 1:
            for idx, (model, q, built) in enumerate(work_items):
                results[idx] = self.evaluate_item(model, q, built)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {
                    pool.submit(self.evaluate_item, model, q, built): idx
                    for idx, (model, q, built) in enumerate(work_items)
                }
                for fut in as_completed(future_map):
                    idx = future_map[fut]
                    results[idx] = fut.result()

        final = [r for r in results if r is not None]
        final.sort(
            key=lambda r: (r.model_id, r.scene_id, r.question_id, r.ablation_cell.value)
        )
        return final


OfflineInferenceFn = Callable[[BuiltAblationInput], dict[str, Any]]


def _process_rss_mb() -> float | None:
    try:
        import psutil  # type: ignore

        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return None


class OfflineQuantizedVLMRunner:
    """Optional desktop local/quantized VLM runner tagged strictly as `offline_quantized`."""

    def __init__(
        self,
        model_id: str,
        cache_dir: str | Path,
        *,
        inference_fn: OfflineInferenceFn | None = None,
        device: str = "auto",
        max_new_tokens: int = 128,
    ) -> None:
        self.model_id = model_id
        self.cache = DiskResponseCache(cache_dir)
        self._inference_fn = inference_fn
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._model: Any = None
        self._processor: Any = None

    def _ensure_loaded(self) -> None:
        if self._inference_fn is not None or self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "OfflineQuantizedVLMRunner requires torch and transformers installed"
            ) from exc

        dtype = torch.float16 if torch.cuda.is_available() or torch.backends.mps.is_available() else torch.float32
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            device_map="auto" if self.device == "auto" else None,
        )
        if self.device != "auto":
            self._model = self._model.to(self.device)
        self._model.eval()

    def _run_hf_local(self, built: BuiltAblationInput) -> dict[str, Any]:
        import io
        import torch
        from PIL import Image

        self._ensure_loaded()
        assert self._processor is not None and self._model is not None
        pil_images = [Image.open(io.BytesIO(b)).convert("RGB") for b in built.images_png_bytes]
        messages = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image"} for _ in pil_images],
                    {"type": "text", "text": built.prompt_text},
                ],
            }
        ]
        prompt = self._processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self._processor(text=prompt, images=pil_images, return_tensors="pt")
        inputs = {k: v.to(self._model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        input_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0

        with torch.inference_mode():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        gen_ids = out_ids[0][input_len:]
        raw_text = self._processor.decode(gen_ids, skip_special_tokens=True)
        return {
            "raw_response": raw_text,
            "prompt_tokens": input_len,
            "completion_tokens": int(gen_ids.shape[0]),
        }

    def evaluate_item(
        self,
        question: VQAQuestionRecord,
        built: BuiltAblationInput,
    ) -> VQAPredictionRecord:
        cache_key = make_cache_key(
            scene_id=built.scene_id,
            question_id=built.question_id,
            ablation_cell=built.ablation_cell,
            prompt_hash=built.prompt_hash,
            model_id=self.model_id,
        )
        cached = self.cache.get(self.model_id, cache_key)
        if cached is not None:
            meta = dict(cached.get("raw_metadata") or {})
            meta["cache_hit"] = True
            return VQAPredictionRecord(
                prediction_id=f"offline__{cache_key[:16]}",
                scene_id=built.scene_id,
                question_id=built.question_id,
                template=question.template,
                ablation_cell=built.ablation_cell,
                depth_source=built.depth_source,
                representation=built.representation,
                model_id=self.model_id,
                provider="hf_local",
                provenance=Provenance.OFFLINE_QUANTIZED,
                prompt_hash=built.prompt_hash,
                raw_response=str(cached.get("raw_response", "")),
                latency_ms=cached.get("latency_ms"),
                peak_ram_mb=cached.get("peak_ram_mb"),
                visual_tokens=cached.get("visual_tokens"),
                text_tokens=cached.get("text_tokens"),
                completion_tokens=cached.get("completion_tokens"),
                total_tokens=cached.get("total_tokens"),
                status=RunStatus(str(cached.get("status", "completed"))),
                error_message=cached.get("error_message"),
                metadata=meta,
            )

        t0 = time.perf_counter()
        rss_before = _process_rss_mb()
        fn = self._inference_fn or self._run_hf_local
        out = fn(built)
        latency_ms = float(out.get("latency_ms", (time.perf_counter() - t0) * 1000.0))
        rss_after = _process_rss_mb()
        peak_ram_mb = out.get("peak_ram_mb")
        if peak_ram_mb is None and rss_before is not None and rss_after is not None:
            peak_ram_mb = max(rss_before, rss_after)

        raw_text = str(out.get("raw_response", ""))
        prompt_tokens = out.get("prompt_tokens")
        comp_tokens = int(out.get("completion_tokens", 0) or 0)
        text_tokens = built.estimated_text_tokens
        visual_tokens = (
            max(0, int(prompt_tokens) - text_tokens)
            if prompt_tokens is not None
            else out.get("visual_tokens")
        )
        total_tokens = (
            int(prompt_tokens) + comp_tokens
            if prompt_tokens is not None
            else (text_tokens + (visual_tokens or 0) + comp_tokens)
        )
        meta = {
            "cache_key": cache_key,
            "cache_hit": False,
            "offline_quantized_note": "Desktop local baseline; telemetry not comparable to iPhone 13 Pro device_measured.",
        }
        cache_entry = {
            "cache_key": cache_key,
            "scene_id": built.scene_id,
            "question_id": built.question_id,
            "ablation_cell": built.ablation_cell.value,
            "prompt_hash": built.prompt_hash,
            "model_id": self.model_id,
            "raw_response": raw_text,
            "latency_ms": latency_ms,
            "peak_ram_mb": peak_ram_mb,
            "visual_tokens": visual_tokens,
            "text_tokens": text_tokens,
            "completion_tokens": comp_tokens,
            "total_tokens": total_tokens,
            "status": RunStatus.COMPLETED.value,
            "error_message": None,
            "raw_metadata": meta,
        }
        self.cache.put(self.model_id, cache_key, cache_entry)
        return VQAPredictionRecord(
            prediction_id=f"offline__{cache_key[:16]}",
            scene_id=built.scene_id,
            question_id=built.question_id,
            template=question.template,
            ablation_cell=built.ablation_cell,
            depth_source=built.depth_source,
            representation=built.representation,
            model_id=self.model_id,
            provider="hf_local",
            provenance=Provenance.OFFLINE_QUANTIZED,
            prompt_hash=built.prompt_hash,
            raw_response=raw_text,
            latency_ms=latency_ms,
            peak_ram_mb=peak_ram_mb,
            visual_tokens=visual_tokens,
            text_tokens=text_tokens,
            completion_tokens=comp_tokens,
            total_tokens=total_tokens,
            status=RunStatus.COMPLETED,
            error_message=None,
            metadata=meta,
        )

    def run_matrix(
        self,
        scenes_by_id: dict[str, VQASceneAssets],
        questions: Sequence[VQAQuestionRecord],
        cells: Sequence[AblationCell],
        *,
        ablation_config: AblationConfig | None = None,
        skip_audit_rejected: bool = True,
    ) -> list[VQAPredictionRecord]:
        builder = AblationInputBuilder(ablation_config)
        records: list[VQAPredictionRecord] = []
        for q in questions:
            if skip_audit_rejected and q.audit_status == AuditStatus.AUDIT_REJECTED:
                continue
            assets = scenes_by_id.get(q.scene_id)
            if assets is None:
                continue
            for cell in cells:
                built = builder.build(assets, q, cell)
                records.append(self.evaluate_item(q, built))
        records.sort(key=lambda r: (r.model_id, r.scene_id, r.question_id, r.ablation_cell.value))
        return records
