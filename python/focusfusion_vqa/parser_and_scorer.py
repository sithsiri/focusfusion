"""Two-stage deterministic VLM response parser and failure-inclusive Spatial Reasoning Benchmark scorer."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .schemas import (
    AuditStatus,
    ParseStatus,
    RunStatus,
    TemplateType,
    VQAPredictionRecord,
    VQAQuestionRecord,
)


_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_UNIT_NUM_RE = re.compile(
    r"(?<!\[)(-?\d+(?:\.\d+)?)\s*(millimeters?|mm|centimeters?|cms?|meters?|metres?|m|feet|foot|ft)?(?!\])",
    re.IGNORECASE,
)
_MARKER_BRACKET_RE = re.compile(r"\[(\d+)\]")
_MARKER_WORD_RE = re.compile(r"\bmarker\s*\[?(\d+)\]?", re.IGNORECASE)
_CLOSER_SELECT_RE = re.compile(
    r"(?:closer|closest|nearer|nearest|answer)\s*(?:is|:|=)?\s*(?:marker\s*)?\[?(\d+)\]?"
    r"|marker\s*\[?(\d+)\]?\s+is\s+(?:closer|closest|nearer|nearest)"
    r"|\[(\d+)\]\s+is\s+(?:closer|closest|nearer|nearest)",
    re.IGNORECASE,
)

_UNIT_SCALE: dict[str, float] = {
    "": 1.0,
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "metre": 1.0,
    "metres": 1.0,
    "cm": 0.01,
    "cms": 0.01,
    "centimeter": 0.01,
    "centimeters": 0.01,
    "mm": 0.001,
    "millimeter": 0.001,
    "millimeters": 0.001,
    "ft": 0.3048,
    "foot": 0.3048,
    "feet": 0.3048,
}


@dataclass(frozen=True)
class ParseResult:
    """Result of two-stage deterministic response parsing."""

    parsed_answer: int | float | list[int] | None
    parse_status: ParseStatus
    unit_normalized_from: str | None = None
    failure_reason: str | None = None


@dataclass(frozen=True)
class ScoredPrediction:
    """Per-item scored VQA prediction record."""

    prediction: VQAPredictionRecord
    question: VQAQuestionRecord
    parsed_answer: int | float | list[int] | None
    parse_status: ParseStatus
    unit_normalized_from: str | None
    is_evaluated: bool
    exclusion_reason: str | None
    is_correct: bool | None
    abs_error_m: float | None
    sq_error_m2: float | None
    rel_error: float | None
    within_10_pct: bool | None
    within_0_2m: bool | None

    def to_dict(self) -> dict[str, Any]:
        p = self.prediction
        q = self.question
        return {
            "prediction_id": p.prediction_id,
            "scene_id": p.scene_id,
            "question_id": p.question_id,
            "template": p.template.value,
            "ablation_cell": p.ablation_cell.value,
            "depth_source": p.depth_source.value,
            "representation": p.representation.value,
            "model_id": p.model_id,
            "provider": p.provider,
            "provenance": p.provenance.value,
            "status": p.status.value,
            "audit_status": q.audit_status.value,
            "is_ambiguous": q.is_ambiguous,
            "is_evaluated": self.is_evaluated,
            "exclusion_reason": self.exclusion_reason,
            "ground_truth_answer": q.ground_truth.answer,
            "parsed_answer": self.parsed_answer,
            "parse_status": self.parse_status.value,
            "unit_normalized_from": self.unit_normalized_from,
            "is_correct": self.is_correct,
            "abs_error_m": self.abs_error_m,
            "sq_error_m2": self.sq_error_m2,
            "rel_error": self.rel_error,
            "within_10_pct": self.within_10_pct,
            "within_0_2m": self.within_0_2m,
            "latency_ms": p.latency_ms,
            "ttft_ms": p.ttft_ms,
            "decode_tok_per_sec": p.decode_tok_per_sec,
            "peak_ram_mb": p.peak_ram_mb,
            "visual_tokens": p.visual_tokens,
            "text_tokens": p.text_tokens,
            "completion_tokens": p.completion_tokens,
            "total_tokens": p.total_tokens,
            "cost_usd": p.cost_usd,
        }


def _extract_json_objects(raw_text: str) -> list[dict[str, Any]]:
    candidates: list[str] = []
    for match in _CODE_FENCE_RE.finditer(raw_text):
        candidates.append(match.group(1).strip())
    candidates.append(raw_text.strip())

    parsed_objs: list[dict[str, Any]] = []
    for cand in candidates:
        if not cand:
            continue
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                parsed_objs.append(obj)
                continue
        except Exception:
            pass

        # Balanced brace scan for embedded JSON objects
        depth = 0
        start_idx: int | None = None
        in_str = False
        escape = False
        for idx, ch in enumerate(cand):
            if escape:
                escape = False
                continue
            if ch == "\\" and in_str:
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                if depth == 0:
                    start_idx = idx
                depth += 1
            elif ch == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start_idx is not None:
                        snippet = cand[start_idx : idx + 1]
                        try:
                            obj = json.loads(snippet)
                            if isinstance(obj, dict):
                                parsed_objs.append(obj)
                        except Exception:
                            pass
                        start_idx = None
    return parsed_objs


def _coerce_marker_id(val: Any, allowed_ids: set[int] | None) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        mid = val
    elif isinstance(val, float) and val.is_integer():
        mid = int(val)
    elif isinstance(val, str):
        s = val.strip()
        m = re.fullmatch(r"\[?(\d+)\]?", s)
        if not m:
            return None
        mid = int(m.group(1))
    else:
        return None
    if allowed_ids and mid not in allowed_ids:
        return None
    return mid


def _coerce_ordering(val: Any, allowed_ids: Sequence[int]) -> list[int] | None:
    if not isinstance(val, (list, tuple)):
        return None
    allowed_set = set(allowed_ids)
    out: list[int] = []
    for item in val:
        mid = _coerce_marker_id(item, allowed_set if allowed_set else None)
        if mid is None or mid in out:
            return None
        out.append(mid)
    if allowed_set and set(out) != allowed_set:
        return None
    if not out:
        return None
    return out


def _coerce_meters(
    val: Any,
    *,
    allow_zero: bool,
) -> tuple[float | None, str | None]:
    if isinstance(val, bool):
        return None, None
    if isinstance(val, (int, float)):
        num = float(val)
        if not math.isfinite(num):
            return None, None
        if num < 0.0 or (not allow_zero and num <= 0.0):
            return None, None
        return num, "m"
    if isinstance(val, str):
        m = _UNIT_NUM_RE.search(val.strip())
        if not m:
            return None, None
        num = float(m.group(1))
        unit = (m.group(2) or "m").lower()
        scale = _UNIT_SCALE.get(unit)
        if scale is None or not math.isfinite(num):
            return None, None
        meters = num * scale
        if meters < 0.0 or (not allow_zero and meters <= 0.0):
            return None, None
        return meters, unit
    return None, None


def _regex_fallback(
    raw_text: str,
    template: TemplateType,
    expected_marker_ids: Sequence[int],
) -> ParseResult:
    cleaned = _CODE_FENCE_RE.sub(lambda m: m.group(1), raw_text).strip()
    allowed_set = set(expected_marker_ids)

    if template == TemplateType.RELATIVE_ORDINAL:
        # 1. Explicit selection phrasing
        for m in _CLOSER_SELECT_RE.finditer(cleaned):
            grp = next((g for g in m.groups() if g is not None), None)
            if grp is not None:
                mid = int(grp)
                if not allowed_set or mid in allowed_set:
                    return ParseResult(parsed_answer=mid, parse_status=ParseStatus.REGEX_FALLBACK)

        # 2. Single unambiguous marker reference in text
        bracket_hits = [int(x) for x in _MARKER_BRACKET_RE.findall(cleaned)]
        valid_brackets = [x for x in bracket_hits if not allowed_set or x in allowed_set]
        if len(set(valid_brackets)) == 1:
            return ParseResult(parsed_answer=valid_brackets[0], parse_status=ParseStatus.REGEX_FALLBACK)

        word_hits = [int(x) for x in _MARKER_WORD_RE.findall(cleaned)]
        valid_words = [x for x in word_hits if not allowed_set or x in allowed_set]
        if len(set(valid_words)) == 1:
            return ParseResult(parsed_answer=valid_words[0], parse_status=ParseStatus.REGEX_FALLBACK)

        plain_ints = [int(x) for x in re.findall(r"\b(\d+)\b", cleaned)]
        valid_plain = [x for x in plain_ints if not allowed_set or x in allowed_set]
        if len(set(valid_plain)) == 1:
            return ParseResult(parsed_answer=valid_plain[0], parse_status=ParseStatus.REGEX_FALLBACK)

        return ParseResult(
            parsed_answer=None,
            parse_status=ParseStatus.PARSE_FAILED,
            failure_reason="ambiguous_or_missing_ordinal_marker",
        )

    if template == TemplateType.MULTI_OBJECT_ORDERING:
        # Strip bracket notation around marker ids to detect ordered sequence
        # First check explicit `[a] ... [b] ... [c]` ordered mentions
        bracket_seq: list[int] = []
        for x in _MARKER_BRACKET_RE.findall(cleaned):
            mid = int(x)
            if (not allowed_set or mid in allowed_set) and mid not in bracket_seq:
                bracket_seq.append(mid)
        if allowed_set and set(bracket_seq) == allowed_set:
            return ParseResult(parsed_answer=bracket_seq, parse_status=ParseStatus.REGEX_FALLBACK)

        # Fallback to plain delimited digits (e.g. "2, 1, 3" or "2 -> 1 -> 3" or "2 < 1 < 3")
        digit_seq: list[int] = []
        for x in re.findall(r"\b(\d+)\b", cleaned):
            mid = int(x)
            if (not allowed_set or mid in allowed_set) and mid not in digit_seq:
                digit_seq.append(mid)
        if allowed_set and set(digit_seq) == allowed_set:
            return ParseResult(parsed_answer=digit_seq, parse_status=ParseStatus.REGEX_FALLBACK)

        return ParseResult(
            parsed_answer=None,
            parse_status=ParseStatus.PARSE_FAILED,
            failure_reason="incomplete_or_missing_marker_ordering",
        )

    # METRIC_DISTANCE or DEPTH_GAP
    allow_zero = template == TemplateType.DEPTH_GAP
    # Remove `[1]`, `[2]`, `[3]` marker tokens so marker IDs aren't mistaken for distances
    text_no_markers = _MARKER_BRACKET_RE.sub(" ", cleaned)
    text_no_markers = _MARKER_WORD_RE.sub(" ", text_no_markers)

    matches = list(_UNIT_NUM_RE.finditer(text_no_markers))
    # Prefer matches with explicit length units if present
    with_units = [m for m in matches if m.group(2)]
    chosen = with_units[-1] if with_units else (matches[-1] if matches else None)
    if chosen is not None:
        raw_val = float(chosen.group(1))
        unit = (chosen.group(2) or "m").lower()
        scale = _UNIT_SCALE.get(unit)
        if scale is not None and math.isfinite(raw_val):
            meters = raw_val * scale
            if meters > 0.0 or (allow_zero and meters >= 0.0):
                return ParseResult(
                    parsed_answer=round(meters, 6),
                    parse_status=ParseStatus.REGEX_FALLBACK,
                    unit_normalized_from=unit,
                )

    return ParseResult(
        parsed_answer=None,
        parse_status=ParseStatus.PARSE_FAILED,
        failure_reason="unparseable_metric_value",
    )


def parse_vqa_response(
    raw_response: str,
    template: TemplateType,
    *,
    expected_marker_ids: Sequence[int] = (1, 2, 3),
) -> ParseResult:
    """Two-stage deterministic parser: strict JSON extraction -> regex/unit fallback."""
    if not raw_response or not raw_response.strip():
        return ParseResult(
            parsed_answer=None,
            parse_status=ParseStatus.PARSE_FAILED,
            failure_reason="empty_response",
        )

    allowed_set = set(expected_marker_ids)
    json_objs = _extract_json_objects(raw_response)

    for obj in json_objs:
        if "answer" not in obj:
            continue
        ans = obj["answer"]
        if template == TemplateType.RELATIVE_ORDINAL:
            mid = _coerce_marker_id(ans, allowed_set if allowed_set else None)
            if mid is not None:
                return ParseResult(parsed_answer=mid, parse_status=ParseStatus.JSON_OK)
        elif template == TemplateType.MULTI_OBJECT_ORDERING:
            seq = _coerce_ordering(ans, expected_marker_ids)
            if seq is not None:
                return ParseResult(parsed_answer=seq, parse_status=ParseStatus.JSON_OK)
        elif template in (TemplateType.METRIC_DISTANCE, TemplateType.DEPTH_GAP):
            meters, unit = _coerce_meters(
                ans, allow_zero=(template == TemplateType.DEPTH_GAP)
            )
            if meters is not None:
                return ParseResult(
                    parsed_answer=round(meters, 6),
                    parse_status=ParseStatus.JSON_OK,
                    unit_normalized_from=unit,
                )

    return _regex_fallback(raw_response, template, expected_marker_ids)


def score_prediction(
    prediction: VQAPredictionRecord,
    question: VQAQuestionRecord,
    *,
    require_approved: bool = False,
) -> ScoredPrediction:
    """Parse and score one VQA prediction against ground truth using failure-inclusive denominators."""
    if question.audit_status == AuditStatus.AUDIT_REJECTED:
        return ScoredPrediction(
            prediction=prediction,
            question=question,
            parsed_answer=None,
            parse_status=ParseStatus.PARSE_FAILED,
            unit_normalized_from=None,
            is_evaluated=False,
            exclusion_reason="audit_rejected",
            is_correct=None,
            abs_error_m=None,
            sq_error_m2=None,
            rel_error=None,
            within_10_pct=None,
            within_0_2m=None,
        )

    if require_approved and question.audit_status not in (
        AuditStatus.APPROVED,
        AuditStatus.OVERRIDDEN,
    ):
        return ScoredPrediction(
            prediction=prediction,
            question=question,
            parsed_answer=None,
            parse_status=ParseStatus.PARSE_FAILED,
            unit_normalized_from=None,
            is_evaluated=False,
            exclusion_reason=f"audit_not_approved({question.audit_status.value})",
            is_correct=None,
            abs_error_m=None,
            sq_error_m2=None,
            rel_error=None,
            within_10_pct=None,
            within_0_2m=None,
        )

    if question.template in (
        TemplateType.RELATIVE_ORDINAL,
        TemplateType.MULTI_OBJECT_ORDERING,
    ) and (question.is_ambiguous or question.ground_truth.answer is None):
        return ScoredPrediction(
            prediction=prediction,
            question=question,
            parsed_answer=None,
            parse_status=ParseStatus.PARSE_FAILED,
            unit_normalized_from=None,
            is_evaluated=False,
            exclusion_reason="ambiguous_ordinal_pair",
            is_correct=None,
            abs_error_m=None,
            sq_error_m2=None,
            rel_error=None,
            within_10_pct=None,
            within_0_2m=None,
        )

    if question.ground_truth.answer is None:
        return ScoredPrediction(
            prediction=prediction,
            question=question,
            parsed_answer=None,
            parse_status=ParseStatus.PARSE_FAILED,
            unit_normalized_from=None,
            is_evaluated=False,
            exclusion_reason="missing_ground_truth",
            is_correct=None,
            abs_error_m=None,
            sq_error_m2=None,
            rel_error=None,
            within_10_pct=None,
            within_0_2m=None,
        )

    if prediction.status != RunStatus.COMPLETED:
        parse_res = ParseResult(
            parsed_answer=None,
            parse_status=ParseStatus.PARSE_FAILED,
            failure_reason=f"run_status={prediction.status.value}",
        )
    else:
        parse_res = parse_vqa_response(
            prediction.raw_response,
            question.template,
            expected_marker_ids=question.marker_ids,
        )

    gt = question.ground_truth.answer

    if question.template in (
        TemplateType.RELATIVE_ORDINAL,
        TemplateType.MULTI_OBJECT_ORDERING,
    ):
        is_correct = (
            parse_res.parse_status != ParseStatus.PARSE_FAILED
            and parse_res.parsed_answer == gt
        )
        return ScoredPrediction(
            prediction=prediction,
            question=question,
            parsed_answer=parse_res.parsed_answer,
            parse_status=parse_res.parse_status,
            unit_normalized_from=parse_res.unit_normalized_from,
            is_evaluated=True,
            exclusion_reason=None,
            is_correct=bool(is_correct),
            abs_error_m=None,
            sq_error_m2=None,
            rel_error=None,
            within_10_pct=None,
            within_0_2m=None,
        )

    # Metric templates: metric_distance, depth_gap
    gt_m = float(gt)  # type: ignore[arg-type]
    if parse_res.parse_status == ParseStatus.PARSE_FAILED or parse_res.parsed_answer is None:
        return ScoredPrediction(
            prediction=prediction,
            question=question,
            parsed_answer=None,
            parse_status=ParseStatus.PARSE_FAILED,
            unit_normalized_from=None,
            is_evaluated=True,
            exclusion_reason=None,
            is_correct=False,
            abs_error_m=None,
            sq_error_m2=None,
            rel_error=None,
            within_10_pct=False,
            within_0_2m=False,
        )

    pred_m = float(parse_res.parsed_answer)  # type: ignore[arg-type]
    abs_err = abs(pred_m - gt_m)
    sq_err = abs_err * abs_err
    rel_err = (abs_err / gt_m) if gt_m > 0.0 else (0.0 if abs_err == 0.0 else float("inf"))
    w10 = abs_err <= max(0.10 * gt_m, 0.0)
    w02 = abs_err <= 0.20
    return ScoredPrediction(
        prediction=prediction,
        question=question,
        parsed_answer=pred_m,
        parse_status=parse_res.parse_status,
        unit_normalized_from=parse_res.unit_normalized_from,
        is_evaluated=True,
        exclusion_reason=None,
        is_correct=bool(w02),
        abs_error_m=abs_err,
        sq_error_m2=sq_err,
        rel_error=rel_err,
        within_10_pct=bool(w10),
        within_0_2m=bool(w02),
    )


def score_predictions(
    predictions: Sequence[VQAPredictionRecord],
    questions: Sequence[VQAQuestionRecord],
    *,
    require_approved: bool = False,
) -> list[ScoredPrediction]:
    """Score a batch of VQA predictions matched to `questions` by `question_id`."""
    q_map = {q.question_id: q for q in questions}
    scored: list[ScoredPrediction] = []
    for pred in predictions:
        q = q_map.get(pred.question_id)
        if q is None:
            continue
        scored.append(score_prediction(pred, q, require_approved=require_approved))
    return scored


def summarize_scored_predictions(
    scored: Sequence[ScoredPrediction],
    *,
    group_by_template: bool = True,
) -> list[dict[str, Any]]:
    """Aggregate accuracy, metric errors, and parse-status rates by `(provenance, model_id, ablation_cell[, template])`."""
    buckets: dict[tuple[str, str, str, str], list[ScoredPrediction]] = defaultdict(list)
    for item in scored:
        p = item.prediction
        tpl_key = p.template.value if group_by_template else "all"
        buckets[(p.provenance.value, p.model_id, p.ablation_cell.value, tpl_key)].append(item)
        if group_by_template:
            buckets[(p.provenance.value, p.model_id, p.ablation_cell.value, "all")].append(item)

    rows: list[dict[str, Any]] = []
    for (prov, model_id, cell, tpl), items in sorted(buckets.items()):
        total_count = len(items)
        audit_rejected_count = sum(
            1 for x in items if x.exclusion_reason == "audit_rejected"
        )
        ambiguous_excluded_count = sum(
            1 for x in items if x.exclusion_reason == "ambiguous_ordinal_pair"
        )
        evaluated = [x for x in items if x.is_evaluated]
        eval_n = len(evaluated)

        json_ok_n = sum(1 for x in evaluated if x.parse_status == ParseStatus.JSON_OK)
        regex_n = sum(1 for x in evaluated if x.parse_status == ParseStatus.REGEX_FALLBACK)
        fail_n = sum(1 for x in evaluated if x.parse_status == ParseStatus.PARSE_FAILED)

        correct_vals = [1.0 if x.is_correct else 0.0 for x in evaluated if x.is_correct is not None]
        ord_items = [
            x
            for x in evaluated
            if x.question.template
            in (TemplateType.RELATIVE_ORDINAL, TemplateType.MULTI_OBJECT_ORDERING)
        ]
        metric_items = [
            x
            for x in evaluated
            if x.question.template in (TemplateType.METRIC_DISTANCE, TemplateType.DEPTH_GAP)
        ]

        abs_errs = [float(x.abs_error_m) for x in metric_items if x.abs_error_m is not None]
        sq_errs = [float(x.sq_error_m2) for x in metric_items if x.sq_error_m2 is not None]
        w10_vals = [1.0 if x.within_10_pct else 0.0 for x in metric_items]
        w02_vals = [1.0 if x.within_0_2m else 0.0 for x in metric_items]

        sample_pred = items[0].prediction
        rows.append(
            {
                "provenance": prov,
                "model_id": model_id,
                "ablation_cell": cell,
                "depth_source": sample_pred.depth_source.value,
                "representation": sample_pred.representation.value,
                "template": tpl,
                "total_count": total_count,
                "evaluated_count": eval_n,
                "audit_rejected_count": audit_rejected_count,
                "ambiguous_excluded_count": ambiguous_excluded_count,
                "json_ok_rate": (json_ok_n / eval_n) if eval_n > 0 else None,
                "regex_fallback_rate": (regex_n / eval_n) if eval_n > 0 else None,
                "parse_failed_rate": (fail_n / eval_n) if eval_n > 0 else None,
                "overall_accuracy": (sum(correct_vals) / len(correct_vals)) if correct_vals else None,
                "exact_match_accuracy": (
                    sum(1.0 for x in ord_items if x.is_correct) / len(ord_items)
                    if ord_items
                    else None
                ),
                "mae_m": float(np.mean(abs_errs)) if abs_errs else None,
                "rmse_m": float(np.sqrt(np.mean(sq_errs))) if sq_errs else None,
                "within_10_pct": (sum(w10_vals) / len(w10_vals)) if w10_vals else None,
                "within_0_2m": (sum(w02_vals) / len(w02_vals)) if w02_vals else None,
                "numeric_parsed_count": len(abs_errs),
            }
        )
    return rows
