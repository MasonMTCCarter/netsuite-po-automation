"""Offline cohort puller and multi-participant scorer for remote H1 submissions."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import requests

from benchmarks.evaluate import (
    _align_items,
    _extract_raw_payload,
    _field_matches,
    _parse_json_payload,
    _run_hybrid_pipeline,
)
from benchmarks.human_baseline.subset import (
    PredictionInput,
    build_prediction_record,
    load_jsonl,
    neutralize_non_finite,
    score_session,
    select_stratified_subset,
)

_NUMERIC_ITEM_COLS: frozenset[str] = frozenset(
    {"Qty", "Cost Price", "Amount", "Confidence Score"}
)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_EVAL_FIELDS: tuple[str, ...] = (
    "Manufacturer Part Number",
    "Qty",
    "Cost Price",
    "Amount",
    "PR #",
    "shipping_cost",
)
_TIMING_KEYS: tuple[str, ...] = (
    "total_active_time_s",
    "mean_active_time_s",
    "median_active_time_s",
    "p95_active_time_s",
    "total_wall_time_s",
    "total_paused_time_s",
    "mean_time_to_first_input_s",
    "quotes_per_hour",
    "line_items_per_minute",
)
_INTERACTION_KEYS: tuple[str, ...] = (
    "pasted_char_ratio",
    "typed_char_ratio",
    "backspace_rate",
    "total_keystrokes",
    "total_paste_events",
    "total_focus_blurs",
)
_ROI_KEYS: tuple[str, ...] = (
    "assumed_hourly_wage_usd",
    "estimated_cost_per_quote_usd",
    "estimated_cost_per_1000_quotes_usd",
    "estimated_hours_per_1000_quotes",
)
_PER_FIELD_METRICS: tuple[str, ...] = (
    "mean_dwell_time_s_per_quote",
    "dwell_share",
    "pasted_char_ratio",
    "typed_char_ratio",
    "backspace_rate",
)


@dataclass(frozen=True)
class _CohortContext:
    """Shared cohort configuration and lookup tables for scoring each participant."""

    manifest_path: Path
    manifest_by_id: dict[str, dict[str, Any]]
    default_pool_ids: list[str]
    output_dir: Path
    hourly_wage_usd: float
    expected_quotes: int
    min_active_time_s: float


def _decode_json_field(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return default
        return json.loads(stripped)
    return value


def _coalesce_field(row: dict[str, Any], primary: str, fallback: str) -> Any:
    value = row.get(primary)
    return row.get(fallback) if value is None else value


def _opt_str(row: dict[str, Any], key: str) -> str:
    val = row.get(key)
    return "" if val is None else str(val)


def _normalize_participant_row(row: dict[str, Any]) -> dict[str, Any]:
    quote_order = _decode_json_field(_coalesce_field(row, "quote_order", "quote_order_json"), [])
    order_list = [str(qid) for qid in quote_order] if isinstance(quote_order, list) else []
    return {
        "participant_id": _opt_str(row, "participant_id").strip(),
        "cohort_code": _opt_str(row, "cohort_code"),
        "experience_level": _opt_str(row, "experience_level"),
        "input_setup": _opt_str(row, "input_setup"),
        "device_class": _opt_str(row, "device_class"),
        "viewport_w": int(row.get("viewport_w") or 0),
        "viewport_h": int(row.get("viewport_h") or 0),
        "consent_given": bool(row.get("consent_given", False)),
        "quote_order": order_list,
        "created_at_utc": _opt_str(row, "created_at_utc"),
    }


def _normalize_submission_row(row: dict[str, Any]) -> dict[str, Any]:
    items = _decode_json_field(_coalesce_field(row, "items", "items_json"), [])
    telemetry = _decode_json_field(_coalesce_field(row, "telemetry", "telemetry_json"), {})
    shipping = row.get("shipping_cost_raw")
    if shipping is None and "shipping_cost" in row:
        shipping = row.get("shipping_cost")
    return {
        "id": row.get("id"),
        "participant_id": str(row.get("participant_id", "")).strip(),
        "quote_id": str(row.get("quote_id", "")).strip(),
        "shipping_cost_raw": shipping,
        "items": items if isinstance(items, list) else [],
        "telemetry": telemetry if isinstance(telemetry, dict) else {},
        "submitted_at_utc": str(row.get("submitted_at_utc", "") or ""),
    }


def _fetch_remote_export(api_url: str, token: str | None) -> Any:
    resolved_token = (token or os.environ.get("H1_EXPORT_TOKEN", "")).strip()
    if not resolved_token:
        raise ValueError("Export token required for --api-url (pass --token or H1_EXPORT_TOKEN).")
    base = api_url.rstrip("/")
    url = base if base.endswith("/api/export") else f"{base}/api/export"
    resp = requests.get(
        url,
        headers={"Authorization": f"Bearer {resolved_token}"},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def _normalize_dict_rows(rows: Any, normalizer: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    return [normalizer(r) for r in rows if isinstance(r, dict)]


def load_export_payload(
    *,
    export_json: Path | None = None,
    api_url: str | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Load export JSON from local file or GET /api/export and normalize schema aliases."""
    if export_json is not None:
        raw_payload = json.loads(export_json.read_text(encoding="utf-8"))
    elif api_url:
        raw_payload = _fetch_remote_export(api_url, token)
    else:
        raise ValueError("Provide either --export-json or --api-url.")

    if not isinstance(raw_payload, dict):
        raise ValueError("Export payload must be a JSON object.")

    return {
        "exported_at_utc": raw_payload.get("exported_at_utc"),
        "participants": _normalize_dict_rows(
            raw_payload.get("participants"), _normalize_participant_row
        ),
        "submissions": _normalize_dict_rows(
            raw_payload.get("submissions"), _normalize_submission_row
        ),
    }


def _safe_nonneg_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) and num >= 0.0 else default


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return max(0, int(num)) if math.isfinite(num) else default


def _sanitize_item_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        k: (neutralize_non_finite(v) if k in _NUMERIC_ITEM_COLS else v)
        for k, v in row.items()
    }


def _compute_char_ratios(typed_chars: int, pasted_chars: int) -> tuple[float, float]:
    total_chars = typed_chars + pasted_chars
    if total_chars <= 0:
        return 0.0, 0.0
    pasted_ratio = round(pasted_chars / total_chars, 4)
    return pasted_ratio, round(1.0 - pasted_ratio, 4)


def _build_telemetry_record(
    sub: dict[str, Any],
    manifest_rec: dict[str, Any],
) -> dict[str, Any]:
    tel = sub["telemetry"]
    active_s = _safe_nonneg_float(tel.get("active_time_s"), 0.0)
    wall_s = _safe_nonneg_float(tel.get("wall_time_s"), active_s)
    typed_chars = _safe_int(tel.get("typed_chars"), 0)
    pasted_chars = _safe_int(tel.get("pasted_chars"), 0)
    pasted_ratio, typed_ratio = _compute_char_ratios(typed_chars, pasted_chars)

    return {
        "quote_id": sub["quote_id"],
        "participant_id": sub["participant_id"],
        "archetype": str(manifest_rec.get("archetype", "unknown")),
        "split": str(manifest_rec.get("split", "")),
        "submitted_at_utc": sub["submitted_at_utc"] or datetime.now(UTC).isoformat(),
        "submitted_item_count": len(sub["items"]),
        "wall_time_s": round(wall_s, 4),
        "active_time_s": round(active_s, 4),
        "paused_time_s": round(_safe_nonneg_float(tel.get("paused_time_s"), 0.0), 4),
        "pause_count": _safe_int(tel.get("pause_count"), 0),
        "time_to_first_input_s": tel.get("time_to_first_input_s"),
        "keystrokes": _safe_int(tel.get("keystrokes"), 0),
        "backspaces": _safe_int(tel.get("backspaces"), 0),
        "typed_chars": typed_chars,
        "pasted_chars": pasted_chars,
        "pasted_char_ratio": pasted_ratio,
        "typed_char_ratio": typed_ratio,
        "paste_events": _safe_int(tel.get("paste_events"), 0),
        "row_adds": _safe_int(tel.get("row_adds"), 0),
        "row_deletes": _safe_int(tel.get("row_deletes"), 0),
        "focus_blur_count": _safe_int(tel.get("focus_blur_count"), 0),
        "external_open_count": _safe_int(tel.get("external_open_count"), 0),
        "used_auto_calc": bool(tel.get("used_auto_calc", False)),
        "per_field_edit_counts": tel.get("per_field_edit_counts") or {},
        "per_field_stats": tel.get("per_field_stats") or {},
        "difficulty_1_to_5": tel.get("difficulty_1_to_5"),
        "notes": str(tel.get("notes", "") or "").strip(),
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
    path.write_text((content + "\n") if content else "", encoding="utf-8")


def _safe_participant_dir(output_dir: Path, participant_id: str) -> Path:
    if not _SAFE_ID_RE.fullmatch(participant_id) or participant_id in {".", ".."}:
        raise ValueError(f"Unsafe participant_id: {participant_id!r}")
    p_dir = (output_dir / participant_id).resolve()
    if not p_dir.is_relative_to(output_dir.resolve()):
        raise ValueError(f"participant_id escapes output_dir: {participant_id!r}")
    return p_dir


def _build_participant_records(
    participant_id: str,
    subs: list[dict[str, Any]],
    manifest_by_id: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pred_records: list[dict[str, Any]] = []
    tel_records: list[dict[str, Any]] = []
    for sub in subs:
        mrec = manifest_by_id.get(sub["quote_id"])
        if mrec is None:
            continue
        sanitized_items = [_sanitize_item_row(r) for r in sub["items"] if isinstance(r, dict)]
        tel = sub["telemetry"]
        active_s = _safe_nonneg_float(tel.get("active_time_s"), 0.0)
        wall_s = _safe_nonneg_float(tel.get("wall_time_s"), active_s)
        pred_records.append(
            build_prediction_record(
                PredictionInput(
                    quote_id=sub["quote_id"],
                    po_number=str(mrec.get("po_number", "")),
                    shipping_cost=neutralize_non_finite(sub["shipping_cost_raw"]),
                    items=sanitized_items,
                    active_time_s=active_s,
                    wall_time_s=wall_s,
                    participant_id=participant_id,
                )
            )
        )
        tel_records.append(_build_telemetry_record(sub, mrec))
    return pred_records, tel_records


def _build_participant_status(
    meta: dict[str, Any],
    completed_count: int,
    tel_records: list[dict[str, Any]],
    ctx: _CohortContext,
) -> dict[str, Any]:
    junk_reasons: list[str] = []
    if completed_count < ctx.expected_quotes:
        junk_reasons.append("incomplete")
    if any(float(t.get("active_time_s", 0.0)) < ctx.min_active_time_s for t in tel_records):
        junk_reasons.append("low_active_time")
    return {
        "completed_count": completed_count,
        "expected_quotes": ctx.expected_quotes,
        "min_active_time_s": ctx.min_active_time_s,
        "is_junk": bool(junk_reasons),
        "junk_reasons": junk_reasons,
        "cohort_code": meta.get("cohort_code", ""),
        "experience_level": meta.get("experience_level", ""),
        "input_setup": meta.get("input_setup", ""),
    }


def _materialize_and_score_participant(
    participant_id: str,
    meta: dict[str, Any],
    subs: list[dict[str, Any]],
    ctx: _CohortContext,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    pred_records, tel_records = _build_participant_records(
        participant_id, subs, ctx.manifest_by_id
    )
    p_dir = _safe_participant_dir(ctx.output_dir, participant_id)
    pred_path = p_dir / "h1_predictions.jsonl"
    tel_path = p_dir / "h1_telemetry.jsonl"
    _write_jsonl(pred_path, pred_records)
    _write_jsonl(tel_path, tel_records)

    subset_ids = meta.get("quote_order") or ctx.default_pool_ids
    summary = score_session(
        manifest_path=ctx.manifest_path,
        subset_ids=subset_ids,
        predictions_path=pred_path,
        telemetry_path=tel_path,
        output_dir=p_dir,
        hourly_wage_usd=ctx.hourly_wage_usd,
    )
    status = _build_participant_status(
        meta, int(summary.get("completed_count", 0)), tel_records, ctx
    )
    return status, summary, pred_records


def _percentile(ordered: list[float], pct: float) -> float:
    idx = (len(ordered) - 1) * pct
    low = math.floor(idx)
    high = math.ceil(idx)
    if low == high:
        return ordered[low]
    weight = idx - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _dist_stats(values: list[Any]) -> dict[str, Any]:
    nums = [float(v) for v in values if _is_finite_number(v)]
    n = len(nums)
    if n == 0:
        return {
            "n": 0, "mean": None, "sd": None, "median": None,
            "q1": None, "q3": None, "iqr": None,
        }
    ordered = sorted(nums)
    mean = sum(nums) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in nums) / (n - 1)) if n >= 2 else 0.0
    q1 = _percentile(ordered, 0.25)
    med = _percentile(ordered, 0.50)
    q3 = _percentile(ordered, 0.75)
    return {
        "n": n,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "median": round(med, 4),
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(q3 - q1, 4),
    }


def _extract_hybrid_items(
    pred_rec: dict[str, Any],
    po_number: str,
) -> tuple[list[dict[str, Any]], bool]:
    raw_dict, _ = _parse_json_payload(_extract_raw_payload(pred_rec))
    hybrid_out, _ = _run_hybrid_pipeline(raw_dict, po_number)
    if hybrid_out is None:
        return [], False
    return [item.model_dump(by_alias=True) for item in hybrid_out.items], True


def _matches_all_three(item_a: dict[str, Any], item_b: dict[str, Any]) -> bool:
    return (
        _field_matches("Manufacturer Part Number", item_a, item_b)
        and _field_matches("Qty", item_a, item_b)
        and _field_matches("Amount", item_a, item_b)
    )


def _count_field_hits(matched: list[tuple[dict[str, Any], dict[str, Any]]], fname: str) -> int:
    return sum(1 for a, b in matched if _field_matches(fname, a, b))


def _score_pair_agreement(
    entry_a: tuple[list[dict[str, Any]], bool],
    entry_b: tuple[list[dict[str, Any]], bool],
) -> tuple[float, float, float, float]:
    items_a, valid_a = entry_a
    items_b, valid_b = entry_b
    denom = max(len(items_a), len(items_b))
    if denom == 0:
        val = 1.0 if (valid_a and valid_b) else 0.0
        return val, val, val, val

    matched, _, _ = _align_items(items_a, items_b)
    mpn_hits = _count_field_hits(matched, "Manufacturer Part Number")
    qty_hits = _count_field_hits(matched, "Qty")
    amt_hits = _count_field_hits(matched, "Amount")
    all3_hits = sum(1 for a, b in matched if _matches_all_three(a, b))
    return mpn_hits / denom, qty_hits / denom, amt_hits / denom, all3_hits / denom


def _group_predictions_by_quote(
    participant_predictions: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, dict[str, Any]]]:
    by_quote_preds: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for pid, preds in sorted(participant_predictions.items()):
        for rec in preds:
            qid = str(rec.get("quote_id", "")).strip()
            if qid:
                by_quote_preds[qid][pid] = rec
    return by_quote_preds


def _score_quote_pairs(
    extracted: dict[str, tuple[list[dict[str, Any]], bool]],
) -> tuple[list[float], list[float], list[float], list[float]]:
    scores = [_score_pair_agreement(extracted[a], extracted[b]) for a, b in combinations(sorted(extracted), 2)]
    q_mpn, q_qty, q_amt, q_all3 = zip(*scores, strict=False) if scores else ((), (), (), ())
    return list(q_mpn), list(q_qty), list(q_amt), list(q_all3)


def _mean_or_none(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _summarize_shared_quote_agreement(
    pid_map: dict[str, dict[str, Any]],
    po_num: str,
) -> tuple[dict[str, Any], tuple[list[float], list[float], list[float], list[float]]]:
    extracted = {
        pid: _extract_hybrid_items(pred_rec, po_num)
        for pid, pred_rec in sorted(pid_map.items())
    }
    q_mpn, q_qty, q_amt, q_all3 = _score_quote_pairs(extracted)
    summary = {
        "pair_count": len(q_mpn),
        "mpn_agreement": _mean_or_none(q_mpn),
        "qty_agreement": _mean_or_none(q_qty),
        "amount_agreement": _mean_or_none(q_amt),
        "all_three_agreement": _mean_or_none(q_all3),
    }
    return summary, (q_mpn, q_qty, q_amt, q_all3)


def compute_inter_annotator_agreement(
    participant_predictions: dict[str, list[dict[str, Any]]],
    manifest_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute pairwise MPN/Qty/Amount/all-three agreement across participants on shared quotes."""
    by_quote_preds = _group_predictions_by_quote(participant_predictions)
    all_mpn: list[float] = []
    all_qty: list[float] = []
    all_amt: list[float] = []
    all_three: list[float] = []
    by_quote: dict[str, dict[str, Any]] = {}

    for qid, pid_map in sorted(by_quote_preds.items()):
        if len(pid_map) < 2:
            continue
        po_num = str(manifest_by_id.get(qid, {}).get("po_number", ""))
        quote_summary, (q_mpn, q_qty, q_amt, q_all3) = _summarize_shared_quote_agreement(
            pid_map, po_num
        )
        by_quote[qid] = quote_summary
        all_mpn.extend(q_mpn)
        all_qty.extend(q_qty)
        all_amt.extend(q_amt)
        all_three.extend(q_all3)

    return {
        "pair_count": len(all_mpn),
        "quotes_compared": len(by_quote),
        "mean_mpn_agreement": _mean_or_none(all_mpn),
        "mean_qty_agreement": _mean_or_none(all_qty),
        "mean_amount_agreement": _mean_or_none(all_amt),
        "mean_all_three_agreement": _mean_or_none(all_three),
        "by_quote": by_quote,
    }


def _summarize_nested_eval_metrics(
    evals: list[dict[str, Any]], section: str, metrics: tuple[str, ...]
) -> dict[str, dict[str, Any]]:
    return {m: _dist_stats([ev[section][m] for ev in evals]) for m in metrics}


def _summarize_eval_fields(evals: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for fname in _EVAL_FIELDS:
        out[fname] = {
            m: _dist_stats([ev["fields"][fname][m] for ev in evals])
            for m in ("exact_match", "precision", "recall", "f1")
        }
    return out


def _summarize_evaluation_cohort(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    evals = [s["evaluation"]["overall"] for s in summaries]
    return {
        "fields": _summarize_eval_fields(evals),
        "pr_hallucination_rate": _dist_stats([ev["pr_hallucination_rate"] for ev in evals]),
        "freight_tax_leakage_rate": _dist_stats([ev["freight_tax_leakage_rate"] for ev in evals]),
        "split_shipment_consolidation_accuracy": _dist_stats(
            [ev["split_shipment_consolidation_accuracy"] for ev in evals]
        ),
        "hybrid_ablation": _summarize_nested_eval_metrics(
            evals, "hybrid_ablation", ("raw_schema_pass_rate", "post_hybrid_validity_rate", "lift")
        ),
        "confidence_error_capture": _summarize_nested_eval_metrics(
            evals, "confidence_error_capture", ("precision", "recall", "f1")
        ),
    }


def _summarize_section_keys(
    tels: list[dict[str, Any]], section: str, keys: tuple[str, ...]
) -> dict[str, dict[str, Any]]:
    return {k: _dist_stats([t[section].get(k) for t in tels]) for k in keys}


def _collect_field_entries(
    tels: list[dict[str, Any]], fname: str
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for t in tels:
        pf = t.get("per_field_stats")
        if isinstance(pf, dict) and fname in pf:
            entries.append(pf[fname])
    return entries


def _summarize_per_field_cohort(
    tels: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    field_names: set[str] = set()
    for t in tels:
        field_names.update((t.get("per_field_stats") or {}).keys())
    return {
        fname: {
            m: _dist_stats([e.get(m) for e in _collect_field_entries(tels, fname)])
            for m in _PER_FIELD_METRICS
        }
        for fname in sorted(field_names)
    }


def _summarize_telemetry_cohort(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    tels = [s["telemetry"]["overall"] for s in summaries]
    return {
        "timing": _summarize_section_keys(tels, "timing", _TIMING_KEYS),
        "interaction": _summarize_section_keys(tels, "interaction", _INTERACTION_KEYS),
        "per_field_stats": _summarize_per_field_cohort(tels),
        "labor_economics": _summarize_section_keys(tels, "labor_economics", _ROI_KEYS),
    }


def _group_submissions_by_pid(submissions: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    subs_by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sub in submissions:
        if sub["participant_id"]:
            subs_by_pid[sub["participant_id"]].append(sub)
    return subs_by_pid


def _evaluate_cohort_participants(
    meta_by_pid: dict[str, dict[str, Any]],
    subs_by_pid: dict[str, list[dict[str, Any]]],
    ctx: _CohortContext,
    *,
    include_junk: bool,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    participants_status: dict[str, dict[str, Any]] = {}
    included_summaries: list[dict[str, Any]] = []
    included_preds: dict[str, list[dict[str, Any]]] = {}
    for pid in sorted(set(meta_by_pid) | set(subs_by_pid)):
        status, summary, preds = _materialize_and_score_participant(
            pid, meta_by_pid.get(pid, {}), subs_by_pid.get(pid, []), ctx
        )
        participants_status[pid] = status
        if include_junk or not status["is_junk"]:
            included_summaries.append(summary)
            included_preds[pid] = preds
    return participants_status, included_summaries, included_preds


def _load_cohort_manifest(
    manifest_path: Path,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    manifest_records = load_jsonl(manifest_path)
    if not manifest_records:
        raise ValueError(f"Manifest is empty or missing: {manifest_path}")
    default_pool_ids = [
        str(r["quote_id"])
        for r in select_stratified_subset(manifest_records, n_per_archetype=2, seed=2027)
    ]
    manifest_by_id = {str(m["quote_id"]): m for m in manifest_records}
    return manifest_by_id, default_pool_ids


def _index_participants_meta(participants: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {p["participant_id"]: p for p in participants if p["participant_id"]}


def pull_and_score(
    *,
    manifest_path: Path,
    export_json: Path | None = None,
    api_url: str | None = None,
    token: str | None = None,
    output_dir: Path = Path("benchmarks/runs/real_world/human/cohort"),
    hourly_wage_usd: float = 28.0,
    min_active_time_s: float = 5.0,
    expected_quotes: int | None = None,
    include_junk: bool = False,
) -> dict[str, Any]:
    """Pull remote cohort submissions, materialize JSONLs, score, and write cohort_summary.json."""
    manifest_by_id, default_pool_ids = _load_cohort_manifest(manifest_path)
    target_expected = len(default_pool_ids) if expected_quotes is None else expected_quotes
    ctx = _CohortContext(
        manifest_path=manifest_path,
        manifest_by_id=manifest_by_id,
        default_pool_ids=default_pool_ids,
        output_dir=output_dir,
        hourly_wage_usd=hourly_wage_usd,
        expected_quotes=target_expected,
        min_active_time_s=min_active_time_s,
    )
    payload = load_export_payload(export_json=export_json, api_url=api_url, token=token)
    meta_by_pid = _index_participants_meta(payload["participants"])
    subs_by_pid = _group_submissions_by_pid(payload["submissions"])
    output_dir.mkdir(parents=True, exist_ok=True)
    participants_status, included_summaries, included_preds = _evaluate_cohort_participants(
        meta_by_pid, subs_by_pid, ctx, include_junk=include_junk
    )
    cohort_summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "manifest_path": str(manifest_path),
        "expected_quotes": ctx.expected_quotes,
        "min_active_time_s": min_active_time_s,
        "include_junk": include_junk,
        "total_participants": len(participants_status),
        "junk_participants": sum(1 for st in participants_status.values() if st["is_junk"]),
        "included_participants": len(included_summaries),
        "participants": participants_status,
        "evaluation": _summarize_evaluation_cohort(included_summaries),
        "telemetry": _summarize_telemetry_cohort(included_summaries),
        "inter_annotator_agreement": compute_inter_annotator_agreement(
            included_preds, ctx.manifest_by_id
        ),
    }
    (output_dir / "cohort_summary.json").write_text(
        json.dumps(cohort_summary, indent=2) + "\n", encoding="utf-8"
    )
    return cohort_summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pull remote H1 cohort submissions and compute cohort evaluation metrics."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("benchmarks/data/real_world/manifest.jsonl"),
        help="Path to private benchmark manifest.jsonl.",
    )
    parser.add_argument(
        "--export-json",
        type=Path,
        default=None,
        help="Path to a local JSON dump from GET /api/export.",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=None,
        help="Base Cloudflare Pages URL (or full /api/export URL) to pull submissions from.",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Bearer export token (falls back to H1_EXPORT_TOKEN env var).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/runs/real_world/human/cohort"),
        help="Output directory for per-participant runs and cohort_summary.json.",
    )
    parser.add_argument(
        "--hourly-wage",
        type=float,
        default=28.0,
        help="Assumed buyer hourly wage (USD) for labor ROI calculations.",
    )
    parser.add_argument(
        "--min-active-time-s",
        type=float,
        default=5.0,
        help="Minimum per-quote active_time_s threshold before flagging run as junk.",
    )
    parser.add_argument(
        "--expected-quotes",
        type=int,
        default=None,
        help="Expected completed quotes per participant (inferred from seed=2027 pool when omitted).",
    )
    parser.add_argument(
        "--include-junk",
        action="store_true",
        help="Include junk-flagged runs in aggregate cohort distributions.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = pull_and_score(
        manifest_path=args.manifest,
        export_json=args.export_json,
        api_url=args.api_url,
        token=args.token,
        output_dir=args.output_dir,
        hourly_wage_usd=args.hourly_wage,
        min_active_time_s=args.min_active_time_s,
        expected_quotes=args.expected_quotes,
        include_junk=args.include_junk,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
