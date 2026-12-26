"""Stratified subset selection, blinding, checkpointing, and telemetry scoring for H1."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks.evaluate import evaluate_predictions

ARCHETYPE_ORDER: tuple[str, ...] = (
    "digital_pdf",
    "scanned_pdf",
    "multipage_pdf",
    "html_xls",
    "email_txt",
)

_CLEAN_NUM_RE = re.compile(r"^-?(?:\d+(?:\.\d+)?|\.\d+)$")
_NONFINITE_TOKENS: frozenset[str] = frozenset({"inf", "infinity", "nan"})
_FIELD_STAT_KEYS: tuple[str, ...] = (
    "dwell_time_s",
    "focus_entries",
    "edit_count",
    "keystrokes",
    "backspaces",
    "typed_chars",
    "pasted_chars",
    "paste_events",
)


@dataclass(frozen=True)
class PredictionInput:
    """Parameters for building an evaluate.py-compatible prediction record."""

    quote_id: str
    po_number: str
    shipping_cost: Any
    items: list[dict[str, Any]]
    active_time_s: float
    wall_time_s: float
    participant_id: str


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load newline-delimited JSON records from disk."""
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append a single JSON record to a JSONL file safely."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_completed_ids(predictions_path: Path) -> set[str]:
    """Return quote_ids already recorded in predictions_path."""
    return {
        str(rec["quote_id"])
        for rec in load_jsonl(predictions_path)
        if rec.get("quote_id")
    }


def _shuffle_with_seed(items: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    ordered = list(items)
    random.Random(seed).shuffle(ordered)
    return ordered


def _group_by_archetype(manifest_records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in manifest_records:
        grouped[str(rec.get("archetype", "unknown"))].append(rec)
    return grouped


def _ordered_archetypes(grouped: dict[str, list[dict[str, Any]]]) -> list[str]:
    ordered = [a for a in ARCHETYPE_ORDER if a in grouped]
    extra = sorted(a for a in grouped if a not in ARCHETYPE_ORDER)
    return ordered + extra


def select_stratified_subset(
    manifest_records: list[dict[str, Any]],
    *,
    n_per_archetype: int = 2,
    seed: int = 2027,
    quote_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically select a balanced, presentation-shuffled quote subset."""
    if quote_ids:
        by_id = {str(rec["quote_id"]): rec for rec in manifest_records}
        return [by_id[qid] for qid in quote_ids if qid in by_id]

    if n_per_archetype <= 0:
        sorted_all = sorted(manifest_records, key=lambda r: str(r.get("quote_id", "")))
        return _shuffle_with_seed(sorted_all, seed + 1)

    grouped = _group_by_archetype(manifest_records)
    rng_pick = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for arch in _ordered_archetypes(grouped):
        bucket = sorted(grouped[arch], key=lambda r: str(r.get("quote_id", "")))
        rng_pick.shuffle(bucket)
        selected.extend(bucket[:n_per_archetype])

    return _shuffle_with_seed(selected, seed + 1)


def order_subset_for_participant(
    subset: list[dict[str, Any]],
    participant_id: str,
    seed: int = 2027,
) -> list[dict[str, Any]]:
    """Deterministically shuffle a fixed quote pool for a specific participant."""
    digest = hashlib.sha256(f"{seed}:{participant_id}".encode()).digest()
    rng = random.Random(digest)
    ordered = list(subset)
    rng.shuffle(ordered)
    return ordered


def blind_quote_metadata(
    manifest_rec: dict[str, Any],
    *,
    index: int,
    total: int,
) -> dict[str, Any]:
    """Strip all ground-truth and adversarial hints before sending quote metadata to UI."""
    rel_path = str(manifest_rec.get("file_path", ""))
    file_name = Path(rel_path).name
    return {
        "quote_id": str(manifest_rec["quote_id"]),
        "index": index,
        "total": total,
        "split": str(manifest_rec.get("split", "")),
        "po_number": str(manifest_rec.get("po_number", "")),
        "file_name": file_name,
        "file_ext": Path(file_name).suffix.lower(),
    }


def _coerce_numeric(num: float, prefer_int: bool) -> int | float:
    return int(num) if prefer_int and float(num).is_integer() else num


def parse_numeric_or_raw(value: Any, *, prefer_int: bool = False) -> Any:
    """Convert clean numeric strings to int/float while preserving formatting typos raw."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return _coerce_numeric(value, prefer_int)

    text = str(value).strip()
    if not text or not _CLEAN_NUM_RE.fullmatch(text):
        return text
    return _coerce_numeric(float(text), prefer_int)


def neutralize_non_finite(value: Any) -> Any:
    """Replace inf/nan floats or strings with a non-numeric marker so Pydantic rejects cleanly."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, float):
        return f"nonfinite:{value}" if not math.isfinite(value) else value
    if isinstance(value, str):
        stripped = value.strip()
        cleaned = stripped.translate(str.maketrans("", "", "$£€¥,")).strip().lower()
        if cleaned.lstrip("+-") in _NONFINITE_TOKENS:
            return f"nonfinite:{stripped}"
    return value


def _parse_confidence(value: Any) -> Any:
    parsed = parse_numeric_or_raw(neutralize_non_finite(value), prefer_int=False)
    return 1.0 if parsed in (None, "") else parsed


def _parse_shipping(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return neutralize_non_finite(value)
    text = str(value).strip()
    if not text:
        return None
    return parse_numeric_or_raw(neutralize_non_finite(text), prefer_int=False)


def _normalize_item_row(row: dict[str, Any], po_number: str) -> dict[str, Any]:
    return {
        "Line Item": str(row.get("Line Item", "")).strip(),
        "Customer/Project": str(row.get("Customer/Project", "")).strip(),
        "Custom WBS Task": str(row.get("Custom WBS Task", "")).strip(),
        "PO": str(row.get("PO", "")).strip() or po_number,
        "PR #": str(row.get("PR #", "")).strip(),
        "Manufacturer Part Number": str(row.get("Manufacturer Part Number", "")).strip(),
        "Item Description": str(row.get("Item Description", "")).strip(),
        "Qty": parse_numeric_or_raw(neutralize_non_finite(row.get("Qty", "")), prefer_int=True),
        "Cost Price": parse_numeric_or_raw(
            neutralize_non_finite(row.get("Cost Price", "")), prefer_int=False
        ),
        "Amount": parse_numeric_or_raw(
            neutralize_non_finite(row.get("Amount", "")), prefer_int=False
        ),
        "Confidence Score": _parse_confidence(row.get("Confidence Score", 1.0)),
    }


def build_prediction_record(spec: PredictionInput) -> dict[str, Any]:
    """Build an evaluate.py-compatible prediction record from a human UI submission."""
    normalized_items = [_normalize_item_row(row, spec.po_number) for row in spec.items]
    return {
        "quote_id": spec.quote_id,
        "contender": "H1_human_manual",
        "participant_id": spec.participant_id,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "latency_s": round(max(0.0, float(spec.active_time_s)), 4),
        "wall_time_s": round(max(0.0, float(spec.wall_time_s)), 4),
        "raw_output": {
            "shipping_cost": _parse_shipping(spec.shipping_cost),
            "items": normalized_items,
        },
    }


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct
    low = math.floor(idx)
    high = math.ceil(idx)
    if low == high:
        return round(ordered[low], 4)
    weight = idx - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 4)


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def _char_ratios(typed: int, pasted: int) -> tuple[float, float]:
    total = typed + pasted
    if total <= 0:
        return 0.0, 0.0
    pasted_ratio = round(_safe_div(pasted, total), 4)
    return pasted_ratio, round(1.0 - pasted_ratio, 4)


def _get_or_init_field_slot(
    totals: dict[str, dict[str, float]], fname: Any
) -> dict[str, float]:
    return totals.setdefault(str(fname), {key: 0.0 for key in _FIELD_STAT_KEYS})


def _accumulate_record_fields(
    totals: dict[str, dict[str, float]], rec: dict[str, Any]
) -> None:
    field_stats = rec.get("per_field_stats") or {}
    if not field_stats:
        for fname, count in (rec.get("per_field_edit_counts") or {}).items():
            _get_or_init_field_slot(totals, fname)["edit_count"] += float(count)
        return
    for fname, fdata in field_stats.items():
        slot = _get_or_init_field_slot(totals, fname)
        for key in _FIELD_STAT_KEYS:
            slot[key] += float(fdata.get(key, 0.0))


def _accumulate_per_field(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    totals: dict[str, dict[str, float]] = {}
    for rec in records:
        _accumulate_record_fields(totals, rec)
    return totals


def _summarize_per_field(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    n = len(records)
    totals = _accumulate_per_field(records)
    total_dwell = sum(slot["dwell_time_s"] for slot in totals.values())

    summary: dict[str, dict[str, Any]] = {}
    for fname, slot in sorted(totals.items()):
        typed, pasted = int(slot["typed_chars"]), int(slot["pasted_chars"])
        keys, backs = int(slot["keystrokes"]), int(slot["backspaces"])
        dwell = slot["dwell_time_s"]
        pasted_ratio, typed_ratio = _char_ratios(typed, pasted)
        summary[fname] = {
            "total_dwell_time_s": round(dwell, 2),
            "mean_dwell_time_s_per_quote": round(_safe_div(dwell, n), 2),
            "dwell_share": round(_safe_div(dwell, total_dwell), 4),
            "total_focus_entries": int(slot["focus_entries"]),
            "total_edits": int(slot["edit_count"]),
            "total_keystrokes": keys,
            "total_backspaces": backs,
            "backspace_rate": round(_safe_div(backs, keys), 4),
            "total_typed_chars": typed,
            "total_pasted_chars": pasted,
            "pasted_char_ratio": pasted_ratio,
            "typed_char_ratio": typed_ratio,
            "total_paste_events": int(slot["paste_events"]),
        }
    return summary


def _sum_int_field(records: list[dict[str, Any]], key: str) -> int:
    return sum(int(r.get(key, 0)) for r in records)


def _sum_float_field(records: list[dict[str, Any]], key: str) -> float:
    return sum(float(r.get(key, 0.0)) for r in records)


def _summarize_timing(records: list[dict[str, Any]], total_items: int) -> dict[str, Any]:
    active_times = [float(r.get("active_time_s", 0.0)) for r in records]
    first_inputs = [
        float(r["time_to_first_input_s"])
        for r in records
        if isinstance(r.get("time_to_first_input_s"), (int, float))
    ]
    total_active = sum(active_times)
    mean_active = _safe_div(total_active, len(records))
    mean_first = round(_safe_div(sum(first_inputs), len(first_inputs)), 2) if first_inputs else None
    qph = round(_safe_div(3600.0, mean_active), 2) if mean_active > 0 else 0.0
    ipm = round(_safe_div(total_items * 60.0, total_active), 2) if total_active > 0 else 0.0
    return {
        "total_active_time_s": round(total_active, 2),
        "mean_active_time_s": round(mean_active, 2),
        "median_active_time_s": _percentile(active_times, 0.50),
        "p95_active_time_s": _percentile(active_times, 0.95),
        "total_wall_time_s": round(_sum_float_field(records, "wall_time_s"), 2),
        "total_paused_time_s": round(_sum_float_field(records, "paused_time_s"), 2),
        "mean_time_to_first_input_s": mean_first,
        "mean_seconds_per_line_item": round(_safe_div(total_active, total_items), 2),
        "quotes_per_hour": qph,
        "line_items_per_minute": ipm,
    }


def _summarize_interaction(
    records: list[dict[str, Any]], per_field_stats: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    n = len(records)
    total_keys = _sum_int_field(records, "keystrokes")
    total_backspaces = _sum_int_field(records, "backspaces")
    total_typed = _sum_int_field(records, "typed_chars")
    total_pasted = _sum_int_field(records, "pasted_chars")
    total_pastes = _sum_int_field(records, "paste_events")
    pasted_ratio, typed_ratio = _char_ratios(total_typed, total_pasted)
    return {
        "total_keystrokes": total_keys,
        "mean_keystrokes_per_quote": round(_safe_div(total_keys, n), 1),
        "total_backspaces": total_backspaces,
        "backspace_rate": round(_safe_div(total_backspaces, total_keys), 4),
        "total_typed_chars": total_typed,
        "total_pasted_chars": total_pasted,
        "total_input_chars": total_typed + total_pasted,
        "pasted_char_ratio": pasted_ratio,
        "typed_char_ratio": typed_ratio,
        "total_paste_events": total_pastes,
        "mean_paste_events_per_quote": round(_safe_div(total_pastes, n), 2),
        "total_row_adds": _sum_int_field(records, "row_adds"),
        "total_row_deletes": _sum_int_field(records, "row_deletes"),
        "total_focus_blurs": _sum_int_field(records, "focus_blur_count"),
        "total_pauses": _sum_int_field(records, "pause_count"),
        "total_external_opens": _sum_int_field(records, "external_open_count"),
        "auto_calc_quotes": sum(1 for r in records if r.get("used_auto_calc")),
        "per_field_edit_totals": {
            fname: fdata["total_edits"] for fname, fdata in per_field_stats.items()
        },
    }


def _summarize_cognitive_load(records: list[dict[str, Any]]) -> dict[str, Any]:
    difficulties = [
        int(r["difficulty_1_to_5"])
        for r in records
        if isinstance(r.get("difficulty_1_to_5"), (int, float))
    ]
    return {
        "mean_difficulty_1_to_5": round(_safe_div(sum(difficulties), len(difficulties)), 2)
        if difficulties
        else None,
        "difficulty_counts": {str(lvl): difficulties.count(lvl) for lvl in range(1, 6)},
    }


def _summarize_labor_economics(mean_active: float, hourly_wage_usd: float) -> dict[str, float]:
    cost_per_quote = _safe_div(mean_active, 3600.0) * hourly_wage_usd
    return {
        "assumed_hourly_wage_usd": round(hourly_wage_usd, 2),
        "estimated_cost_per_quote_usd": round(cost_per_quote, 4),
        "estimated_cost_per_1000_quotes_usd": round(cost_per_quote * 1000.0, 2),
        "estimated_hours_per_1000_quotes": round(_safe_div(mean_active * 1000.0, 3600.0), 2),
    }


def _summarize_telemetry_bucket(
    records: list[dict[str, Any]],
    *,
    hourly_wage_usd: float,
) -> dict[str, Any]:
    total_items = _sum_int_field(records, "submitted_item_count")
    per_field_stats = _summarize_per_field(records)
    timing = _summarize_timing(records, total_items)
    mean_active = _safe_div(sum(float(r.get("active_time_s", 0.0)) for r in records), len(records))
    return {
        "quotes_completed": len(records),
        "total_submitted_items": total_items,
        "timing": timing,
        "interaction": _summarize_interaction(records, per_field_stats),
        "per_field_stats": per_field_stats,
        "cognitive_load": _summarize_cognitive_load(records),
        "labor_economics": _summarize_labor_economics(mean_active, hourly_wage_usd),
    }


def aggregate_telemetry(
    telemetry_records: list[dict[str, Any]],
    *,
    hourly_wage_usd: float = 28.0,
) -> dict[str, Any]:
    """Aggregate human process telemetry overall and by document archetype."""
    by_arch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in telemetry_records:
        by_arch[str(rec.get("archetype", "unknown"))].append(rec)

    return {
        "overall": _summarize_telemetry_bucket(
            telemetry_records, hourly_wage_usd=hourly_wage_usd
        ),
        "by_archetype": {
            arch: _summarize_telemetry_bucket(bucket, hourly_wage_usd=hourly_wage_usd)
            for arch, bucket in sorted(by_arch.items())
        },
    }


def _enrich_scoped_telemetry(
    telemetry: list[dict[str, Any]],
    arch_by_id: dict[str, str],
    target_ids: set[str],
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for rec in telemetry:
        qid = str(rec.get("quote_id"))
        if qid not in target_ids:
            continue
        arch = rec.get("archetype") or arch_by_id.get(qid, "unknown")
        enriched.append({**rec, "archetype": arch})
    return enriched


def _write_json_file(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def score_session(
    *,
    manifest_path: Path,
    subset_ids: list[str] | None,
    predictions_path: Path,
    telemetry_path: Path,
    output_dir: Path,
    hourly_wage_usd: float = 28.0,
) -> dict[str, Any]:
    """Score H1 predictions via benchmarks/evaluate.py and combine with process telemetry."""
    manifest_all = load_jsonl(manifest_path)
    predictions = load_jsonl(predictions_path)
    telemetry = load_jsonl(telemetry_path)

    target_ids = set(subset_ids) if subset_ids else {str(p["quote_id"]) for p in predictions}
    scoped_manifest = [m for m in manifest_all if str(m["quote_id"]) in target_ids]
    arch_by_id = {str(m["quote_id"]): str(m.get("archetype", "unknown")) for m in manifest_all}
    enriched_telemetry = _enrich_scoped_telemetry(telemetry, arch_by_id, target_ids)

    eval_report = evaluate_predictions(scoped_manifest, predictions)
    telemetry_summary = aggregate_telemetry(enriched_telemetry, hourly_wage_usd=hourly_wage_usd)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json_file(output_dir / "h1_eval_report.json", eval_report)
    completed_ids = {str(p["quote_id"]) for p in predictions if str(p["quote_id"]) in target_ids}
    combined = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "manifest_path": str(manifest_path),
        "subset_size": len(scoped_manifest),
        "completed_count": len(completed_ids),
        "evaluation": eval_report,
        "telemetry": telemetry_summary,
    }
    _write_json_file(output_dir / "h1_summary.json", combined)
    return combined
