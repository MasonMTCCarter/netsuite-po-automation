"""Stratified subset selection, blinding, checkpointing, and telemetry scoring for H1."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import defaultdict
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
        selected = sorted(manifest_records, key=lambda r: str(r.get("quote_id", "")))
        rng = random.Random(seed + 1)
        rng.shuffle(selected)
        return selected

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in manifest_records:
        grouped[str(rec.get("archetype", "unknown"))].append(rec)

    ordered_arches = [a for a in ARCHETYPE_ORDER if a in grouped]
    extra_arches = sorted(a for a in grouped if a not in ARCHETYPE_ORDER)

    rng_pick = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for arch in ordered_arches + extra_arches:
        bucket = sorted(grouped[arch], key=lambda r: str(r.get("quote_id", "")))
        rng_pick.shuffle(bucket)
        selected.extend(bucket[:n_per_archetype])

    rng_order = random.Random(seed + 1)
    rng_order.shuffle(selected)
    return selected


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


def parse_numeric_or_raw(value: Any, *, prefer_int: bool = False) -> Any:
    """Convert clean numeric strings to int/float while preserving formatting typos raw."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return int(value) if prefer_int and float(value).is_integer() else value

    text = str(value).strip()
    if not text:
        return ""
    if _CLEAN_NUM_RE.fullmatch(text):
        num = float(text)
        if prefer_int and num.is_integer():
            return int(num)
        return num
    return text


_NONFINITE_TOKENS: frozenset[str] = frozenset({"inf", "infinity", "nan"})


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
    if parsed in (None, ""):
        return 1.0
    return parsed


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


def build_prediction_record(
    *,
    quote_id: str,
    po_number: str,
    shipping_cost: Any,
    items: list[dict[str, Any]],
    active_time_s: float,
    wall_time_s: float,
    participant_id: str,
) -> dict[str, Any]:
    """Build an evaluate.py-compatible prediction record from a human UI submission."""
    normalized_items = [_normalize_item_row(row, po_number) for row in items]
    return {
        "quote_id": quote_id,
        "contender": "H1_human_manual",
        "participant_id": participant_id,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "latency_s": round(max(0.0, float(active_time_s)), 4),
        "wall_time_s": round(max(0.0, float(wall_time_s)), 4),
        "raw_output": {
            "shipping_cost": _parse_shipping(shipping_cost),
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


def _accumulate_per_field(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    totals: dict[str, dict[str, float]] = {}
    for rec in records:
        field_stats = rec.get("per_field_stats") or {}
        if field_stats:
            for fname, fdata in field_stats.items():
                slot = totals.setdefault(
                    str(fname),
                    {
                        "dwell_time_s": 0.0,
                        "focus_entries": 0.0,
                        "edit_count": 0.0,
                        "keystrokes": 0.0,
                        "backspaces": 0.0,
                        "typed_chars": 0.0,
                        "pasted_chars": 0.0,
                        "paste_events": 0.0,
                    },
                )
                for key in slot:
                    slot[key] += float(fdata.get(key, 0.0))
        else:
            for fname, count in (rec.get("per_field_edit_counts") or {}).items():
                slot = totals.setdefault(
                    str(fname),
                    {
                        "dwell_time_s": 0.0,
                        "focus_entries": 0.0,
                        "edit_count": 0.0,
                        "keystrokes": 0.0,
                        "backspaces": 0.0,
                        "typed_chars": 0.0,
                        "pasted_chars": 0.0,
                        "paste_events": 0.0,
                    },
                )
                slot["edit_count"] += float(count)
    return totals


def _summarize_per_field(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    n = len(records)
    totals = _accumulate_per_field(records)
    total_dwell = sum(slot["dwell_time_s"] for slot in totals.values())

    summary: dict[str, dict[str, Any]] = {}
    for fname, slot in sorted(totals.items()):
        typed = int(slot["typed_chars"])
        pasted = int(slot["pasted_chars"])
        total_chars = typed + pasted
        keys = int(slot["keystrokes"])
        backs = int(slot["backspaces"])
        dwell = slot["dwell_time_s"]
        pasted_ratio = round(_safe_div(pasted, total_chars), 4) if total_chars > 0 else 0.0
        typed_ratio = round(1.0 - pasted_ratio, 4) if total_chars > 0 else 0.0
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


def _summarize_telemetry_bucket(
    records: list[dict[str, Any]],
    *,
    hourly_wage_usd: float,
) -> dict[str, Any]:
    n = len(records)
    active_times = [float(r.get("active_time_s", 0.0)) for r in records]
    wall_times = [float(r.get("wall_time_s", 0.0)) for r in records]
    paused_times = [float(r.get("paused_time_s", 0.0)) for r in records]
    first_inputs = [
        float(r["time_to_first_input_s"])
        for r in records
        if isinstance(r.get("time_to_first_input_s"), (int, float))
    ]
    difficulties = [
        int(r["difficulty_1_to_5"])
        for r in records
        if isinstance(r.get("difficulty_1_to_5"), (int, float))
    ]

    total_active = sum(active_times)
    total_wall = sum(wall_times)
    total_paused = sum(paused_times)
    total_items = sum(int(r.get("submitted_item_count", 0)) for r in records)
    total_keys = sum(int(r.get("keystrokes", 0)) for r in records)
    total_backspaces = sum(int(r.get("backspaces", 0)) for r in records)
    total_typed_chars = sum(int(r.get("typed_chars", 0)) for r in records)
    total_pasted_chars = sum(int(r.get("pasted_chars", 0)) for r in records)
    total_input_chars = total_typed_chars + total_pasted_chars
    total_pastes = sum(int(r.get("paste_events", 0)) for r in records)
    total_row_adds = sum(int(r.get("row_adds", 0)) for r in records)
    total_row_deletes = sum(int(r.get("row_deletes", 0)) for r in records)
    total_blurs = sum(int(r.get("focus_blur_count", 0)) for r in records)
    total_pauses = sum(int(r.get("pause_count", 0)) for r in records)
    total_ext_opens = sum(int(r.get("external_open_count", 0)) for r in records)
    auto_calc_quotes = sum(1 for r in records if r.get("used_auto_calc"))

    per_field_stats = _summarize_per_field(records)
    mean_active = _safe_div(total_active, n)
    hours_per_1000 = _safe_div(mean_active * 1000.0, 3600.0)
    cost_per_quote = _safe_div(mean_active, 3600.0) * hourly_wage_usd
    pasted_ratio = (
        round(_safe_div(total_pasted_chars, total_input_chars), 4)
        if total_input_chars > 0
        else 0.0
    )
    typed_ratio = round(1.0 - pasted_ratio, 4) if total_input_chars > 0 else 0.0

    return {
        "quotes_completed": n,
        "total_submitted_items": total_items,
        "timing": {
            "total_active_time_s": round(total_active, 2),
            "mean_active_time_s": round(mean_active, 2),
            "median_active_time_s": _percentile(active_times, 0.50),
            "p95_active_time_s": _percentile(active_times, 0.95),
            "total_wall_time_s": round(total_wall, 2),
            "total_paused_time_s": round(total_paused, 2),
            "mean_time_to_first_input_s": round(_safe_div(sum(first_inputs), len(first_inputs)), 2)
            if first_inputs
            else None,
            "mean_seconds_per_line_item": round(_safe_div(total_active, total_items), 2),
            "quotes_per_hour": round(_safe_div(3600.0, mean_active), 2) if mean_active > 0 else 0.0,
            "line_items_per_minute": round(_safe_div(total_items * 60.0, total_active), 2)
            if total_active > 0
            else 0.0,
        },
        "interaction": {
            "total_keystrokes": total_keys,
            "mean_keystrokes_per_quote": round(_safe_div(total_keys, n), 1),
            "total_backspaces": total_backspaces,
            "backspace_rate": round(_safe_div(total_backspaces, total_keys), 4),
            "total_typed_chars": total_typed_chars,
            "total_pasted_chars": total_pasted_chars,
            "total_input_chars": total_input_chars,
            "pasted_char_ratio": pasted_ratio,
            "typed_char_ratio": typed_ratio,
            "total_paste_events": total_pastes,
            "mean_paste_events_per_quote": round(_safe_div(total_pastes, n), 2),
            "total_row_adds": total_row_adds,
            "total_row_deletes": total_row_deletes,
            "total_focus_blurs": total_blurs,
            "total_pauses": total_pauses,
            "total_external_opens": total_ext_opens,
            "auto_calc_quotes": auto_calc_quotes,
            "per_field_edit_totals": {
                fname: fdata["total_edits"] for fname, fdata in per_field_stats.items()
            },
        },
        "per_field_stats": per_field_stats,
        "cognitive_load": {
            "mean_difficulty_1_to_5": round(_safe_div(sum(difficulties), len(difficulties)), 2)
            if difficulties
            else None,
            "difficulty_counts": {
                str(lvl): difficulties.count(lvl) for lvl in range(1, 6)
            },
        },
        "labor_economics": {
            "assumed_hourly_wage_usd": round(hourly_wage_usd, 2),
            "estimated_cost_per_quote_usd": round(cost_per_quote, 4),
            "estimated_cost_per_1000_quotes_usd": round(cost_per_quote * 1000.0, 2),
            "estimated_hours_per_1000_quotes": round(hours_per_1000, 2),
        },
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

    enriched_telemetry = [
        {**rec, "archetype": rec.get("archetype") or arch_by_id.get(str(rec.get("quote_id")), "unknown")}
        for rec in telemetry
        if str(rec.get("quote_id")) in target_ids
    ]

    eval_report = evaluate_predictions(scoped_manifest, predictions)
    telemetry_summary = aggregate_telemetry(enriched_telemetry, hourly_wage_usd=hourly_wage_usd)

    output_dir.mkdir(parents=True, exist_ok=True)
    eval_path = output_dir / "h1_eval_report.json"
    eval_path.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")

    combined = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "manifest_path": str(manifest_path),
        "subset_size": len(scoped_manifest),
        "completed_count": len({str(p["quote_id"]) for p in predictions if str(p["quote_id"]) in target_ids}),
        "evaluation": eval_report,
        "telemetry": telemetry_summary,
    }
    summary_path = output_dir / "h1_summary.json"
    summary_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    return combined
