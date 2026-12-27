"""Manifest/prediction JSONL loading, deduplication, integrity counters, and leakage audit."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.evaluate import _extract_raw_payload, _load_jsonl, _norm_str, _parse_json_payload

_TRUNCATION_FINISH_REASONS: frozenset[str] = frozenset({"length", "max_tokens", "truncated"})
_OUTPUT_TOKEN_KEYS: tuple[str, ...] = (
    "completion_tokens",
    "output_tokens",
    "candidatesTokenCount",
)
_CONFIDENCE_KEYS: tuple[str, ...] = (
    "Confidence Score",
    "confidence_score",
    "confidence",
)


def _coerce_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        num = float(value)
    except ValueError:
        return None
    return num if math.isfinite(num) else None


def extract_output_tokens(record: dict[str, Any]) -> int | None:
    """Return normalized completion/output token count across provider usage schemas."""
    usage = record.get("usage")
    if not isinstance(usage, dict):
        return None
    for key in _OUTPUT_TOKEN_KEYS:
        val = usage.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return int(val)
    return None


def extract_usage_cost(record: dict[str, Any]) -> float | None:
    """Return logged per-quote USD cost if present and finite."""
    direct = _coerce_finite_float(record.get("cost_usd"))
    if direct is not None and direct >= 0.0:
        return direct
    usage = record.get("usage")
    if isinstance(usage, dict):
        nested = _coerce_finite_float(usage.get("cost"))
        if nested is not None and nested >= 0.0:
            return nested
    return None


def extract_item_confidence(item: dict[str, Any]) -> tuple[float | None, bool]:
    """Extract clipped [0, 1] item confidence score; returns (value, is_missing)."""
    for key in _CONFIDENCE_KEYS:
        if key not in item:
            continue
        num = _coerce_finite_float(item.get(key))
        if num is not None:
            return min(1.0, max(0.0, num)), False
    return None, True


def _extract_raw_items(parsed: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    raw_items = parsed.get("items") or parsed.get("line_items")
    if raw_items is None:
        if "items" in parsed or "line_items" in parsed:
            has_list = isinstance(parsed.get("items"), list) or isinstance(
                parsed.get("line_items"), list
            )
            return ([], False) if has_list else ([], True)
        return [], False
    if not isinstance(raw_items, list) or not all(isinstance(it, dict) for it in raw_items):
        return [], True
    return list(raw_items), False


@dataclass(frozen=True)
class NormalizedPrediction:
    """Schema-normalized prediction payload shared across guardrail and cascade modules."""

    parse_failure: bool
    raw_dict: dict[str, Any] | None
    items: list[dict[str, Any]]
    item_confidences: list[float]
    missing_confidence_items: int
    min_confidence: float
    empty_items: bool
    output_tokens: int | None
    usage_cost_usd: float | None
    latency_s: float | None


def _empty_normalized(record: dict[str, Any] | None) -> NormalizedPrediction:
    lat = _coerce_finite_float(record.get("latency_s")) if record is not None else None
    out_tok = extract_output_tokens(record) if record is not None else None
    cost = extract_usage_cost(record) if record is not None else None
    return NormalizedPrediction(
        parse_failure=True,
        raw_dict=None,
        items=[],
        item_confidences=[],
        missing_confidence_items=0,
        min_confidence=0.0,
        empty_items=False,
        output_tokens=out_tok,
        usage_cost_usd=cost,
        latency_s=lat if (lat is not None and lat >= 0.0) else None,
    )


def normalize_prediction_payload(record: dict[str, Any] | None) -> NormalizedPrediction:
    """Normalize prediction JSONL record across items/line_items, JSON strings, and errors."""
    if record is None or is_error_record(record):
        return _empty_normalized(record)
    raw_payload = _extract_raw_payload(record)
    if isinstance(raw_payload, str) and not raw_payload.strip():
        return _empty_normalized(record)
    parsed, ok = _parse_json_payload(raw_payload)
    if not ok or parsed is None:
        return _empty_normalized(record)

    items, bad_items = _extract_raw_items(parsed)
    if bad_items:
        return _empty_normalized(record)

    confs: list[float] = []
    missing_conf = 0
    for item in items:
        val, is_missing = extract_item_confidence(item)
        if is_missing or val is None:
            missing_conf += 1
            confs.append(1.0)
        else:
            confs.append(val)

    min_conf = min(confs) if confs else 0.0
    lat = _coerce_finite_float(record.get("latency_s"))
    return NormalizedPrediction(
        parse_failure=False,
        raw_dict=parsed,
        items=items,
        item_confidences=confs,
        missing_confidence_items=missing_conf,
        min_confidence=min_conf,
        empty_items=len(items) == 0,
        output_tokens=extract_output_tokens(record),
        usage_cost_usd=extract_usage_cost(record),
        latency_s=lat if (lat is not None and lat >= 0.0) else None,
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL objects reusing benchmarks.evaluate._load_jsonl."""
    return _load_jsonl(path)


def is_error_record(record: dict[str, Any]) -> bool:
    """Return True when a prediction record represents an API/runtime failure."""
    if record.get("error"):
        return True
    raw = _extract_raw_payload(record)
    if raw is None:
        return True
    return isinstance(raw, str) and raw.lstrip().startswith("ERROR:")


def _is_valid_non_error(record: dict[str, Any]) -> bool:
    if is_error_record(record):
        return False
    parsed, ok = _parse_json_payload(_extract_raw_payload(record))
    return ok and parsed is not None


def _finish_reason_str(record: dict[str, Any]) -> str:
    for key in ("finish_reason", "stop_reason"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    usage = record.get("usage")
    if isinstance(usage, dict):
        val = usage.get("finish_reason")
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    return ""


def _is_truncated_record(record: dict[str, Any], max_tokens: int | None) -> bool:
    if _finish_reason_str(record) in _TRUNCATION_FINISH_REASONS:
        return True
    if max_tokens is None:
        return False
    usage = record.get("usage")
    if not isinstance(usage, dict):
        return False
    for key in _OUTPUT_TOKEN_KEYS:
        token_count = usage.get(key)
        if (
            isinstance(token_count, (int, float))
            and not isinstance(token_count, bool)
            and token_count >= max_tokens
        ):
            return True
    return False


@dataclass(frozen=True)
class LoadResult:
    """Deduplicated prediction records plus explicit integrity/truncation counts."""

    pred_by_id: dict[str, dict[str, Any]]
    raw_row_count: int
    duplicate_rows: int
    total_manifest_quotes: int
    executed_ok: int
    error_rows: int
    invalid_json_rows: int
    missing_quotes: int
    truncated_rows: int

    def to_dict(self) -> dict[str, int]:
        return {
            "raw_row_count": self.raw_row_count,
            "duplicate_rows": self.duplicate_rows,
            "total_manifest_quotes": self.total_manifest_quotes,
            "executed_ok": self.executed_ok,
            "error_rows": self.error_rows,
            "invalid_json_rows": self.invalid_json_rows,
            "missing_quotes": self.missing_quotes,
            "truncated_rows": self.truncated_rows,
        }


def _deduplicate_by_quote_id(
    records: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], int]:
    """Keep the last valid non-error entry per quote_id, else the last seen entry."""
    chosen: dict[str, dict[str, Any]] = {}
    last_valid: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()
    duplicates = 0

    for rec in records:
        qid = rec.get("quote_id")
        if not qid:
            continue
        qid_str = str(qid)
        if qid_str in seen_ids:
            duplicates += 1
        seen_ids.add(qid_str)
        chosen[qid_str] = rec
        if _is_valid_non_error(rec):
            last_valid[qid_str] = rec

    chosen.update(last_valid)
    return chosen, duplicates


def load_deduplicated_predictions(
    path: Path,
    manifest_ids: list[str],
    max_tokens: int | None = None,
) -> LoadResult:
    """Load and deduplicate a contender JSONL aligned to manifest quote IDs."""
    raw_records = load_jsonl(path)
    pred_by_id, duplicate_rows = _deduplicate_by_quote_id(raw_records)
    manifest_id_set = set(manifest_ids)

    executed_ok = 0
    error_rows = 0
    invalid_json_rows = 0
    missing_quotes = 0
    truncated_rows = 0

    for qid in manifest_id_set:
        rec = pred_by_id.get(qid)
        if rec is None:
            missing_quotes += 1
            continue
        if _is_truncated_record(rec, max_tokens):
            truncated_rows += 1
        if is_error_record(rec):
            error_rows += 1
            continue
        executed_ok += 1
        if not _is_valid_non_error(rec):
            invalid_json_rows += 1

    return LoadResult(
        pred_by_id=pred_by_id,
        raw_row_count=len(raw_records),
        duplicate_rows=duplicate_rows,
        total_manifest_quotes=len(manifest_ids),
        executed_ok=executed_ok,
        error_rows=error_rows,
        invalid_json_rows=invalid_json_rows,
        missing_quotes=missing_quotes,
        truncated_rows=truncated_rows,
    )


def _extract_leakage_sets(records: list[dict[str, Any]]) -> dict[str, set[str]]:
    quote_ids: set[str] = set()
    po_numbers: set[str] = set()
    pr_numbers: set[str] = set()
    vendors: set[str] = set()
    mpns: set[str] = set()

    for rec in records:
        _add_if_nonempty(quote_ids, rec.get("quote_id"))
        _add_if_nonempty(po_numbers, rec.get("po_number"))
        _add_if_nonempty(pr_numbers, rec.get("pr_number"))
        _add_if_nonempty(vendors, rec.get("vendor_name"))
        items = rec.get("ground_truth", {}).get("items", [])
        for item in items:
            _add_if_nonempty(pr_numbers, item.get("PR #"))
            _add_if_nonempty(mpns, item.get("Manufacturer Part Number"))

    return {
        "quote_id": quote_ids,
        "po_number": po_numbers,
        "pr_number": pr_numbers,
        "vendor_name": vendors,
        "mpn": mpns,
    }


def _add_if_nonempty(target: set[str], value: Any) -> None:
    text = _norm_str(value)
    if text:
        target.add(text)


def audit_train_test_leakage(
    train_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify zero overlap between synthetic train and test splits across 5 entity keys."""
    train_sets = _extract_leakage_sets(train_records)
    test_sets = _extract_leakage_sets(test_records)

    overlaps: dict[str, dict[str, Any]] = {}
    all_zero = True
    for key in ("quote_id", "po_number", "pr_number", "vendor_name", "mpn"):
        shared = sorted(train_sets[key] & test_sets[key])
        if shared:
            all_zero = False
        overlaps[key] = {
            "train_unique": len(train_sets[key]),
            "test_unique": len(test_sets[key]),
            "overlap_count": len(shared),
            "overlap_samples": shared[:10],
        }

    return {
        "passed": all_zero,
        "train_quotes": len(train_records),
        "test_quotes": len(test_records),
        "keys": overlaps,
    }


def load_variance_subset_ids(path: Path) -> list[str]:
    """Load the ordered list of stratified variance subset quote IDs."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [str(item) for item in payload]
    if isinstance(payload, dict) and isinstance(payload.get("quote_ids"), list):
        return [str(item) for item in payload["quote_ids"]]
    raise ValueError(f"Unsupported variance subset ID format in {path}")
