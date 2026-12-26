"""Manifest/prediction JSONL loading, deduplication, integrity counters, and leakage audit."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.evaluate import _extract_raw_payload, _load_jsonl, _norm_str, _parse_json_payload

_TRUNCATION_FINISH_REASONS: frozenset[str] = frozenset({"length", "max_tokens", "truncated"})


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
    completion_tokens = usage.get("completion_tokens")
    if isinstance(completion_tokens, (int, float)) and completion_tokens >= max_tokens:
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
