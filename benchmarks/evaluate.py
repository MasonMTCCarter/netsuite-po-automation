"""Evaluation harness scoring contender predictions.jsonl against manifest.jsonl."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from netsuite_po.schemas import NETSUITE_BASE_COLUMNS, OrderOutput
from netsuite_po.transforms import (
    FORMULA_PREFIXES,
    process_order_dataframe,
    sanitize_dataframe,
    validate_export_dataframe,
)

_FREIGHT_TAX_RE = re.compile(
    r"\b(?:freight|shipping|sales\s+tax|handling\s+fee|processing\s+charge|recycling\s+fee|tax-fee)\b",
    re.IGNORECASE,
)

_ITEM_FIELDS: tuple[str, ...] = (
    "Manufacturer Part Number",
    "Qty",
    "Cost Price",
    "Amount",
    "PR #",
)


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def _f1_score(precision: float, recall: float) -> float:
    return _safe_div(2.0 * precision * recall, precision + recall)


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


def _norm_str(val: Any) -> str:
    return "" if val is None else str(val).strip()


def _num_equal(a: Any, b: Any, tol: float = 0.015) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def _field_matches(field_name: str, pred_item: dict[str, Any], gt_item: dict[str, Any]) -> bool:
    if field_name in {"Qty", "Cost Price", "Amount"}:
        return _num_equal(pred_item.get(field_name), gt_item.get(field_name))
    return _norm_str(pred_item.get(field_name)) == _norm_str(gt_item.get(field_name))


def _item_align_key(item: dict[str, Any], pass_mode: str) -> tuple[str, ...]:
    mpn = _norm_str(item.get("Manufacturer Part Number"))
    if pass_mode == "mpn_line":
        return (mpn, _norm_str(item.get("Line Item")))
    return (mpn,)


def _find_matching_pred_index(
    pred_items: list[dict[str, Any]],
    used_pred: set[int],
    gt_key: tuple[str, ...],
    pass_mode: str,
) -> int | None:
    for pi, pred in enumerate(pred_items):
        if pi in used_pred:
            continue
        if _item_align_key(pred, pass_mode) == gt_key:
            return pi
    return None


def _run_align_pass(
    pred_items: list[dict[str, Any]],
    gt_items: list[dict[str, Any]],
    state: tuple[list[tuple[dict[str, Any], dict[str, Any]]], set[int], set[int]],
    pass_mode: str,
) -> None:
    matched, used_pred, used_gt = state
    for gi, gt in enumerate(gt_items):
        if gi in used_gt:
            continue
        gt_key = _item_align_key(gt, pass_mode)
        if not gt_key[0]:
            continue
        pi = _find_matching_pred_index(pred_items, used_pred, gt_key, pass_mode)
        if pi is None:
            continue
        matched.append((pred_items[pi], gt))
        used_pred.add(pi)
        used_gt.add(gi)


def _align_items(
    pred_items: list[dict[str, Any]],
    gt_items: list[dict[str, Any]],
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Align predicted items to ground-truth items by (MPN, Line Item), then MPN, then position."""
    matched: list[tuple[dict[str, Any], dict[str, Any]]] = []
    used_pred: set[int] = set()
    used_gt: set[int] = set()

    for pass_mode in ("mpn_line", "mpn_only"):
        _run_align_pass(pred_items, gt_items, (matched, used_pred, used_gt), pass_mode)

    rem_pred = [p for i, p in enumerate(pred_items) if i not in used_pred]
    rem_gt = [g for i, g in enumerate(gt_items) if i not in used_gt]
    pair_count = min(len(rem_pred), len(rem_gt))
    matched.extend(zip(rem_pred[:pair_count], rem_gt[:pair_count], strict=True))
    return matched, rem_pred[pair_count:], rem_gt[pair_count:]


def _extract_raw_payload(pred_record: dict[str, Any]) -> Any:
    if "raw_output" in pred_record:
        return pred_record["raw_output"]
    return pred_record.get("prediction")


def _parse_json_payload(raw_payload: Any) -> tuple[dict[str, Any] | None, bool]:
    """Return (parsed_dict, is_valid_json) without applying Pydantic coercion yet."""
    if isinstance(raw_payload, dict):
        return raw_payload, True
    if not isinstance(raw_payload, str):
        return None, False
    try:
        parsed = json.loads(raw_payload)
    except json.JSONDecodeError:
        return None, False
    return (parsed, True) if isinstance(parsed, dict) else (None, False)


def _item_has_formula(item: dict[str, Any]) -> bool:
    return any(
        isinstance(val, str) and val.lstrip().startswith(FORMULA_PREFIXES)
        for val in item.values()
    )


def _has_unsanitized_formula(items: list[dict[str, Any]]) -> bool:
    return any(_item_has_formula(item) for item in items)


def _has_duplicate_split_keys(items: list[dict[str, Any]]) -> bool:
    seen: set[tuple[str, str, float, str]] = set()
    for item in items:
        line_item = _norm_str(item.get("Line Item"))
        mpn = _norm_str(item.get("Manufacturer Part Number"))
        if not line_item or not mpn:
            continue
        try:
            cost = round(float(item.get("Cost Price", 0.0)), 6)
        except (TypeError, ValueError):
            return True
        key = (line_item, mpn, cost, _norm_str(item.get("PR #")))
        if key in seen:
            return True
        seen.add(key)
    return False


def _has_nonempty_item_dicts(raw_dict: dict[str, Any] | None) -> bool:
    if not raw_dict:
        return False
    items = raw_dict.get("items")
    if not isinstance(items, list) or not items:
        return False
    return all(isinstance(it, dict) for it in items)


def _is_raw_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _item_has_consistent_amount(item: dict[str, Any]) -> bool:
    if not all(_is_raw_number(item.get(col)) for col in ("Qty", "Cost Price", "Amount")):
        return False
    expected_amt = round(float(item["Qty"]) * float(item["Cost Price"]), 2)
    return abs(float(item["Amount"]) - expected_amt) <= 0.015


def _passes_order_schema(raw_dict: dict[str, Any]) -> bool:
    try:
        OrderOutput.model_validate(raw_dict)
    except ValidationError:
        return False
    return True


def _is_raw_netsuite_valid(raw_dict: dict[str, Any] | None) -> bool:
    """Check whether raw model JSON is immediately NetSuite-import valid without post-processing."""
    if not _has_nonempty_item_dicts(raw_dict):
        return False
    assert raw_dict is not None
    items = raw_dict["items"]
    if not all(_item_has_consistent_amount(it) for it in items):
        return False
    if _has_duplicate_split_keys(items) or _has_unsanitized_formula(items):
        return False
    return _passes_order_schema(raw_dict)


def _run_hybrid_pipeline(
    raw_dict: dict[str, Any] | None, po_number: str
) -> tuple[OrderOutput | None, bool]:
    """Run Pydantic validation + netsuite_po.transforms and verify NetSuite export validity."""
    if raw_dict is None:
        return None, False
    try:
        validated = OrderOutput.model_validate(raw_dict)
    except ValidationError:
        return None, False

    rows = [item.model_dump(by_alias=True) for item in validated.items]
    df = (
        pd.DataFrame(rows, columns=NETSUITE_BASE_COLUMNS)
        if rows
        else pd.DataFrame(columns=NETSUITE_BASE_COLUMNS)
    )
    processed_df, _ = process_order_dataframe(df)
    sanitized_df = sanitize_dataframe(processed_df)
    assert sanitized_df is not None
    issues = validate_export_dataframe(sanitized_df, po_number=po_number)
    has_errors = any(issue["level"] == "error" for issue in issues)
    is_valid = (not has_errors) and (not sanitized_df.empty)
    rebuilt_items = sanitized_df.to_dict(orient="records")
    rebuilt_output = OrderOutput.model_validate(
        {"shipping_cost": validated.shipping_cost, "items": rebuilt_items}
    )
    return rebuilt_output, is_valid


def _item_looks_like_freight(item: dict[str, Any], label_set: set[str]) -> bool:
    mpn = _norm_str(item.get("Manufacturer Part Number")).lower()
    desc = _norm_str(item.get("Item Description")).lower()
    if mpn in {"freight", "tax-fee", "shipping"}:
        return True
    if any(lbl in desc for lbl in label_set):
        return True
    return bool(_FREIGHT_TAX_RE.search(desc) or _FREIGHT_TAX_RE.search(mpn))


def _detect_freight_leakage(pred_items: list[dict[str, Any]], freight_labels: list[str]) -> bool:
    label_set = {lbl.strip().lower() for lbl in freight_labels if lbl.strip()}
    return any(_item_looks_like_freight(item, label_set) for item in pred_items)


def _split_mpn_consolidated(
    mpn: str, pred_items: list[dict[str, Any]], gt_items: list[dict[str, Any]]
) -> bool:
    gt_matches = [g for g in gt_items if _norm_str(g.get("Manufacturer Part Number")) == mpn]
    pred_matches = [p for p in pred_items if _norm_str(p.get("Manufacturer Part Number")) == mpn]
    if len(gt_matches) != 1 or len(pred_matches) != 1:
        return False
    return _num_equal(pred_matches[0].get("Qty"), gt_matches[0].get("Qty")) and _num_equal(
        pred_matches[0].get("Amount"), gt_matches[0].get("Amount")
    )


def _check_split_consolidation(
    pred_items: list[dict[str, Any]],
    gt_items: list[dict[str, Any]],
    split_mpns: list[str],
) -> bool:
    return all(_split_mpn_consolidated(mpn, pred_items, gt_items) for mpn in split_mpns)


@dataclass
class _BucketStats:
    total_quotes: int = 0
    raw_valid_quotes: int = 0
    hybrid_valid_quotes: int = 0
    blank_pr_quotes: int = 0
    pr_hallucination_quotes: int = 0
    freight_quotes: int = 0
    freight_leakage_quotes: int = 0
    split_quotes: int = 0
    split_consolidated_quotes: int = 0
    ship_em_quotes: int = 0
    ship_tp: int = 0
    ship_fp: int = 0
    ship_fn: int = 0
    conf_tp: int = 0
    conf_fp: int = 0
    conf_fn: int = 0
    field_tp: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    field_pred_total: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    field_gt_total: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    field_quote_em: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    latencies: list[float] = field(default_factory=list)


def _is_shipping_match(pred_ship: float | None, gt_ship: float | None) -> bool:
    if gt_ship is None or pred_ship is None:
        return False
    return _num_equal(pred_ship, gt_ship)


def _score_shipping(stats: _BucketStats, pred_ship: float | None, gt_ship: float | None) -> None:
    if gt_ship is None and pred_ship is None:
        stats.ship_em_quotes += 1
        return
    if _is_shipping_match(pred_ship, gt_ship):
        stats.ship_em_quotes += 1
        stats.ship_tp += 1
        return
    if pred_ship is not None:
        stats.ship_fp += 1
    if gt_ship is not None:
        stats.ship_fn += 1


def _record_matched_confidence(
    stats: _BucketStats,
    matched: list[tuple[dict[str, Any], dict[str, Any]]],
    extra_pred: list[dict[str, Any]],
) -> None:
    for pred, gt in matched:
        row_has_err = any(not _field_matches(fname, pred, gt) for fname in _ITEM_FIELDS)
        flagged = float(pred.get("Confidence Score", 1.0)) < 0.8
        _record_conf_outcome(stats, row_has_err=row_has_err, flagged=flagged)
    for pred in extra_pred:
        flagged = float(pred.get("Confidence Score", 1.0)) < 0.8
        _record_conf_outcome(stats, row_has_err=True, flagged=flagged)


def _score_items_and_confidence(
    stats: _BucketStats,
    pred_items: list[dict[str, Any]],
    gt_items: list[dict[str, Any]],
) -> None:
    matched, extra_pred, _ = _align_items(pred_items, gt_items)
    for fname in _ITEM_FIELDS:
        stats.field_pred_total[fname] += len(pred_items)
        stats.field_gt_total[fname] += len(gt_items)
        tp_here = sum(1 for p, g in matched if _field_matches(fname, p, g))
        stats.field_tp[fname] += tp_here
        if len(pred_items) == len(gt_items) and tp_here == len(gt_items):
            stats.field_quote_em[fname] += 1
    _record_matched_confidence(stats, matched, extra_pred)


def _record_conf_outcome(stats: _BucketStats, *, row_has_err: bool, flagged: bool) -> None:
    if row_has_err and flagged:
        stats.conf_tp += 1
    elif (not row_has_err) and flagged:
        stats.conf_fp += 1
    elif row_has_err and (not flagged):
        stats.conf_fn += 1


def _score_blank_pr_case(stats: _BucketStats, pred_items: list[dict[str, Any]]) -> None:
    stats.blank_pr_quotes += 1
    if any(_norm_str(p.get("PR #")) != "" for p in pred_items):
        stats.pr_hallucination_quotes += 1


def _score_freight_case(
    stats: _BucketStats, pred_items: list[dict[str, Any]], freight_labels: list[str]
) -> None:
    stats.freight_quotes += 1
    if _detect_freight_leakage(pred_items, freight_labels):
        stats.freight_leakage_quotes += 1


def _score_split_case(
    stats: _BucketStats,
    pred_items: list[dict[str, Any]],
    gt_items: list[dict[str, Any]],
    split_mpns: list[str],
) -> None:
    stats.split_quotes += 1
    if _check_split_consolidation(pred_items, gt_items, split_mpns):
        stats.split_consolidated_quotes += 1


def _score_edge_cases(
    stats: _BucketStats,
    manifest_rec: dict[str, Any],
    pred_items: list[dict[str, Any]],
    gt_items: list[dict[str, Any]],
) -> None:
    edge_cases = manifest_rec.get("edge_cases", {})
    if edge_cases.get("blank_pr"):
        _score_blank_pr_case(stats, pred_items)
    if edge_cases.get("has_freight_tax"):
        _score_freight_case(stats, pred_items, manifest_rec.get("freight_tax_labels", []))
    if edge_cases.get("has_split_shipment"):
        _score_split_case(stats, pred_items, gt_items, manifest_rec.get("split_shipment_mpns", []))


def _update_bucket(
    stats: _BucketStats,
    manifest_rec: dict[str, Any],
    pred_rec: dict[str, Any] | None,
) -> None:
    stats.total_quotes += 1
    gt = manifest_rec["ground_truth"]
    gt_items: list[dict[str, Any]] = gt.get("items", [])
    gt_ship: float | None = gt.get("shipping_cost")

    raw_dict: dict[str, Any] | None = None
    if pred_rec is not None:
        raw_dict, _ = _parse_json_payload(_extract_raw_payload(pred_rec))
        if isinstance(pred_rec.get("latency_s"), (int, float)):
            stats.latencies.append(float(pred_rec["latency_s"]))

    if _is_raw_netsuite_valid(raw_dict):
        stats.raw_valid_quotes += 1

    hybrid_out, hybrid_valid = _run_hybrid_pipeline(raw_dict, manifest_rec.get("po_number", ""))
    if hybrid_valid:
        stats.hybrid_valid_quotes += 1

    pred_items = (
        [item.model_dump(by_alias=True) for item in hybrid_out.items]
        if hybrid_out is not None
        else []
    )
    pred_ship = hybrid_out.shipping_cost if hybrid_out is not None else None

    _score_shipping(stats, pred_ship, gt_ship)
    _score_items_and_confidence(stats, pred_items, gt_items)
    _score_edge_cases(stats, manifest_rec, pred_items, gt_items)


def _summarize_fields(stats: _BucketStats) -> dict[str, dict[str, float]]:
    fields_summary: dict[str, dict[str, float]] = {}
    for fname in _ITEM_FIELDS:
        prec = _safe_div(stats.field_tp[fname], stats.field_pred_total[fname])
        rec = _safe_div(stats.field_tp[fname], stats.field_gt_total[fname])
        fields_summary[fname] = {
            "exact_match": round(_safe_div(stats.field_quote_em[fname], stats.total_quotes), 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(_f1_score(prec, rec), 4),
        }
    ship_prec = _safe_div(stats.ship_tp, stats.ship_tp + stats.ship_fp)
    ship_rec = _safe_div(stats.ship_tp, stats.ship_tp + stats.ship_fn)
    fields_summary["shipping_cost"] = {
        "exact_match": round(_safe_div(stats.ship_em_quotes, stats.total_quotes), 4),
        "precision": round(ship_prec, 4),
        "recall": round(ship_rec, 4),
        "f1": round(_f1_score(ship_prec, ship_rec), 4),
    }
    return fields_summary


def _summarize_bucket(stats: _BucketStats) -> dict[str, Any]:
    raw_rate = _safe_div(stats.raw_valid_quotes, stats.total_quotes)
    hybrid_rate = _safe_div(stats.hybrid_valid_quotes, stats.total_quotes)
    conf_prec = _safe_div(stats.conf_tp, stats.conf_tp + stats.conf_fp)
    conf_rec = _safe_div(stats.conf_tp, stats.conf_tp + stats.conf_fn)

    return {
        "total_quotes": stats.total_quotes,
        "fields": _summarize_fields(stats),
        "pr_hallucination_rate": round(
            _safe_div(stats.pr_hallucination_quotes, stats.blank_pr_quotes), 4
        ),
        "freight_tax_leakage_rate": round(
            _safe_div(stats.freight_leakage_quotes, stats.freight_quotes), 4
        ),
        "split_shipment_consolidation_accuracy": round(
            _safe_div(stats.split_consolidated_quotes, stats.split_quotes), 4
        ),
        "hybrid_ablation": {
            "raw_schema_pass_rate": round(raw_rate, 4),
            "post_hybrid_validity_rate": round(hybrid_rate, 4),
            "lift": round(hybrid_rate - raw_rate, 4),
        },
        "confidence_error_capture": {
            "precision": round(conf_prec, 4),
            "recall": round(conf_rec, 4),
            "f1": round(_f1_score(conf_prec, conf_rec), 4),
        },
        "latency_s": {
            "median": _percentile(stats.latencies, 0.50),
            "p95": _percentile(stats.latencies, 0.95),
        },
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def evaluate_predictions(
    manifest_records: list[dict[str, Any]],
    prediction_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score contender predictions against manifest records overall and per archetype."""
    pred_by_id = {rec["quote_id"]: rec for rec in prediction_records if "quote_id" in rec}
    overall = _BucketStats()
    by_arch: dict[str, _BucketStats] = defaultdict(_BucketStats)

    for mrec in manifest_records:
        prec = pred_by_id.get(mrec["quote_id"])
        _update_bucket(overall, mrec, prec)
        _update_bucket(by_arch[mrec["archetype"]], mrec, prec)

    return {
        "overall": _summarize_bucket(overall),
        "by_archetype": {arch: _summarize_bucket(b) for arch, b in sorted(by_arch.items())},
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate contender predictions.jsonl against a benchmark manifest.jsonl."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Path to manifest.jsonl.")
    parser.add_argument("--predictions", type=Path, required=True, help="Path to predictions.jsonl.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write full JSON evaluation metrics.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = evaluate_predictions(_load_jsonl(args.manifest), _load_jsonl(args.predictions))
    rendered = json.dumps(report, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
