"""Per-quote scoring and aggregate metric computation reusing benchmarks/evaluate.py."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from benchmarks.analysis.loader import LoadResult
from benchmarks.analysis.registry import ContenderSpec
from benchmarks.evaluate import (
    _ITEM_FIELDS,
    _align_items,
    _check_split_consolidation,
    _detect_freight_leakage,
    _extract_raw_payload,
    _f1_score,
    _field_matches,
    _is_raw_netsuite_valid,
    _norm_str,
    _num_equal,
    _parse_json_payload,
    _percentile,
    _run_hybrid_pipeline,
    _safe_div,
)


@dataclass
class QuoteScore:
    """Exact per-quote outcomes enabling paired stats, calibration, and spot-checks."""

    quote_id: str
    archetype: str
    present: bool
    executed_ok: bool
    error_flag: bool
    invalid_json: bool
    raw_valid: bool
    hybrid_valid: bool
    mpn_em: bool
    mpn_f1: float
    field_tp: dict[str, int]
    field_pred: dict[str, int]
    field_gt: dict[str, int]
    ship_em: bool
    ship_tp: int
    ship_fp: int
    ship_fn: int
    blank_pr: bool
    pr_hallucination: bool
    freight: bool
    freight_leakage: bool
    split: bool
    split_consolidated: bool
    latency_s: float | None
    conf_pairs: list[tuple[float, bool]]
    n3_gt_nonempty_items: int
    n3_false_abstentions: int
    normalized_hybrid_json: str
    pred_items: list[dict[str, Any]]
    pred_ship: float | None
    gt_items: list[dict[str, Any]]
    gt_ship: float | None


@dataclass
class ContenderEvaluation:
    """Full evaluation bundle for one contender across denominator variants."""

    spec: ContenderSpec
    integrity: dict[str, int]
    quote_scores: list[QuoteScore]
    overall: dict[str, Any]
    by_archetype: dict[str, dict[str, Any]]
    executed_only: dict[str, Any] | None
    non_multipage: dict[str, Any]
    two_way_pr: dict[str, Any]
    calibration: dict[str, Any] = field(default_factory=dict)
    bootstrap_mpn_ci: dict[str, float] = field(default_factory=dict)
    wilson_cis: dict[str, dict[str, float]] = field(default_factory=dict)


def _normalize_output_key(
    hybrid_out: Any | None,
    raw_payload: Any,
    present: bool,
) -> str:
    if not present:
        return "__MISSING__"
    if hybrid_out is not None:
        payload = hybrid_out.model_dump(by_alias=True)
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return json.dumps({"__INVALID__": raw_payload}, sort_keys=True, separators=(",", ":"), default=str)


def _extract_conf(item: dict[str, Any]) -> float:
    try:
        return float(item.get("Confidence Score", 1.0))
    except (TypeError, ValueError):
        return 1.0


def _score_single_shipping(
    pred_ship: float | None,
    gt_ship: float | None,
) -> tuple[bool, int, int, int]:
    if gt_ship is None and pred_ship is None:
        return True, 0, 0, 0
    if gt_ship is not None and pred_ship is not None and _num_equal(pred_ship, gt_ship):
        return True, 1, 0, 0
    return False, 0, int(pred_ship is not None), int(gt_ship is not None)


def _score_single_items(
    pred_items: list[dict[str, Any]],
    gt_items: list[dict[str, Any]],
) -> tuple[dict[str, int], dict[str, int], dict[str, int], list[tuple[float, bool]], int, int]:
    matched, extra_pred, _ = _align_items(pred_items, gt_items)
    field_tp = {f: 0 for f in _ITEM_FIELDS}
    field_pred = {f: len(pred_items) for f in _ITEM_FIELDS}
    field_gt = {f: len(gt_items) for f in _ITEM_FIELDS}
    for fname in _ITEM_FIELDS:
        field_tp[fname] = sum(1 for p, g in matched if _field_matches(fname, p, g))

    conf_pairs: list[tuple[float, bool]] = []
    n3_nonempty = 0
    n3_abstain = 0
    for pred, gt in matched:
        row_has_err = any(not _field_matches(fname, pred, gt) for fname in _ITEM_FIELDS)
        conf_pairs.append((_extract_conf(pred), not row_has_err))
        if _norm_str(gt.get("PR #")) != "":
            n3_nonempty += 1
            if _norm_str(pred.get("PR #")) == "":
                n3_abstain += 1
    for pred in extra_pred:
        conf_pairs.append((_extract_conf(pred), False))

    return field_tp, field_pred, field_gt, conf_pairs, n3_nonempty, n3_abstain


def _quote_mpn_f1(tp: int, pred: int, gt: int) -> float:
    if pred == 0 and gt == 0:
        return 1.0
    return _f1_score(_safe_div(tp, pred), _safe_div(tp, gt))


def _score_quote(manifest_rec: dict[str, Any], pred_rec: dict[str, Any] | None) -> QuoteScore:
    gt = manifest_rec["ground_truth"]
    gt_items: list[dict[str, Any]] = gt.get("items", [])
    gt_ship: float | None = gt.get("shipping_cost")

    present = pred_rec is not None
    raw_payload = _extract_raw_payload(pred_rec) if pred_rec is not None else None
    error_flag = bool(pred_rec is not None and (pred_rec.get("error") or raw_payload is None))
    executed_ok = present and not error_flag
    raw_dict: dict[str, Any] | None = None
    invalid_json = False
    latency_s: float | None = None

    if executed_ok and pred_rec is not None:
        raw_dict, ok = _parse_json_payload(raw_payload)
        invalid_json = not ok or raw_dict is None
    if pred_rec is not None and isinstance(pred_rec.get("latency_s"), (int, float)):
        latency_s = float(pred_rec["latency_s"])

    raw_valid = _is_raw_netsuite_valid(raw_dict)
    hybrid_out, hybrid_valid = _run_hybrid_pipeline(raw_dict, manifest_rec.get("po_number", ""))
    pred_items = (
        [item.model_dump(by_alias=True) for item in hybrid_out.items]
        if hybrid_out is not None
        else []
    )
    pred_ship = hybrid_out.shipping_cost if hybrid_out is not None else None

    ship_em, ship_tp, ship_fp, ship_fn = _score_single_shipping(pred_ship, gt_ship)
    f_tp, f_pred, f_gt, conf_pairs, n3_ne, n3_ab = _score_single_items(pred_items, gt_items)
    mpn = "Manufacturer Part Number"
    mpn_em = (len(pred_items) == len(gt_items)) and (f_tp[mpn] == len(gt_items))
    ec = manifest_rec.get("edge_cases", {})
    blank_pr = bool(ec.get("blank_pr"))
    freight = bool(ec.get("has_freight_tax"))
    split = bool(ec.get("has_split_shipment"))

    return QuoteScore(
        quote_id=manifest_rec["quote_id"],
        archetype=manifest_rec["archetype"],
        present=present,
        executed_ok=executed_ok,
        error_flag=error_flag,
        invalid_json=invalid_json,
        raw_valid=raw_valid,
        hybrid_valid=hybrid_valid,
        mpn_em=mpn_em,
        mpn_f1=_quote_mpn_f1(f_tp[mpn], f_pred[mpn], f_gt[mpn]),
        field_tp=f_tp,
        field_pred=f_pred,
        field_gt=f_gt,
        ship_em=ship_em,
        ship_tp=ship_tp,
        ship_fp=ship_fp,
        ship_fn=ship_fn,
        blank_pr=blank_pr,
        pr_hallucination=blank_pr and any(_norm_str(p.get("PR #")) != "" for p in pred_items),
        freight=freight,
        freight_leakage=freight
        and _detect_freight_leakage(pred_items, manifest_rec.get("freight_tax_labels", [])),
        split=split,
        split_consolidated=(
            _check_split_consolidation(
                pred_items, gt_items, manifest_rec.get("split_shipment_mpns", [])
            )
            if split
            else True
        ),
        latency_s=latency_s,
        conf_pairs=conf_pairs,
        n3_gt_nonempty_items=n3_ne,
        n3_false_abstentions=n3_ab,
        normalized_hybrid_json=_normalize_output_key(hybrid_out, raw_payload, present),
        pred_items=pred_items,
        pred_ship=pred_ship,
        gt_items=gt_items,
        gt_ship=gt_ship,
    )


def _summarize_scores(scores: list[QuoteScore]) -> dict[str, Any]:
    total = len(scores)
    fields_summary: dict[str, dict[str, float]] = {}
    for fname in _ITEM_FIELDS:
        tp = sum(s.field_tp[fname] for s in scores)
        pr_tot = sum(s.field_pred[fname] for s in scores)
        gt_tot = sum(s.field_gt[fname] for s in scores)
        em = sum(
            1
            for s in scores
            if s.field_pred[fname] == s.field_gt[fname] and s.field_tp[fname] == s.field_gt[fname]
        )
        prec = _safe_div(tp, pr_tot)
        rec = _safe_div(tp, gt_tot)
        fields_summary[fname] = {
            "exact_match": round(_safe_div(em, total), 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(_f1_score(prec, rec), 4),
        }

    ship_tp = sum(s.ship_tp for s in scores)
    ship_fp = sum(s.ship_fp for s in scores)
    ship_fn = sum(s.ship_fn for s in scores)
    ship_em = sum(1 for s in scores if s.ship_em)
    s_prec = _safe_div(ship_tp, ship_tp + ship_fp)
    s_rec = _safe_div(ship_tp, ship_tp + ship_fn)
    fields_summary["shipping_cost"] = {
        "exact_match": round(_safe_div(ship_em, total), 4),
        "precision": round(s_prec, 4),
        "recall": round(s_rec, 4),
        "f1": round(_f1_score(s_prec, s_rec), 4),
    }

    raw_rate = _safe_div(sum(1 for s in scores if s.raw_valid), total)
    hybrid_rate = _safe_div(sum(1 for s in scores if s.hybrid_valid), total)
    conf_tp = sum(1 for s in scores for c, ok in s.conf_pairs if (not ok) and c < 0.8)
    conf_fp = sum(1 for s in scores for c, ok in s.conf_pairs if ok and c < 0.8)
    conf_fn = sum(1 for s in scores for c, ok in s.conf_pairs if (not ok) and c >= 0.8)
    c_prec = _safe_div(conf_tp, conf_tp + conf_fp)
    c_rec = _safe_div(conf_tp, conf_tp + conf_fn)
    latencies = [s.latency_s for s in scores if s.latency_s is not None]

    blank_n = sum(1 for s in scores if s.blank_pr)
    freight_n = sum(1 for s in scores if s.freight)
    split_n = sum(1 for s in scores if s.split)

    return {
        "total_quotes": total,
        "fields": fields_summary,
        "pr_hallucination_rate": round(
            _safe_div(sum(1 for s in scores if s.pr_hallucination), blank_n), 4
        ),
        "freight_tax_leakage_rate": round(
            _safe_div(sum(1 for s in scores if s.freight_leakage), freight_n), 4
        ),
        "split_shipment_consolidation_accuracy": round(
            _safe_div(sum(1 for s in scores if s.split and s.split_consolidated), split_n), 4
        ),
        "hybrid_ablation": {
            "raw_schema_pass_rate": round(raw_rate, 4),
            "post_hybrid_validity_rate": round(hybrid_rate, 4),
            "lift": round(hybrid_rate - raw_rate, 4),
        },
        "confidence_error_capture": {
            "precision": round(c_prec, 4),
            "recall": round(c_rec, 4),
            "f1": round(_f1_score(c_prec, c_rec), 4),
        },
        "latency_s": {
            "median": _percentile(latencies, 0.50),
            "p95": _percentile(latencies, 0.95),
        },
    }


def _summarize_two_way_pr(scores: list[QuoteScore]) -> dict[str, Any]:
    blank_quotes = sum(1 for s in scores if s.blank_pr)
    halluc_quotes = sum(1 for s in scores if s.pr_hallucination)
    n3_gt_items = sum(s.n3_gt_nonempty_items for s in scores)
    n3_abstain = sum(s.n3_false_abstentions for s in scores)
    return {
        "n4_blank_pr_quotes": blank_quotes,
        "n4_hallucination_quotes": halluc_quotes,
        "n4_hallucination_rate": round(_safe_div(halluc_quotes, blank_quotes), 4),
        "n3_gt_nonempty_items": n3_gt_items,
        "n3_false_abstention_items": n3_abstain,
        "n3_false_abstention_rate": round(_safe_div(n3_abstain, n3_gt_items), 4),
    }


def evaluate_contender(
    spec: ContenderSpec,
    manifest_records: list[dict[str, Any]],
    load_result: LoadResult,
) -> ContenderEvaluation:
    """Score one contender on full denominator, executed-only, and 4-archetype subsets."""
    quote_scores = [_score_quote(rec, load_result.pred_by_id.get(rec["quote_id"])) for rec in manifest_records]
    by_arch_scores: dict[str, list[QuoteScore]] = defaultdict(list)
    for qs in quote_scores:
        by_arch_scores[qs.archetype].append(qs)

    executed_scores = [qs for qs in quote_scores if qs.executed_ok]
    executed_only = (
        _summarize_scores(executed_scores) if len(executed_scores) < len(quote_scores) else None
    )
    non_mp_scores = [qs for qs in quote_scores if qs.archetype != "multipage_pdf"]

    return ContenderEvaluation(
        spec=spec,
        integrity=load_result.to_dict(),
        quote_scores=quote_scores,
        overall=_summarize_scores(quote_scores),
        by_archetype={arch: _summarize_scores(items) for arch, items in sorted(by_arch_scores.items())},
        executed_only=executed_only,
        non_multipage=_summarize_scores(non_mp_scores),
        two_way_pr=_summarize_two_way_pr(quote_scores),
    )


def compute_max_tokens_deltas(evals: dict[str, ContenderEvaluation]) -> list[dict[str, Any]]:
    """Compute max_tokens=2500 -> 6144 deltas for Tier-S F2 and F4."""
    deltas: list[dict[str, Any]] = []
    for base_id, low_id in (("F2", "F2_max2500"), ("F4", "F4_max2500")):
        hi = evals.get(f"tier_s_500:{base_id}")
        lo = evals.get(f"tier_s_500:{low_id}")
        if hi is None or lo is None:
            continue
        hi_mpn = hi.overall["fields"]["Manufacturer Part Number"]["f1"]
        lo_mpn = lo.overall["fields"]["Manufacturer Part Number"]["f1"]
        hi_val = hi.overall["hybrid_ablation"]["post_hybrid_validity_rate"]
        lo_val = lo.overall["hybrid_ablation"]["post_hybrid_validity_rate"]
        hi_nm = hi.non_multipage["fields"]["Manufacturer Part Number"]["f1"]
        lo_nm = lo.non_multipage["fields"]["Manufacturer Part Number"]["f1"]
        deltas.append(
            {
                "contender": base_id,
                "label": hi.spec.label,
                "mpn_f1_2500": lo_mpn,
                "mpn_f1_6144": hi_mpn,
                "mpn_f1_delta": round(hi_mpn - lo_mpn, 4),
                "non_mp_mpn_f1_2500": lo_nm,
                "non_mp_mpn_f1_6144": hi_nm,
                "non_mp_mpn_f1_delta": round(hi_nm - lo_nm, 4),
                "hybrid_validity_2500": lo_val,
                "hybrid_validity_6144": hi_val,
                "hybrid_validity_delta": round(hi_val - lo_val, 4),
                "invalid_json_2500": lo.integrity["invalid_json_rows"],
                "invalid_json_6144": hi.integrity["invalid_json_rows"],
                "truncated_2500": lo.integrity["truncated_rows"],
                "truncated_6144": hi.integrity["truncated_rows"],
            }
        )
    return deltas
