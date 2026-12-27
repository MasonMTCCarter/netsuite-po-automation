"""Property and edge-case tests for Issue #2 (guardrail_sim) and Issue #3 (cascade_sim)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.analysis.cascade_sim import (
    _escalation_mask_confidence,
    _select_best_tau_on_indices,
    build_cost_profile,
    compute_oracle_mask,
    evaluate_policy_point,
    extract_pareto_frontier,
    run_cascade_simulation,
    run_loocv_for_pair,
)
from benchmarks.analysis.guardrail_sim import (
    CANONICAL_GROUNDING_MODE,
    GROUNDING_MODES,
    TAXONOMY_BUCKETS,
    QuoteGuardrailFlags,
    SourceDocument,
    apply_pr_grounding_filter,
    classify_mpn_mismatch,
    compute_mpn_failure_taxonomy,
    extract_quote_guardrail_flags,
    is_pr_grounded,
    levenshtein_ratio,
    load_source_texts,
    simulate_contender_guardrails,
)
from benchmarks.analysis.loader import (
    extract_output_tokens,
    extract_usage_cost,
    load_deduplicated_predictions,
    normalize_prediction_payload,
)
from benchmarks.analysis.metrics import evaluate_contender
from benchmarks.analysis.registry import ContenderSpec
from benchmarks.analysis.reporting import _collapse_pareto_rows


def _item(
    line: str = "1",
    mpn: str = "ABC-100",
    qty: float = 2.0,
    price: float = 10.0,
    amount: float | None = None,
    pr: str = "",
    conf: float | None = 0.95,
    desc: str = "Widget",
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "Line Item": line,
        "Customer/Project": "",
        "Custom WBS Task": "",
        "PO": "PO-1",
        "PR #": pr,
        "Manufacturer Part Number": mpn,
        "Item Description": desc,
        "Qty": qty,
        "Cost Price": price,
        "Amount": round(qty * price, 2) if amount is None else amount,
    }
    if conf is not None:
        row["Confidence Score"] = conf
    return row


def _manifest_rec(
    qid: str,
    *,
    archetype: str = "digital_pdf",
    items: list[dict[str, Any]] | None = None,
    blank_pr: bool = True,
    file_path: str = "",
    split: bool = False,
) -> dict[str, Any]:
    gt_items = items if items is not None else [_item(mpn="ABC-100", pr="" if blank_pr else "PR-10")]
    return {
        "quote_id": qid,
        "archetype": archetype,
        "vendor_name": "Vendor X",
        "po_number": "PO-1",
        "file_path": file_path,
        "edge_cases": {
            "blank_pr": blank_pr,
            "has_freight_tax": False,
            "has_split_shipment": split,
        },
        "freight_tax_labels": [],
        "split_shipment_mpns": [gt_items[0]["Manufacturer Part Number"]] if split and gt_items else [],
        "ground_truth": {"shipping_cost": None, "items": gt_items},
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def _eval_from_records(
    tmp_path: Path,
    cid: str,
    manifest: list[dict[str, Any]],
    preds: list[dict[str, Any]],
) -> tuple[Any, dict[str, dict[str, Any]]]:
    path = tmp_path / f"{cid}.jsonl"
    _write_jsonl(path, preds)
    spec = ContenderSpec(cid, cid, "routing_sweep", "tier_r_35", "native_pdf", 8192, str(path))
    ids = [r["quote_id"] for r in manifest]
    lr = load_deduplicated_predictions(path, ids, max_tokens=8192)
    return evaluate_contender(spec, manifest, lr), lr.pred_by_id


def test_normalize_prediction_payload_variants() -> None:
    # items dict
    n_items = normalize_prediction_payload({"raw_output": {"items": [_item(conf=0.8)]}})
    assert not n_items.parse_failure and not n_items.empty_items and len(n_items.items) == 1
    assert n_items.min_confidence == 0.8 and n_items.missing_confidence_items == 0

    # line_items dict + empty items fallback
    n_line = normalize_prediction_payload({"raw_output": {"line_items": [_item(conf=0.6)]}})
    assert not n_line.parse_failure and len(n_line.items) == 1 and n_line.min_confidence == 0.6

    n_fallback = normalize_prediction_payload({"raw_output": {"items": [], "line_items": [_item(conf=0.7)]}})
    assert not n_fallback.parse_failure and len(n_fallback.items) == 1 and n_fallback.min_confidence == 0.7

    n_null_items = normalize_prediction_payload({"raw_output": {"items": None, "line_items": []}})
    assert not n_null_items.parse_failure and n_null_items.empty_items

    # JSON-encoded string
    n_jstr = normalize_prediction_payload(
        {"raw_output": json.dumps({"items": [_item(conf=1.4), _item(conf=-0.2)]})}
    )
    assert not n_jstr.parse_failure and n_jstr.item_confidences == [1.0, 0.0]
    assert n_jstr.min_confidence == 0.0

    # Empty, unparseable, fenced, error, and bad-type items -> parse_failure
    for bad in (
        "",
        "   ",
        "{bad json",
        "```json\n{\"items\": []}\n```",
        "ERROR: timeout",
        {"items": "oops"},
        {"items": ["not_a_dict"]},
        {"items": [_item(conf=0.8), "bad_row"]},
    ):
        res = normalize_prediction_payload({"raw_output": bad})
        assert res.parse_failure is True and res.min_confidence == 0.0

    # Missing confidence defaults to 1.0 and increments counter
    n_miss = normalize_prediction_payload({"raw_output": {"items": [_item(conf=None)]}})
    assert n_miss.missing_confidence_items == 1 and n_miss.min_confidence == 1.0

    # Empty valid list -> empty_items (not parse_failure)
    n_empty = normalize_prediction_payload({"raw_output": {"items": []}})
    assert n_empty.parse_failure is False and n_empty.empty_items is True and n_empty.min_confidence == 0.0

    # Token & cost keys across providers
    assert extract_output_tokens({"usage": {"completion_tokens": 111}}) == 111
    assert extract_output_tokens({"usage": {"output_tokens": 222}}) == 222
    assert extract_output_tokens({"usage": {"candidatesTokenCount": 333}}) == 333
    assert extract_output_tokens({"usage": {"completion_tokens": True}}) is None
    assert extract_usage_cost({"cost_usd": 0.012}) == 0.012
    assert extract_usage_cost({"usage": {"cost": 0.004}}) == 0.004
    assert extract_usage_cost({"usage": {"cost": float("nan")}}) is None


def test_pr_grounding_three_modes_and_unverifiable_scan(tmp_path: Path) -> None:
    source = "Ref Quote: WA DES #23623 | Project Alpha-Beta 2024"
    # strict matches case-insensitively with exact punctuation
    assert is_pr_grounded("wa des #23623", source, "strict") is True
    assert is_pr_grounded("WA DES 23623", source, "strict") is False
    # alnum_norm ignores punctuation/spaces
    assert is_pr_grounded("WA DES 23623", source, "alnum_norm") is True
    assert is_pr_grounded("23623 WA DES", source, "alnum_norm") is False
    # token_all permits reordered tokens of length >= 2
    assert is_pr_grounded("23623 WA DES", source, "token_all") is True
    assert is_pr_grounded("WA DES 99999", source, "token_all") is False
    # single-char PR falls back to alnum_norm
    assert is_pr_grounded("2", "Line 2", "token_all") is True
    assert is_pr_grounded("", source, "strict") is False
    assert is_pr_grounded("WA", "", "alnum_norm") is False

    # unverifiable_scan leaves PR# untouched
    scan_doc = SourceDocument(text="", status="unverifiable_scan")
    filtered, stripped, ungrounded = apply_pr_grounding_filter(
        [_item(pr="HALLUC-123")], scan_doc, "alnum_norm"
    )
    assert stripped == 0 and ungrounded is False and filtered[0]["PR #"] == "HALLUC-123"

    # load_source_texts tags scanned_pdf with empty OCR as unverifiable_scan
    manifest = [_manifest_rec("scan_1", archetype="scanned_pdf", file_path="missing.pdf")]
    ocr_path = tmp_path / "ocr.jsonl"
    _write_jsonl(ocr_path, [{"quote_id": "scan_1", "markdown": "   "}])
    docs = load_source_texts(manifest, tmp_path, ocr_path)
    assert docs["scan_1"].status == "unverifiable_scan"


def test_structural_flags_and_counterfactual_pr_deltas(tmp_path: Path) -> None:
    manifest = [
        _manifest_rec("q_halluc", blank_pr=True, items=[_item(mpn="M1", pr="")]),
        _manifest_rec("q_real_pr", blank_pr=False, items=[_item(mpn="M2", pr="WA DES #23623")]),
        _manifest_rec("q_math", blank_pr=True, items=[_item(mpn="M3", qty=2, price=10.0, amount=20.0)]),
        _manifest_rec("q_blank_mpn", blank_pr=True, items=[_item(mpn="M4", pr="")]),
    ]
    preds = [
        {"quote_id": "q_halluc", "raw_output": {"items": [_item(mpn="M1", pr="INVENTED-99")]}},
        {"quote_id": "q_real_pr", "raw_output": {"items": [_item(mpn="M2", pr="WA DES #23623")]}},
        {"quote_id": "q_math", "raw_output": {"items": [_item(mpn="M3", qty=2, price=10.0, amount=20.05)]}},
        {"quote_id": "q_blank_mpn", "raw_output": {"items": [_item(mpn="", pr="")]}},
    ]
    ev, pred_map = _eval_from_records(tmp_path, "T1", manifest, preds)
    docs = {
        "q_halluc": SourceDocument("Vendor quote M1 no PR here", "native_text"),
        "q_real_pr": SourceDocument("Reference: WA DES #23623 M2", "native_text"),
        "q_math": SourceDocument("M3 qty 2 price 10.00", "native_text"),
        "q_blank_mpn": SourceDocument("M4 item", "native_text"),
    }
    boot_idx = np.random.default_rng(7).integers(0, len(manifest), size=(200, len(manifest)))
    res, flags_map = simulate_contender_guardrails(ev, manifest, pred_map, docs, boot_idx=boot_idx)

    assert flags_map["q_halluc"].flags["pr_ungrounded"] is True
    assert flags_map["q_real_pr"].flags["pr_ungrounded"] is False
    assert flags_map["q_math"].flags["math_mismatch"] is True
    assert flags_map["q_math"].flags["post_hybrid_repaired"] is True
    assert flags_map["q_blank_mpn"].flags["blank_mpn"] is True

    # Guardrail A strips hallucinated PR# without hurting grounded PR#
    mode_res = res["guardrail_a_modes"][CANONICAL_GROUNDING_MODE]
    assert mode_res["before"]["n4_hallucination_quotes"] == 1
    assert mode_res["after"]["n4_hallucination_quotes"] == 0
    assert mode_res["after"]["n3_false_abstention_items"] == 0
    assert mode_res["stripped_pr_items"] == 1
    assert res["guardrail_b_structural"]["quote_error_capture"]["recall"] == 1.0
    json.dumps(res, allow_nan=False)

    # Exact math tolerance boundary check (0.02 is NOT flagged; 0.021 IS flagged)
    m_tol = [_manifest_rec("qt", items=[_item(mpn="M1", qty=1, price=10.0, amount=10.0)])]
    ev_eq, pm_eq = _eval_from_records(
        tmp_path, "eq", m_tol, [{"quote_id": "qt", "raw_output": {"items": [_item(mpn="M1", qty=1, price=10.0, amount=10.02)]}}]
    )
    f_eq = extract_quote_guardrail_flags(pm_eq["qt"], ev_eq.quote_scores[0], SourceDocument("M1", "native_text"))
    assert f_eq.flags["math_mismatch"] is False

    ev_gt, pm_gt = _eval_from_records(
        tmp_path, "gt", m_tol, [{"quote_id": "qt", "raw_output": {"items": [_item(mpn="M1", qty=1, price=10.0, amount=10.021)]}}]
    )
    f_gt = extract_quote_guardrail_flags(pm_gt["qt"], ev_gt.quote_scores[0], SourceDocument("M1", "native_text"))
    assert f_gt.flags["math_mismatch"] is True

    # Currency-formatted string math mismatch & line_items-only pr_ungrounded flag
    ev_cur, pm_cur = _eval_from_records(
        tmp_path,
        "cur",
        m_tol,
        [
            {
                "quote_id": "qt",
                "raw_output": {
                    "line_items": [
                        _item(mpn="M1", qty="2", price="$10.00", amount="$25.00", pr="FAKE-PR-99")
                    ]
                },
            }
        ],
    )
    f_cur = extract_quote_guardrail_flags(pm_cur["qt"], ev_cur.quote_scores[0], SourceDocument("M1 only", "native_text"))
    assert f_cur.flags["math_mismatch"] is True
    assert f_cur.flags["pr_ungrounded"] is True


def test_mpn_failure_taxonomy_all_buckets(tmp_path: Path) -> None:
    src = "DigiKey SKU: 255-5407-ND | Desc: Relay SPST"
    assert classify_mpn_mismatch("", "ALQ3F12", src) == "blank_omitted"
    assert classify_mpn_mismatch("CF14-JT1M-00", "CF14JT1M00", src) == "format_or_char_mutation"
    assert classify_mpn_mismatch("255-5407-ND", "ALQ3F12", src) == "vendor_sku_or_wrong_column"
    assert classify_mpn_mismatch("3385-AZ9375-1A-12DEF-ND", "AZ9375-1A-12DEF", "3385-AZ9375-1A-12DEF-ND AZ9375-1A-12DEF") == "vendor_sku_or_wrong_column"
    # Truncated GT substring must NOT match inside GT itself in source text
    assert classify_mpn_mismatch("MO-305-D", "MO305D1A07", "Item MO305D1A07 desc") == "truncation_or_affix_drift"
    assert classify_mpn_mismatch("H-9882-BL", "H-9882BLU", "$17,200 H-9882BLU Bin") == "truncation_or_affix_drift"
    # Truncated GT that genuinely appears elsewhere in source IS vendor_sku_or_wrong_column
    assert classify_mpn_mismatch("MO-305-D", "MO305D1A07", "Item MO305D1A07 alt MO-305-D") == "vendor_sku_or_wrong_column"
    # Cross-line alnum fusion must NOT count as verbatim vendor SKU
    assert classify_mpn_mismatch("GLS-2106-5/16", "GLS-2106", "GLS-2106\n\n5/16 STRAND") == "truncation_or_affix_drift"
    assert classify_mpn_mismatch("ABC1234", "ABC1234-EXT", "no match") == "truncation_or_affix_drift"
    assert classify_mpn_mismatch("ABC-10X", "ABC-100", "no match") == "format_or_char_mutation"
    assert classify_mpn_mismatch("ZZZZ-9999", "ALQ3F12", "no match") == "hallucinated_or_synthetic_drift"
    assert math.isclose(levenshtein_ratio("abc", "abc"), 1.0)
    assert math.isclose(levenshtein_ratio("abc", "xyz"), 0.0)

    manifest = [
        _manifest_rec("q1", items=[_item(line="1", mpn="M1"), _item(line="2", mpn="M2")]),
    ]
    preds = [
        {"quote_id": "q1", "raw_output": {"items": [_item(line="1", mpn="M1-BAD")]}},
    ]
    ev, _ = _eval_from_records(tmp_path, "tax", manifest, preds)
    tax = compute_mpn_failure_taxonomy(ev, {"q1": SourceDocument("", "native_text")})
    assert set(tax["buckets"].keys()) == set(TAXONOMY_BUCKETS)
    assert sum(b["count"] for b in tax["buckets"].values()) == tax["total_errors"]
    assert tax["buckets"]["item_count_or_alignment_drop"]["count"] == 1
    assert tax["buckets"]["truncation_or_affix_drift"]["count"] == 1


def test_cascade_invariants_oracle_dinkelbach_and_loocv_leakage(tmp_path: Path) -> None:
    # q1: T1 emits 10 items (0 TP, 10 pred, 1 gt -> f1=0.0); T2 emits 1 wrong item (0 TP, 1 pred, 1 gt -> f1=0.0).
    # Naive quote-level oracle keeps T1 (hurting micro F1!), while Dinkelbach picks T2.
    manifest = [
        _manifest_rec("q1", items=[_item(line="1", mpn="G1")]),
        _manifest_rec("q2", items=[_item(line="1", mpn="G2")]),
        _manifest_rec("q3", items=[_item(line="1", mpn="G3")]),
        _manifest_rec("q4", items=[_item(line="1", mpn="G4")]),
    ]
    t1_preds = [
        {
            "quote_id": "q1",
            "latency_s": 1.0,
            "usage": {"cost": 0.001},
            "raw_output": {"items": [_item(line=str(i), mpn=f"FP{i}", conf=0.95) for i in range(10)]},
        },
        {"quote_id": "q2", "latency_s": 1.0, "usage": {"cost": 0.001}, "raw_output": {"items": [_item(mpn="BAD2", conf=0.60)]}},
        {"quote_id": "q3", "latency_s": 1.0, "usage": {"cost": 0.001}, "raw_output": {"items": [_item(mpn="G3", conf=0.98)]}},
        {"quote_id": "q4", "latency_s": 1.0, "usage": {"cost": 0.001}, "raw_output": {"items": [_item(mpn="G4", conf=0.90)]}},
    ]
    t2_preds = [
        {"quote_id": "q1", "latency_s": 5.0, "usage": {"cost": 0.010}, "raw_output": {"items": [_item(mpn="WRONG1", conf=0.99)]}},
        {"quote_id": "q2", "latency_s": 5.0, "usage": {"cost": 0.010}, "raw_output": {"items": [_item(mpn="G2", conf=0.99)]}},
        {"quote_id": "q3", "latency_s": 5.0, "usage": {"cost": 0.010}, "raw_output": {"items": [_item(mpn="G3", conf=0.99)]}},
        {"quote_id": "q4", "latency_s": 5.0, "usage": {"cost": 0.010}, "raw_output": {"items": [_item(mpn="G4", conf=0.99)]}},
    ]
    ev1, pm1 = _eval_from_records(tmp_path, "gemini-3.1-flash-lite", manifest, t1_preds)
    ev2, pm2 = _eval_from_records(tmp_path, "G4-Native-PDF", manifest, t2_preds)
    ev2_nocost, pm2_nocost = _eval_from_records(
        tmp_path,
        "G7",
        manifest,
        [{k: v for k, v in r.items() if k != "usage"} for r in t2_preds],
    )

    qids = [r["quote_id"] for r in manifest]
    c1 = build_cost_profile("OR-Haiku-5.5-NativePDF", qids, pm1)
    c2 = build_cost_profile("G4-Native-PDF", qids, pm2)
    c_unlogged = build_cost_profile("G7", qids, pm2_nocost)
    assert c_unlogged.cost_source == "unavailable" and c_unlogged.mean_usd is None

    flags = [
        QuoteGuardrailFlags(
            qid,
            {k: False for k in ("parse_failure", "empty_items", "blank_mpn", "math_mismatch", "post_hybrid_repaired", "pr_ungrounded")},
            {m: False for m in GROUNDING_MODES},
            "native_text",
            min_conf,
            0,
            False,
        )
        for qid, min_conf in zip(qids, [0.95, 0.60, 0.98, 0.90], strict=True)
    ]

    # Monotonic escalation rate with tau & boundary identities
    taus = [0.0, 0.75, 0.90, 0.95, 0.99, 1.01]
    esc_rates = [sum(_escalation_mask_confidence(flags, t)) / len(flags) for t in taus]
    assert esc_rates == sorted(esc_rates)
    assert esc_rates[0] == 0.0 and esc_rates[-1] == 1.0

    boot_idx = np.random.default_rng(11).integers(0, len(qids), size=(200, len(qids)))
    o_mask = compute_oracle_mask(ev1.quote_scores, ev2.quote_scores)
    assert o_mask[0] is True and o_mask[1] is True and o_mask[2] is False and o_mask[3] is False
    oracle_pt = evaluate_policy_point(
        "oracle_upper_bound", None, o_mask,
        t1_id="T1", t2_id="T2",
        t1_scores=ev1.quote_scores, t2_scores=ev2.quote_scores,
        cost1=c1, cost2=c2, oracle_mpn_f1=0.0, boot_idx=boot_idx,
    )
    o_f1 = oracle_pt["blended_mpn_f1"]

    pt_t1 = evaluate_policy_point(
        "baseline_tier1_only", 0.0, [False] * 4,
        t1_id="T1", t2_id="T2",
        t1_scores=ev1.quote_scores, t2_scores=ev2.quote_scores,
        cost1=c1, cost2=c2, oracle_mpn_f1=o_f1, boot_idx=boot_idx,
    )
    pt_t2 = evaluate_policy_point(
        "baseline_tier2_only", 1.01, [True] * 4,
        t1_id="T1", t2_id="T2",
        t1_scores=ev1.quote_scores, t2_scores=ev2.quote_scores,
        cost1=c1, cost2=c2, oracle_mpn_f1=o_f1, boot_idx=boot_idx,
    )
    pt_half = evaluate_policy_point(
        "confidence_only", 0.96, _escalation_mask_confidence(flags, 0.96),
        t1_id="T1", t2_id="T2",
        t1_scores=ev1.quote_scores, t2_scores=ev2.quote_scores,
        cost1=c1, cost2=c2, oracle_mpn_f1=o_f1, boot_idx=boot_idx,
    )
    # Exact blended cost & latency equations
    assert math.isclose(pt_t1["blended_cost_per_quote"], 0.001, abs_tol=1e-9)
    assert math.isclose(pt_t1["blended_mean_latency_s"], 1.0, abs_tol=1e-9)
    assert math.isclose(pt_t2["blended_cost_per_quote"], 0.011, abs_tol=1e-9)
    assert math.isclose(pt_t2["blended_mean_latency_s"], 6.0, abs_tol=1e-9)
    assert math.isclose(pt_half["blended_cost_per_quote"], (4 * 0.001 + 3 * 0.010) / 4, abs_tol=1e-9)
    assert math.isclose(pt_half["blended_mean_latency_s"], (4 * 1.0 + 3 * 5.0) / 4, abs_tol=1e-9)
    # Oracle dominates all policies including 100% Tier-2
    assert o_f1 >= pt_t1["blended_mpn_f1"]
    assert o_f1 >= pt_t2["blended_mpn_f1"]
    assert o_f1 >= pt_half["blended_mpn_f1"]

    # Equal T1 and T2 -> oracle_capture_ratio is None (no div-by-zero / NaN)
    same_pt = evaluate_policy_point(
        "confidence_only", 0.5, [False] * 4,
        t1_id="T2", t2_id="T2",
        t1_scores=ev2.quote_scores, t2_scores=ev2.quote_scores,
        cost1=c2, cost2=c2, oracle_mpn_f1=ev2.overall["fields"]["Manufacturer Part Number"]["f1"],
        boot_idx=boot_idx,
    )
    assert same_pt["oracle_capture_ratio"] is None

    # Unlogged Tier-2 cost yields None cost/savings while preserving tier2_call_savings_pct
    unlogged_pt = evaluate_policy_point(
        "confidence_only", 0.75, [False, True, False, False],
        t1_id="T1", t2_id="G7",
        t1_scores=ev1.quote_scores, t2_scores=ev2_nocost.quote_scores,
        cost1=c1, cost2=c_unlogged, oracle_mpn_f1=o_f1, boot_idx=boot_idx,
    )
    assert unlogged_pt["blended_cost_per_quote"] is None
    assert unlogged_pt["cost_savings_vs_tier2_pct"] is None
    assert unlogged_pt["tier2_call_savings_pct"] == 75.0

    # LOOCV leakage-freedom: mutating held-out quote i cannot change selected tau_i
    tau_grid = (0.0, 0.75, 0.90, 0.99)
    masks = {t: _escalation_mask_confidence(flags, t) for t in tau_grid}
    tau_before, _ = _select_best_tau_on_indices(
        [1, 2, 3], tau_grid, lambda t: masks[t], ev1.quote_scores, ev2.quote_scores, 0.5
    )
    mutated_t2 = list(ev2.quote_scores)
    mutated_t2[0] = ev1.quote_scores[0]
    tau_after, _ = _select_best_tau_on_indices(
        [1, 2, 3], tau_grid, lambda t: masks[t], ev1.quote_scores, mutated_t2, 0.5
    )
    assert tau_before == tau_after

    # Budget-infeasible fold handling (every mask escalates 100% > 0.30)
    always_on = {0.85: [True] * 4, 0.95: [True] * 4}
    loocv_inf = run_loocv_for_pair(
        "hybrid_or", (0.85, 0.95), always_on,
        t1_scores=ev1.quote_scores, t2_scores=ev2.quote_scores, cost1=c1, cost2=c2, budget=0.30,
    )
    assert loocv_inf["budget_infeasible_folds"] == 4

    # Full run_cascade_simulation + Pareto non-domination + zero NaN/Inf
    evals = {
        "tier_r_35:gemini-3.1-flash-lite": ev1,
        "tier_r_35:G4-Native-PDF": ev2,
        "tier_r_35:G7": ev2_nocost,
    }
    pred_maps = {
        "tier_r_35:gemini-3.1-flash-lite": pm1,
        "tier_r_35:G4-Native-PDF": pm2,
        "tier_r_35:G7": pm2_nocost,
    }
    tier_r_flags = {"tier_r_35:gemini-3.1-flash-lite": {f.quote_id: f for f in flags}}
    cascade = run_cascade_simulation(evals, pred_maps, tier_r_flags, n_boot=200, seed=42)
    assert cascade["skipped"] is False and len(cascade["pairs"]) == 2
    assert any(p["policy"] == "standalone_tier2" for p in cascade["pareto_frontier_cost"])
    for pair in cascade["pairs"]:
        o_f1_pair = pair["oracle_mpn_f1"]
        for pt in pair["policies"]:
            assert o_f1_pair >= pt["blended_mpn_f1"] - 1e-12
    # Check non-domination
    frontier = extract_pareto_frontier(cascade["pareto_frontier_cost"], x_key="blended_cost_per_quote")
    assert len(frontier) == len(cascade["pareto_frontier_cost"])
    json.dumps(cascade, allow_nan=False)

    # Collapse equivalent tau ties cleanly for reporting tables
    tied = [
        {"tier1_id": "G3", "tier2_id": "G4", "policy": "confidence_only", "tau": 0.75, "escalation_rate": 0.0, "blended_cost_per_quote": 0.0, "blended_mpn_f1": 0.96},
        {"tier1_id": "G3", "tier2_id": "G4", "policy": "confidence_only", "tau": 0.90, "escalation_rate": 0.0, "blended_cost_per_quote": 0.0, "blended_mpn_f1": 0.96},
        {"tier1_id": "G3", "tier2_id": "G4", "policy": "structural_guardrail", "tau": None, "escalation_rate": 0.086, "blended_cost_per_quote": 0.003, "blended_mpn_f1": 0.972},
    ]
    collapsed = _collapse_pareto_rows(tied)
    assert len(collapsed) == 2 and collapsed[0][1] == [0.75, 0.90] and collapsed[1][1] == []
