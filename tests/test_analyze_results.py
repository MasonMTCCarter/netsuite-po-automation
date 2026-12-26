"""Unit and end-to-end fixture tests for benchmarks/analyze_results.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from benchmarks.analysis.loader import audit_train_test_leakage, load_deduplicated_predictions
from benchmarks.analysis.metrics import evaluate_contender
from benchmarks.analysis.registry import ContenderSpec
from benchmarks.analysis.stats import (
    bootstrap_mpn_f1_ci,
    compute_ece,
    compute_error_detection_auroc,
    compute_tara3,
    exact_mcnemar,
    mcnemar_pair_counts,
    paired_bootstrap_mpn_f1,
    paired_permutation_test,
    wilson_ci,
)
from benchmarks.analyze_results import main as analyze_main
from benchmarks.evaluate import evaluate_predictions


def _make_item(
    line: str = "1",
    mpn: str = "ABC-100",
    qty: float = 2.0,
    price: float = 10.0,
    pr: str = "",
    conf: float = 0.95,
    desc: str = "Widget",
) -> dict[str, Any]:
    return {
        "Line Item": line,
        "Customer/Project": "",
        "Custom WBS Task": "",
        "PO": "PO-1",
        "PR #": pr,
        "Manufacturer Part Number": mpn,
        "Item Description": desc,
        "Qty": qty,
        "Cost Price": price,
        "Amount": round(qty * price, 2),
        "Confidence Score": conf,
    }


def _make_manifest_rec(
    quote_id: str,
    archetype: str = "digital_pdf",
    vendor: str = "Vendor A",
    po_number: str = "PO-1",
    mpn: str = "ABC-100",
    pr: str = "",
    blank_pr: bool = True,
    freight: bool = False,
    split: bool = False,
    shipping_cost: float | None = None,
) -> dict[str, Any]:
    return {
        "quote_id": quote_id,
        "archetype": archetype,
        "vendor_name": vendor,
        "po_number": po_number,
        "edge_cases": {
            "blank_pr": blank_pr,
            "has_freight_tax": freight,
            "has_split_shipment": split,
        },
        "freight_tax_labels": ["Freight"] if freight else [],
        "split_shipment_mpns": [mpn] if split else [],
        "ground_truth": {
            "shipping_cost": shipping_cost,
            "items": [_make_item(mpn=mpn, pr=pr, conf=1.0)],
        },
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def test_leakage_audit_clean_and_overlap() -> None:
    train = [_make_manifest_rec("tr_1", vendor="Alpha", po_number="PO-1", mpn="M-1", pr="PR-1", blank_pr=False)]
    test_clean = [_make_manifest_rec("te_1", vendor="Beta", po_number="PO-2", mpn="M-2", pr="PR-2", blank_pr=False)]
    res_clean = audit_train_test_leakage(train, test_clean)
    assert res_clean["passed"] is True
    assert all(info["overlap_count"] == 0 for info in res_clean["keys"].values())

    test_dirty = [_make_manifest_rec("tr_1", vendor="Alpha", po_number="PO-2", mpn="M-1", pr="", blank_pr=True)]
    res_dirty = audit_train_test_leakage(train, test_dirty)
    assert res_dirty["passed"] is False
    assert res_dirty["keys"]["quote_id"]["overlap_count"] == 1
    assert res_dirty["keys"]["vendor_name"]["overlap_count"] == 1
    assert res_dirty["keys"]["mpn"]["overlap_count"] == 1
    assert res_dirty["keys"]["po_number"]["overlap_count"] == 0
    assert res_dirty["keys"]["pr_number"]["overlap_count"] == 0


def test_load_deduplicated_predictions_prefers_last_valid_and_counts_truncation(tmp_path: Path) -> None:
    p = tmp_path / "preds.jsonl"
    good_old = {"quote_id": "q1", "raw_output": {"shipping_cost": None, "items": [_make_item(mpn="OLD")]}}
    good_new = {"quote_id": "q1", "raw_output": {"shipping_cost": None, "items": [_make_item(mpn="NEW")]}}
    err_after = {"quote_id": "q1", "error": "timeout", "raw_output": None}
    truncated = {
        "quote_id": "q2",
        "finish_reason": "length",
        "raw_output": '{"items": [',
    }
    cap_trunc = {
        "quote_id": "q3",
        "usage": {"completion_tokens": 2500},
        "raw_output": '{"items": [',
    }
    api_err = {"quote_id": "q4", "error": "rate_limit", "raw_output": None}
    str_err = {"quote_id": "q6", "raw_output": "ERROR: ReadTimeout: timed out"}
    _write_jsonl(p, [good_old, good_new, err_after, truncated, cap_trunc, api_err, str_err])

    res = load_deduplicated_predictions(p, ["q1", "q2", "q3", "q4", "q5", "q6"], max_tokens=2500)
    assert res.raw_row_count == 7
    assert res.duplicate_rows == 2
    assert res.pred_by_id["q1"]["raw_output"]["items"][0]["Manufacturer Part Number"] == "NEW"
    assert res.executed_ok == 3
    assert res.error_rows == 2
    assert res.invalid_json_rows == 2
    assert res.missing_quotes == 1
    assert res.truncated_rows == 2

    manifest = [_make_manifest_rec("q1"), _make_manifest_rec("q6")]
    spec = ContenderSpec("T", "T", "tier3_frontier", "tier_r_35", "native_pdf", None, str(p))
    ev = evaluate_contender(spec, manifest, res)
    by_qid = {qs.quote_id: qs for qs in ev.quote_scores}
    assert by_qid["q6"].error_flag is True
    assert by_qid["q6"].executed_ok is False
    assert by_qid["q6"].invalid_json is False
    assert ev.executed_only is not None
    assert ev.executed_only["total_quotes"] == 1


def test_exact_mcnemar_values() -> None:
    assert exact_mcnemar(0, 0)["p_value"] == 1.0
    assert exact_mcnemar(5, 5)["p_value"] == 1.0
    # 2 * (1 / 2^6) = 0.03125
    assert math.isclose(exact_mcnemar(6, 0)["p_value"], 0.03125, abs_tol=1e-6)
    # Large n path uses lgamma without overflow
    large = exact_mcnemar(500, 500)
    assert large["n_discordant"] == 1000
    assert large["p_value"] == 1.0


def test_wilson_ci_bounds() -> None:
    empty = wilson_ci(0, 0)
    assert empty["rate"] == 0.0 and empty["high"] == 0.0

    zero_hits = wilson_ci(0, 35)
    assert zero_hits["low"] == 0.0
    assert 0.09 < zero_hits["high"] < 0.11

    all_hits = wilson_ci(35, 35)
    assert all_hits["high"] == 1.0
    assert 0.89 < all_hits["low"] < 0.91


def test_bootstrap_and_permutation_reproducibility(tmp_path: Path) -> None:
    manifest = [_make_manifest_rec(f"q{i}", mpn=f"M-{i}") for i in range(10)]
    preds_a = [
        {"quote_id": f"q{i}", "raw_output": {"shipping_cost": None, "items": [_make_item(mpn=f"M-{i}")]}}
        for i in range(10)
    ]
    preds_b = [
        {
            "quote_id": f"q{i}",
            "raw_output": {
                "shipping_cost": None,
                "items": [_make_item(mpn=f"M-{i}" if i < 3 else "WRONG")],
            },
        }
        for i in range(10)
    ]
    pa, pb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write_jsonl(pa, preds_a)
    _write_jsonl(pb, preds_b)
    spec_a = ContenderSpec("A", "A", "tier2_azure", "tier_r_35", "cloud_ocr_md", 4096, str(pa))
    spec_b = ContenderSpec("B", "B", "tier2_azure", "tier_r_35", "cloud_ocr_md", 4096, str(pb))
    ids = [m["quote_id"] for m in manifest]
    ev_a = evaluate_contender(spec_a, manifest, load_deduplicated_predictions(pa, ids))
    ev_b = evaluate_contender(spec_b, manifest, load_deduplicated_predictions(pb, ids))

    ci1 = bootstrap_mpn_f1_ci(ev_b.quote_scores, n_boot=500, seed=2027)
    ci2 = bootstrap_mpn_f1_ci(ev_b.quote_scores, n_boot=500, seed=2027)
    assert ci1 == ci2
    assert ci1["low"] <= ci1["point"] <= ci1["high"]

    pair1 = paired_bootstrap_mpn_f1(ev_a.quote_scores, ev_b.quote_scores, n_boot=500, seed=2027)
    pair2 = paired_bootstrap_mpn_f1(ev_a.quote_scores, ev_b.quote_scores, n_boot=500, seed=2027)
    assert pair1 == pair2
    assert pair1["delta"] == 0.7
    assert pair1["p_value"] < 0.05

    b_cnt, c_cnt = mcnemar_pair_counts(ev_a.quote_scores, ev_b.quote_scores)
    assert (b_cnt, c_cnt) == (7, 0)

    perm = paired_permutation_test(
        [s.mpn_f1 for s in ev_a.quote_scores],
        [s.mpn_f1 for s in ev_b.quote_scores],
        n_perm=500,
        seed=2027,
    )
    assert perm["mean_diff"] == 0.7
    assert perm["p_value"] < 0.05


def test_ece_and_auroc_edge_cases() -> None:
    assert compute_ece([])["ece"] is None
    assert compute_error_detection_auroc([]) is None

    all_correct = [(0.9, True), (0.8, True)]
    assert compute_error_detection_auroc(all_correct) is None
    assert compute_ece(all_correct)["ece"] == 0.15

    const_conf = [(0.9, True), (0.9, False), (0.9, True), (0.9, False)]
    assert compute_error_detection_auroc(const_conf) == 0.5

    perfect_sep = [(0.2, False), (0.3, False), (0.9, True), (0.95, True)]
    assert compute_error_detection_auroc(perfect_sep) == 1.0


def test_two_way_pr_abstention_and_parity_with_evaluate_py(tmp_path: Path) -> None:
    manifest = [
        _make_manifest_rec("q_blank", pr="", blank_pr=True),
        _make_manifest_rec("q_req_1", pr="PR-100", blank_pr=False),
        _make_manifest_rec("q_req_2", pr="PR-200", blank_pr=False),
    ]
    preds = [
        {"quote_id": "q_blank", "raw_output": {"shipping_cost": None, "items": [_make_item(pr="HALLUC")]}},
        {"quote_id": "q_req_1", "raw_output": {"shipping_cost": None, "items": [_make_item(pr="")]}},
        {"quote_id": "q_req_2", "raw_output": {"shipping_cost": None, "items": [_make_item(pr="PR-200")]}},
    ]
    p = tmp_path / "preds.jsonl"
    _write_jsonl(p, preds)
    ids = [m["quote_id"] for m in manifest]
    spec = ContenderSpec("X", "X", "tier2_azure", "tier_r_35", "cloud_ocr_md", 4096, str(p))
    ev = evaluate_contender(spec, manifest, load_deduplicated_predictions(p, ids))
    ref = evaluate_predictions(manifest, preds)
    assert ev.overall == ref["overall"]
    assert ev.two_way_pr == {
        "n4_blank_pr_quotes": 1,
        "n4_hallucination_quotes": 1,
        "n4_hallucination_rate": 1.0,
        "n3_gt_nonempty_items": 2,
        "n3_false_abstention_items": 1,
        "n3_false_abstention_rate": 0.5,
    }


def test_tara3_determinism(tmp_path: Path) -> None:
    manifest = [
        _make_manifest_rec("q1", archetype="digital_pdf", mpn="A"),
        _make_manifest_rec("q2", archetype="scanned_pdf", mpn="B"),
    ]
    p1 = tmp_path / "p1.jsonl"
    p2 = tmp_path / "p2.jsonl"
    p3 = tmp_path / "p3.jsonl"
    _write_jsonl(
        p1,
        [
            {"quote_id": "q1", "raw_output": {"shipping_cost": None, "items": [_make_item(mpn="A")]}},
            {"quote_id": "q2", "raw_output": {"shipping_cost": None, "items": [_make_item(mpn="B")]}},
        ],
    )
    _write_jsonl(
        p2,
        [
            {"quote_id": "q1", "raw_output": {"shipping_cost": None, "items": [_make_item(mpn="A")]}},
            {"quote_id": "q2", "raw_output": {"shipping_cost": None, "items": [_make_item(mpn="WRONG")]}},
        ],
    )
    _write_jsonl(
        p3,
        [
            {"quote_id": "q1", "raw_output": {"shipping_cost": None, "items": [_make_item(mpn="A")]}},
            {"quote_id": "q2", "raw_output": {"shipping_cost": None, "items": [_make_item(mpn="B")]}},
        ],
    )
    ids = ["q1", "q2"]
    spec = ContenderSpec("F2", "F2", "tier2_azure", "tier_r_35", "cloud_ocr_md", 6144, "x")
    passes = [
        evaluate_contender(spec, manifest, load_deduplicated_predictions(p, ids)).quote_scores
        for p in (p1, p2, p3)
    ]
    tara = compute_tara3(passes)
    assert tara["tara3_rate"] == 0.5
    assert tara["all_identical_quotes"] == 1
    assert tara["mpn_f1_spread"] == 0.5
    assert tara["scanned_mpn_f1_spread"] == 1.0
    assert tara["non_identical_archetypes"] == {"scanned_pdf": 1}


def test_end_to_end_cli_no_figures_on_fixture(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    out = tmp_path / "out"
    train = [_make_manifest_rec("tr_1", vendor="V1", po_number="PO-T1", mpn="TM-1")]
    test_500 = [_make_manifest_rec("te_1", vendor="V2", po_number="PO-S1", mpn="SM-1")]
    real_35 = [
        _make_manifest_rec("r_1", archetype="scanned_pdf", vendor="V3", po_number="PO-R1", mpn="RM-1"),
        _make_manifest_rec("r_2", archetype="multipage_pdf", vendor="V4", po_number="PO-R2", mpn="RM-2"),
    ]
    _write_jsonl(repo / "benchmarks/data/train/manifest.jsonl", train)
    _write_jsonl(repo / "benchmarks/data/test/manifest.jsonl", test_500)
    (repo / "benchmarks/data/variance_subset_ids.json").write_text(json.dumps(["te_1"]), encoding="utf-8")
    _write_jsonl(repo / "benchmarks/data/real_world/manifest.jsonl", real_35)

    _write_jsonl(
        repo / "benchmarks/runs/real_world/azure/contender_azure_gpt_4_1_mini_predictions.jsonl",
        [
            {"quote_id": "r_1", "latency_s": 1.2, "raw_output": {"shipping_cost": None, "items": [_make_item(mpn="RM-1")]}},
            {"quote_id": "r_2", "latency_s": 2.4, "raw_output": {"shipping_cost": None, "items": [_make_item(mpn="RM-2")]}},
        ],
    )
    _write_jsonl(
        repo / "benchmarks/runs/real_world/azure/contender_azure_gpt_4_1_mini_vision_predictions.jsonl",
        [
            {"quote_id": "r_1", "latency_s": 3.1, "raw_output": {"shipping_cost": None, "items": [_make_item(mpn="BAD")]}},
            {"quote_id": "r_2", "latency_s": 3.5, "raw_output": {"shipping_cost": None, "items": [_make_item(mpn="RM-2")]}},
        ],
    )

    analyze_main(
        [
            "--repo-root",
            str(repo),
            "--output-dir",
            str(out),
            "--bootstrap-samples",
            "200",
            "--seed",
            "2027",
            "--no-figures",
        ]
    )

    summary = json.loads((out / "audit_summary.json").read_text(encoding="utf-8"))
    assert summary["leakage_audit"]["passed"] is True
    assert len(summary["contenders"]) == 2
    assert len(summary["warnings"]) > 0
    assert (out / "symposium_tables.md").read_text(encoding="utf-8").startswith("# KU Spring 2027")
    assert (out / "spot_check_samples.md").read_text(encoding="utf-8").startswith("# Manual Spot-Check")
    assert not list(out.glob("*.png"))
