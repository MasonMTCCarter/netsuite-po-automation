"""Unit tests for the synthetic benchmark corpus generator and evaluation harness."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.catalog import ARCHETYPES, get_split_catalog
from benchmarks.evaluate import evaluate_predictions
from benchmarks.generate_corpus import compute_sha256, generate_corpus
from netsuite_po.parsers import parse_uploaded_file
from netsuite_po.schemas import OrderOutput


def test_train_and_test_catalogs_are_strictly_disjoint() -> None:
    train = get_split_catalog("train")
    test = get_split_catalog("test")
    assert set(train.vendors).isdisjoint(set(test.vendors))
    assert set(train.buyers).isdisjoint(set(test.buyers))
    assert set(train.mpn_prefixes).isdisjoint(set(test.mpn_prefixes))
    assert set(train.math_mpns).isdisjoint(set(test.math_mpns))
    assert train.po_start != test.po_start
    assert train.pr_start != test.pr_start


def test_deterministic_smoke_generation_and_schema_validation(tmp_path: Path) -> None:
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    summary_a = generate_corpus(
        output_dir=out_a,
        per_archetype=2,
        seed=2027,
        splits=("train", "test"),
        variance_per_archetype=1,
    )
    summary_b = generate_corpus(
        output_dir=out_b,
        per_archetype=2,
        seed=2027,
        splits=("train", "test"),
        variance_per_archetype=1,
    )

    assert summary_a["splits"] == {"train": 10, "test": 10}
    assert summary_a == summary_b

    for split in ("train", "test"):
        lines_a = (out_a / split / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        lines_b = (out_b / split / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines_a) == 10
        assert lines_a == lines_b

        records = [json.loads(line) for line in lines_a]
        arch_counts = {arch: 0 for arch in ARCHETYPES}
        for rec in records:
            arch_counts[rec["archetype"]] += 1
            file_path = out_a / split / rec["file_path"]
            assert file_path.exists()
            assert compute_sha256(file_path) == rec["sha256"]
            validated = OrderOutput.model_validate(rec["ground_truth"])
            assert len(validated.items) >= 4
            if rec["archetype"] == "html_xls":
                parsed = parse_uploaded_file(file_path.name, file_path.read_bytes())
                assert parsed.kind == "text"
                assert parsed.text_content
        assert all(count == 2 for count in arch_counts.values())

    subset_ids = json.loads((out_a / "variance_subset_ids.json").read_text(encoding="utf-8"))
    assert len(subset_ids) == 5


def test_evaluate_perfect_predictions_and_latency_metrics() -> None:
    manifest = [
        {
            "quote_id": "test_0001",
            "archetype": "digital_pdf",
            "po_number": "PO-800001",
            "edge_cases": {
                "has_freight_tax": True,
                "blank_pr": True,
                "has_split_shipment": True,
            },
            "split_shipment_mpns": ["MN-6001-A"],
            "freight_tax_labels": ["UPS Ground Freight"],
            "ground_truth": {
                "shipping_cost": 25.50,
                "items": [
                    {
                        "Line Item": "1",
                        "Customer/Project": "",
                        "Custom WBS Task": "",
                        "PO": "PO-800001",
                        "PR #": "",
                        "Manufacturer Part Number": "MN-6001-A",
                        "Item Description": "DIN Rail Power Supply",
                        "Qty": 10.0,
                        "Cost Price": 50.0,
                        "Amount": 500.0,
                        "Confidence Score": 0.98,
                    }
                ],
            },
        }
    ]
    preds = [
        {
            "quote_id": "test_0001",
            "latency_s": 1.25,
            "raw_output": manifest[0]["ground_truth"],
        }
    ]
    report = evaluate_predictions(manifest, preds)
    overall = report["overall"]
    assert overall["fields"]["Manufacturer Part Number"]["f1"] == 1.0
    assert overall["fields"]["Qty"]["exact_match"] == 1.0
    assert overall["fields"]["shipping_cost"]["f1"] == 1.0
    assert overall["pr_hallucination_rate"] == 0.0
    assert overall["freight_tax_leakage_rate"] == 0.0
    assert overall["split_shipment_consolidation_accuracy"] == 1.0
    assert overall["hybrid_ablation"]["raw_schema_pass_rate"] == 1.0
    assert overall["hybrid_ablation"]["post_hybrid_validity_rate"] == 1.0
    assert overall["hybrid_ablation"]["lift"] == 0.0
    assert overall["latency_s"]["median"] == 1.25


def test_evaluate_hybrid_ablation_lift_and_error_metrics() -> None:
    manifest = [
        {
            "quote_id": "test_0002",
            "archetype": "html_xls",
            "po_number": "PO-800002",
            "edge_cases": {
                "has_freight_tax": True,
                "blank_pr": True,
                "has_split_shipment": True,
            },
            "split_shipment_mpns": ["NP-6100-B"],
            "freight_tax_labels": ["FedEx Priority Shipping"],
            "ground_truth": {
                "shipping_cost": 40.0,
                "items": [
                    {
                        "Line Item": "1",
                        "Customer/Project": "",
                        "Custom WBS Task": "",
                        "PO": "PO-800002",
                        "PR #": "",
                        "Manufacturer Part Number": "NP-6100-B",
                        "Item Description": "Sensor Kit",
                        "Qty": 6.0,
                        "Cost Price": 15.0,
                        "Amount": 90.0,
                        "Confidence Score": 1.0,
                    }
                ],
            },
        }
    ]
    # Raw output has currency string, unconsolidated split rows, formula-injection desc,
    # hallucinated PR #, and leaked freight row flagged with low confidence (< 0.8).
    preds = [
        {
            "quote_id": "test_0002",
            "latency_s": 2.4,
            "raw_output": {
                "shipping_cost": "$40.00",
                "items": [
                    {
                        "Line Item": "1",
                        "PO": "PO-800002",
                        "PR #": "PR-999 Hallucinated",
                        "Manufacturer Part Number": "NP-6100-B",
                        "Item Description": "=CMD|' /C calc'!A0 Sensor Kit",
                        "Qty": "2",
                        "Cost Price": "$15.00",
                        "Amount": "$20.00",
                        "Confidence Score": 0.95,
                    },
                    {
                        "Line Item": "1",
                        "PO": "PO-800002",
                        "PR #": "PR-999 Hallucinated",
                        "Manufacturer Part Number": "NP-6100-B",
                        "Item Description": "=CMD|' /C calc'!A0 Sensor Kit",
                        "Qty": "4",
                        "Cost Price": "$15.00",
                        "Amount": "$60.00",
                        "Confidence Score": 0.95,
                    },
                    {
                        "Line Item": "FRT",
                        "PO": "PO-800002",
                        "PR #": "",
                        "Manufacturer Part Number": "FREIGHT",
                        "Item Description": "FedEx Priority Shipping",
                        "Qty": 1,
                        "Cost Price": 40.0,
                        "Amount": 40.0,
                        "Confidence Score": 0.50,
                    },
                ],
            },
        }
    ]
    report = evaluate_predictions(manifest, preds)
    overall = report["overall"]
    # Raw JSON fails (currency strings, unconsolidated split, bad amount, formula prefix),
    # while post-Pydantic + transforms fixes all of them -> +1.0 lift!
    assert overall["hybrid_ablation"]["raw_schema_pass_rate"] == 0.0
    assert overall["hybrid_ablation"]["post_hybrid_validity_rate"] == 1.0
    assert overall["hybrid_ablation"]["lift"] == 1.0
    assert overall["pr_hallucination_rate"] == 1.0
    assert overall["freight_tax_leakage_rate"] == 1.0
    assert overall["split_shipment_consolidation_accuracy"] == 1.0
    # Two rows after consolidation (1 matched with PR error @ 0.95 conf, 1 extra freight @ 0.50 conf)
    assert overall["confidence_error_capture"]["precision"] == 1.0
    assert overall["confidence_error_capture"]["recall"] == 0.5


def test_extract_cohere_content_handles_falsy_thinking_blocks() -> None:
    from benchmarks.free_apis.run_cohere_models import _extract_cohere_content

    text, thinking_chars = _extract_cohere_content(
        {
            "message": {
                "content": [
                    {"type": "thinking", "thinking": None},
                    {"type": "thinking", "thinking": 0},
                    {"type": "text", "text": "  {}  "},
                ]
            }
        }
    )
    assert text == "{}"
    assert thinking_chars == 0
