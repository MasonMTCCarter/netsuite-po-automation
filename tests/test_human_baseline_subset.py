"""Unit tests for subset selection, blinding, parsing, and prediction building."""

from __future__ import annotations

from collections import Counter

from benchmarks.human_baseline import order_subset_for_participant as exported_order_fn
from benchmarks.human_baseline.subset import (
    ARCHETYPE_ORDER,
    PredictionInput,
    aggregate_telemetry,
    blind_quote_metadata,
    build_prediction_record,
    order_subset_for_participant,
    parse_numeric_or_raw,
    select_stratified_subset,
)
from tests._human_baseline_fixtures import make_manifest_record


def test_select_stratified_subset_is_deterministic_and_balanced() -> None:
    manifest = [
        make_manifest_record(f"q_{arch}_{idx}", arch)
        for arch in ARCHETYPE_ORDER
        for idx in range(4)
    ]

    sub1 = select_stratified_subset(manifest, n_per_archetype=2, seed=2027)
    sub2 = select_stratified_subset(list(reversed(manifest)), n_per_archetype=2, seed=2027)

    assert [r["quote_id"] for r in sub1] == [r["quote_id"] for r in sub2]
    assert len(sub1) == 10
    counts = Counter(r["archetype"] for r in sub1)
    assert all(counts[arch] == 2 for arch in ARCHETYPE_ORDER)


def test_blind_quote_metadata_strips_ground_truth_and_hints() -> None:
    rec = make_manifest_record("q_01", "digital_pdf", po_number="PO-2027")
    blind = blind_quote_metadata(rec, index=1, total=10)

    assert blind["quote_id"] == "q_01"
    assert blind["po_number"] == "PO-2027"
    assert blind["file_ext"] == ".txt"
    for forbidden in (
        "ground_truth",
        "edge_cases",
        "vendor_name",
        "freight_tax_labels",
        "split_shipment_mpns",
    ):
        assert forbidden not in blind


def test_parse_numeric_or_raw_preserves_human_formatting_typos() -> None:
    assert parse_numeric_or_raw("12.50") == 12.5
    assert parse_numeric_or_raw(".39") == 0.39
    assert parse_numeric_or_raw("-.39") == -0.39
    assert parse_numeric_or_raw("5", prefer_int=True) == 5
    assert parse_numeric_or_raw("$12.50") == "$12.50"
    assert parse_numeric_or_raw("=2*5") == "=2*5"
    assert parse_numeric_or_raw("") == ""


def test_build_prediction_record_and_empty_aggregate() -> None:
    pred = build_prediction_record(
        PredictionInput(
            quote_id="q_1",
            po_number="PO-555",
            shipping_cost="",
            items=[
                {
                    "Line Item": "1",
                    "Manufacturer Part Number": "ABC",
                    "Qty": "3",
                    "Cost Price": "4.00",
                    "Amount": "12.00",
                }
            ],
            active_time_s=33.5,
            wall_time_s=35.0,
            participant_id="P1",
        )
    )
    assert pred["latency_s"] == 33.5
    assert pred["raw_output"]["shipping_cost"] is None
    assert pred["raw_output"]["items"][0]["PO"] == "PO-555"

    agg = aggregate_telemetry([], hourly_wage_usd=28.0)
    assert agg["overall"]["quotes_completed"] == 0


def test_order_subset_for_participant_deterministic_and_distinct() -> None:
    manifest = [
        make_manifest_record(f"q_{arch}_{idx}", arch)
        for arch in ARCHETYPE_ORDER
        for idx in range(4)
    ]
    subset = select_stratified_subset(manifest, n_per_archetype=2, seed=2027)
    base_ids = [r["quote_id"] for r in subset]

    order_a1 = [r["quote_id"] for r in exported_order_fn(subset, "participant-alpha", seed=2027)]
    order_a2 = [
        r["quote_id"] for r in order_subset_for_participant(subset, "participant-alpha", seed=2027)
    ]
    order_b = [
        r["quote_id"] for r in order_subset_for_participant(subset, "participant-beta", seed=2027)
    ]

    assert order_a1 == order_a2
    assert order_a1 != order_b
    assert set(order_a1) == set(base_ids)
    assert set(order_b) == set(base_ids)
    assert len(order_a1) == 10
