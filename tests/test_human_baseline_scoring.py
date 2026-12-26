"""Unit tests for remote cohort pull/scoring and inter-annotator agreement."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.human_baseline.pull_and_score import (
    _normalize_participant_row,
    compute_inter_annotator_agreement,
    pull_and_score,
)
from benchmarks.human_baseline.subset import PredictionInput, build_prediction_record
from tests._human_baseline_fixtures import (
    RemoteSubmissionSpec,
    make_manifest_record,
    make_remote_sub,
)


def _write_cohort_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    manifest_records = [
        make_manifest_record("q1", "digital_pdf", po_number="PO-1"),
        make_manifest_record("q2", "email_txt", po_number="PO-2"),
    ]
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(r) for r in manifest_records) + "\n", encoding="utf-8"
    )
    export_payload = {
        "exported_at_utc": "2026-12-26T00:00:00Z",
        "participants": [
            {"participant_id": "P_good1", "quote_order": ["q1", "q2"], "consent_given": 1},
            {
                "participant_id": "P_good2",
                "quote_order_json": json.dumps(["q2", "q1"]),
                "consent_given": 1,
            },
            {"participant_id": "P_fast", "quote_order": ["q1", "q2"], "consent_given": 1},
            {"participant_id": "P_partial", "quote_order": ["q1", "q2"], "consent_given": 1},
        ],
        "submissions": [
            make_remote_sub(
                RemoteSubmissionSpec("P_good1", "q1", active_s=40.0, typed_chars=2, pasted_chars=1)
            ),
            make_remote_sub(
                RemoteSubmissionSpec("P_good1", "q2", active_s=60.0, typed_chars=6, pasted_chars=1)
            ),
            make_remote_sub(
                RemoteSubmissionSpec("P_good2", "q1", active_s=30.0, use_json_aliases=True)
            ),
            make_remote_sub(
                RemoteSubmissionSpec(
                    "P_good2",
                    "q2",
                    active_s=30.0,
                    cost_price="12.00",
                    amount="24.00",
                    use_json_aliases=True,
                )
            ),
            make_remote_sub(RemoteSubmissionSpec("P_fast", "q1", active_s=2.0)),
            make_remote_sub(RemoteSubmissionSpec("P_fast", "q2", active_s=20.0)),
            make_remote_sub(RemoteSubmissionSpec("P_partial", "q1", active_s=25.0)),
        ],
    }
    export_path = tmp_path / "export.json"
    export_path.write_text(json.dumps(export_payload), encoding="utf-8")
    return manifest_path, export_path


def _assert_cohort_metrics(summary: dict[str, Any]) -> None:
    # P_good1 mean active = 50s, P_good2 mean active = 30s -> mean=40, median=40, q1=35, q3=45
    mean_active = summary["telemetry"]["timing"]["mean_active_time_s"]
    assert mean_active["n"] == 2
    assert mean_active["mean"] == 40.0
    assert mean_active["median"] == 40.0
    assert mean_active["q1"] == 35.0
    assert mean_active["q3"] == 45.0
    assert mean_active["iqr"] == 10.0
    assert mean_active["sd"] == pytest.approx(14.1421, abs=1e-4)

    inter = summary["telemetry"]["interaction"]
    assert inter["pasted_char_ratio"]["mean"] + inter["typed_char_ratio"]["mean"] == pytest.approx(
        1.0, abs=1e-4
    )
    assert summary["telemetry"]["per_field_stats"]["Amount"]["dwell_share"]["n"] == 2
    assert summary["telemetry"]["labor_economics"]["estimated_cost_per_quote_usd"]["n"] == 2
    assert summary["evaluation"]["fields"]["Manufacturer Part Number"]["f1"]["mean"] == 1.0

    iaa = summary["inter_annotator_agreement"]
    assert iaa["pair_count"] == 2
    assert iaa["quotes_compared"] == 2
    assert iaa["mean_mpn_agreement"] == 1.0
    assert iaa["mean_qty_agreement"] == 1.0
    assert iaa["mean_amount_agreement"] == 0.5
    assert iaa["mean_all_three_agreement"] == 0.5


def test_pull_and_score_cohort_stats_agreement_and_junk_flags(tmp_path: Path) -> None:
    manifest_path, export_path = _write_cohort_fixtures(tmp_path)

    summary = pull_and_score(
        manifest_path=manifest_path,
        export_json=export_path,
        output_dir=tmp_path / "cohort_default",
        hourly_wage_usd=30.0,
        min_active_time_s=5.0,
        expected_quotes=2,
        include_junk=False,
    )

    assert (tmp_path / "cohort_default" / "cohort_summary.json").is_file()
    assert summary["total_participants"] == 4
    assert summary["junk_participants"] == 2
    assert summary["included_participants"] == 2
    assert summary["participants"]["P_fast"]["is_junk"] is True
    assert summary["participants"]["P_fast"]["junk_reasons"] == ["low_active_time"]
    assert summary["participants"]["P_partial"]["is_junk"] is True
    assert summary["participants"]["P_partial"]["junk_reasons"] == ["incomplete"]
    _assert_cohort_metrics(summary)

    included_all = pull_and_score(
        manifest_path=manifest_path,
        export_json=export_path,
        output_dir=tmp_path / "cohort_with_junk",
        hourly_wage_usd=30.0,
        min_active_time_s=5.0,
        expected_quotes=2,
        include_junk=True,
    )
    assert included_all["included_participants"] == 4


def test_pull_and_score_non_finite_and_empty_included_cohort(tmp_path: Path) -> None:
    manifest_records = [make_manifest_record("q1", "digital_pdf", po_number="PO-1")]
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(json.dumps(manifest_records[0]) + "\n", encoding="utf-8")

    export_payload = {
        "participants": [{"participant_id": "P_junk", "quote_order": ["q1"], "consent_given": 1}],
        "submissions": [
            make_remote_sub(
                RemoteSubmissionSpec(
                    "P_junk",
                    "q1",
                    active_s=1.0,
                    qty="inf",
                    cost_price="10.50",
                    amount="-inf",
                    shipping="nan",
                )
            )
        ],
    }
    export_path = tmp_path / "export_nf.json"
    export_path.write_text(json.dumps(export_payload), encoding="utf-8")

    empty_summary = pull_and_score(
        manifest_path=manifest_path,
        export_json=export_path,
        output_dir=tmp_path / "cohort_empty",
        expected_quotes=1,
        min_active_time_s=5.0,
        include_junk=False,
    )
    assert empty_summary["included_participants"] == 0
    assert empty_summary["evaluation"]["pr_hallucination_rate"]["n"] == 0
    assert empty_summary["evaluation"]["pr_hallucination_rate"]["mean"] is None
    assert empty_summary["telemetry"]["timing"]["mean_active_time_s"]["n"] == 0
    assert empty_summary["inter_annotator_agreement"]["pair_count"] == 0

    junk_included = pull_and_score(
        manifest_path=manifest_path,
        export_json=export_path,
        output_dir=tmp_path / "cohort_nf_junk",
        expected_quotes=1,
        min_active_time_s=5.0,
        include_junk=True,
    )
    assert junk_included["included_participants"] == 1
    assert junk_included["evaluation"]["hybrid_ablation"]["raw_schema_pass_rate"]["mean"] == 0.0


def test_compute_inter_annotator_agreement_handles_none_hybrid_rows() -> None:
    manifest_by_id = {"q1": make_manifest_record("q1", "digital_pdf", po_number="PO-1")}
    valid_pred = build_prediction_record(
        PredictionInput(
            quote_id="q1",
            po_number="PO-1",
            shipping_cost="15.00",
            items=[
                {
                    "Line Item": "1",
                    "Manufacturer Part Number": "MPN-100",
                    "Item Description": "Steel Bracket",
                    "Qty": "2",
                    "Cost Price": "10.50",
                    "Amount": "21.00",
                }
            ],
            active_time_s=10.0,
            wall_time_s=10.0,
            participant_id="P1",
        )
    )
    bad_pred_a = build_prediction_record(
        PredictionInput(
            quote_id="q1",
            po_number="PO-1",
            shipping_cost="0",
            items=[{"Line Item": "1", "Qty": "nonfinite:inf"}],
            active_time_s=10.0,
            wall_time_s=10.0,
            participant_id="P2",
        )
    )
    bad_pred_b = build_prediction_record(
        PredictionInput(
            quote_id="q1",
            po_number="PO-1",
            shipping_cost="0",
            items=[],
            active_time_s=10.0,
            wall_time_s=10.0,
            participant_id="P3",
        )
    )

    iaa_mixed = compute_inter_annotator_agreement(
        {"P1": [valid_pred], "P2": [bad_pred_a], "P3": [bad_pred_b]},
        manifest_by_id,
    )
    assert iaa_mixed["pair_count"] == 3
    assert iaa_mixed["mean_mpn_agreement"] == 0.0
    assert iaa_mixed["mean_all_three_agreement"] == 0.0


def test_normalize_participant_row_coerces_falsy_metadata_to_empty_string() -> None:
    normalized = _normalize_participant_row(
        {
            "participant_id": None,
            "cohort_code": False,
            "experience_level": 0,
            "input_setup": [],
            "device_class": {},
            "created_at_utc": 0,
        }
    )
    assert normalized["participant_id"] == ""
    assert normalized["cohort_code"] == ""
    assert normalized["experience_level"] == ""
    assert normalized["input_setup"] == ""
    assert normalized["device_class"] == ""
    assert normalized["created_at_utc"] == ""
