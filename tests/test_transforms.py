"""Tests for pure DataFrame transformations, consolidation, combo splits, quick edits, and sanitization."""

from __future__ import annotations

import re

import pandas as pd
import pytest

from netsuite_po.schemas import ComboSplitRule, QuickEditCommand
from netsuite_po.transforms import (
    apply_project_mappings,
    apply_quick_edit,
    build_pr_regex,
    consolidate_split_items,
    find_unmapped_pr_rows,
    process_order_dataframe,
    recalculate_amounts,
    sanitize_dataframe,
    sanitize_filename_prefix,
    split_combo_pr_rows,
)


# ---------------------------------------------------------------------------
# Consolidation & Ordering (Consolidate FIRST, Combo Split SECOND)
# ---------------------------------------------------------------------------
def test_consolidate_before_split_merges_split_shipments_of_combo_pr():
    """Two odd-qty split shipments (1 + 1 = 2) of a combo PR must merge before splitting into 1 + 1."""
    df = pd.DataFrame(
        [
            {
                "Line Item": "1",
                "Customer/Project": "",
                "Custom WBS Task": "",
                "PO": "PO100",
                "PR #": "Job 100-1/2",
                "Manufacturer Part Number": "MPN-X",
                "Item Description": "Widget",
                "Qty": 1.0,
                "Cost Price": 25.0,
                "Amount": 25.0,
                "Confidence Score": 0.95,
            },
            {
                "Line Item": "1",
                "Customer/Project": "",
                "Custom WBS Task": "",
                "PO": "PO100",
                "PR #": "Job 100-1/2",
                "Manufacturer Part Number": "MPN-X",
                "Item Description": "Widget",
                "Qty": 1.0,
                "Cost Price": 25.0,
                "Amount": 25.0,
                "Confidence Score": 0.90,
            },
        ]
    )
    rules = [ComboSplitRule(patterns=["100-1/2"], targets=["100-1", "100-2"])]
    mappings = {
        "100-1": {"Customer/Project": "Acme : A", "Custom WBS Task": "100-1 Fab"},
        "100-2": {"Customer/Project": "Acme : B", "Custom WBS Task": "100-2 Install"},
    }

    out_df, has_indivisible = process_order_dataframe(df, mappings=mappings, combo_rules=rules)

    assert has_indivisible is False
    assert len(out_df) == 2
    assert out_df["Line Item"].tolist() == ["1A", "1B"]
    assert out_df["PR #"].tolist() == ["Job 100-1", "Job 100-2"]
    assert out_df["Qty"].tolist() == [1.0, 1.0]
    assert out_df["Amount"].tolist() == [25.0, 25.0]
    assert out_df["Customer/Project"].tolist() == ["Acme : A", "Acme : B"]
    assert out_df["Custom WBS Task"].tolist() == ["100-1 Fab", "100-2 Install"]


def _consolidate_row(
    line_item: str,
    mpn: str,
    pr: str,
    qty: float,
    cost: float,
) -> dict[str, object]:
    return {
        "Line Item": line_item,
        "Manufacturer Part Number": mpn,
        "PR #": pr,
        "Qty": qty,
        "Cost Price": cost,
        "Amount": qty * cost,
    }


def test_consolidate_does_not_merge_blank_keys_or_mismatched_price_or_pr():
    df = pd.DataFrame(
        [
            # Blank Line Item -> must NOT merge
            _consolidate_row("", "MPN-1", "100-1", 2.0, 10.0),
            _consolidate_row("", "MPN-1", "100-1", 3.0, 10.0),
            # Blank MPN -> must NOT merge
            _consolidate_row("2", "", "100-1", 1.0, 5.0),
            _consolidate_row("2", "", "100-1", 1.0, 5.0),
            # Different Cost Price -> must NOT merge
            _consolidate_row("3", "MPN-3", "100-1", 1.0, 10.0),
            _consolidate_row("3", "MPN-3", "100-1", 1.0, 12.0),
            # Different PR # -> must NOT merge
            _consolidate_row("4", "MPN-4", "100-1", 2.0, 8.0),
            _consolidate_row("4", "MPN-4", "200-2", 2.0, 8.0),
            # Matching Line Item, MPN, Cost Price, and PR # -> MUST merge
            _consolidate_row("5", "MPN-5", "100-1", 2.0, 7.5),
            _consolidate_row("5", "MPN-5", "100-1", 3.0, 7.5),
        ]
    )

    out = consolidate_split_items(df)
    assert len(out) == 9
    merged = out[out["Line Item"] == "5"].iloc[0]
    assert merged["Qty"] == 5.0
    assert merged["Amount"] == 37.5


# ---------------------------------------------------------------------------
# Dynamic Combo Splits (Even & Odd Qty)
# ---------------------------------------------------------------------------
def test_split_combo_pr_rows_splits_even_and_flags_odd_quantities():
    rules = [ComboSplitRule(patterns=["100-1/2"], targets=["100-1", "100-2"])]
    df = pd.DataFrame(
        [
            {
                "Line Item": "1",
                "Customer/Project": "",
                "Custom WBS Task": "",
                "PR #": "Job 100-1/2",
                "Qty": 4.0,
                "Cost Price": 10.5,
                "Amount": 42.0,
                "Confidence Score": 0.95,
            },
            {
                "Line Item": "2",
                "Customer/Project": "",
                "Custom WBS Task": "",
                "PR #": "Job 100-1/2",
                "Qty": 3.0,
                "Cost Price": 10.0,
                "Amount": 30.0,
                "Confidence Score": 0.9,
            },
        ]
    )

    out_df, has_indivisible = split_combo_pr_rows(df, combo_rules=rules)

    assert has_indivisible is True
    assert out_df is not None
    assert len(out_df) == 3
    assert out_df.iloc[0]["Line Item"] == "1A"
    assert out_df.iloc[0]["Qty"] == 2
    assert out_df.iloc[0]["Amount"] == 21.0
    assert out_df.iloc[1]["Line Item"] == "1B"
    assert out_df.iloc[1]["Qty"] == 2
    assert out_df.iloc[1]["Amount"] == 21.0
    assert out_df.iloc[2]["Confidence Score"] == 0.0
    assert out_df.iloc[2]["Customer/Project"] == "⚠️ MANUAL SPLIT REQ"
    assert out_df.iloc[2]["Custom WBS Task"] == "⚠️ MANUAL SPLIT REQ"


# ---------------------------------------------------------------------------
# Manual-Edit Amount Recalculation & Non-Mutating PR Mappings
# ---------------------------------------------------------------------------
def test_recalculate_amounts_after_manual_edits():
    df = pd.DataFrame(
        [
            {"Line Item": "1", "Qty": 3, "Cost Price": 19.995, "Amount": 10.0},
            {"Line Item": "2", "Qty": "4", "Cost Price": "2.50", "Amount": 0.0},
        ]
    )
    original_amounts = df["Amount"].tolist()

    recalc = recalculate_amounts(df)
    assert recalc["Amount"].tolist() == [59.99, 10.0]
    # Input DataFrame must not be mutated
    assert df["Amount"].tolist() == original_amounts


def test_apply_project_mappings_is_non_mutating_longest_first_and_preserves_warnings():
    df = pd.DataFrame(
        [
            {"PR #": "Job 100-1", "Customer/Project": "", "Custom WBS Task": ""},
            {"PR #": "Job 100", "Customer/Project": "", "Custom WBS Task": ""},
            {
                "PR #": "Job 100-1",
                "Customer/Project": "⚠️ MANUAL SPLIT REQ",
                "Custom WBS Task": "⚠️ MANUAL SPLIT REQ",
            },
        ]
    )
    mappings = {
        "100": {"Customer/Project": "Short", "Custom WBS Task": "Short WBS"},
        "100-1": {"Customer/Project": "Long", "Custom WBS Task": "Long WBS"},
    }

    mapped = apply_project_mappings(df, mappings)
    assert mapped is not None
    assert mapped.iloc[0]["Customer/Project"] == "Long"
    assert mapped.iloc[1]["Customer/Project"] == "Short"
    assert mapped.iloc[2]["Customer/Project"] == "⚠️ MANUAL SPLIT REQ"
    assert mapped.iloc[2]["Custom WBS Task"] == "⚠️ MANUAL SPLIT REQ"
    # Original df unchanged
    assert df.iloc[0]["Customer/Project"] == ""


# ---------------------------------------------------------------------------
# Regex-Safe Quick Edits
# ---------------------------------------------------------------------------
def test_apply_quick_edit_regex_metacharacters_and_numeric_recalc():
    df = pd.DataFrame(
        [
            {
                "Line Item": "1",
                "Item Description": "Bracket (A+B)*2",
                "PR #": "100",
                "Customer/Project": "",
                "Custom WBS Task": "",
                "Qty": 2.0,
                "Cost Price": 10.0,
                "Amount": 20.0,
            },
            {
                "Line Item": "2",
                "Item Description": "Standard Bolt",
                "PR #": "100",
                "Customer/Project": "",
                "Custom WBS Task": "",
                "Qty": 5.0,
                "Cost Price": 4.0,
                "Amount": 20.0,
            },
        ]
    )
    mappings = {"100": {"Customer/Project": "Acme", "Custom WBS Task": "100 Task"}}
    cmd = QuickEditCommand(
        target_column="Qty",
        filter_column="Item Description",
        search_keyword="(A+B)*",
        new_value="10",
        exact_match=False,
    )

    updated = apply_quick_edit(df, cmd, mappings=mappings)
    assert updated.iloc[0]["Qty"] == 10.0
    assert updated.iloc[0]["Amount"] == 100.0
    assert updated.iloc[0]["Customer/Project"] == "Acme"
    assert updated.iloc[1]["Qty"] == 5.0
    assert updated.iloc[1]["Amount"] == 20.0


def test_apply_quick_edit_rejects_invalid_numeric_value():
    df = pd.DataFrame([{"Qty": 1.0, "Cost Price": 5.0, "Amount": 5.0}])
    cmd = QuickEditCommand(
        target_column="Qty",
        filter_column="Qty",
        search_keyword="ALL",
        new_value="not-a-number",
        exact_match=False,
    )
    with pytest.raises(ValueError, match="non-numeric"):
        apply_quick_edit(df, cmd)


# ---------------------------------------------------------------------------
# Unmapped PR Word-Boundary Matching
# ---------------------------------------------------------------------------
def test_build_pr_regex_and_find_unmapped_pr_rows():
    keys = ["100", "A+B", "D.2"]
    pattern = build_pr_regex(keys)
    compiled = re.compile(pattern, re.IGNORECASE)
    assert compiled.search("PR 100") is not None
    assert compiled.search("PR 1000") is None
    assert compiled.search("Task DX2") is None

    df = pd.DataFrame([{"PR #": "PR 100"}, {"PR #": "PR 1000"}, {"PR #": "Job D.2"}])
    unmapped = find_unmapped_pr_rows(df, keys)
    assert unmapped["PR #"].tolist() == ["PR 1000"]


# ---------------------------------------------------------------------------
# Idempotent CSV Sanitization & Filename Sanitization
# ---------------------------------------------------------------------------
def test_sanitize_dataframe_is_idempotent_and_preserves_non_strings():
    df = pd.DataFrame(
        {
            "A": ["=SUM(A1:A2)", "+1+2", "-cmd", "@eval", "\t=1", "\r+2", "  =spaced", "ok"],
            "B": [42, 3.14, None, True, "safe", "-neg", "+pos", "normal"],
        }
    )
    once = sanitize_dataframe(df)
    twice = sanitize_dataframe(once)
    assert once is not None and twice is not None
    pd.testing.assert_frame_equal(once, twice)
    assert once["A"].tolist()[0] == " =SUM(A1:A2)"
    assert once["A"].tolist()[6] == " =spaced"
    assert once["B"].iloc[0] == 42


def test_sanitize_filename_prefix():
    assert sanitize_filename_prefix("PO-1001_A") == "PO-1001_A"
    assert sanitize_filename_prefix("../PO 1001/\\test") == "PO1001test"
    assert sanitize_filename_prefix("   /../\\!@#$%   ") == "Order"
    assert sanitize_filename_prefix(None) == "Order"


# ---------------------------------------------------------------------------
# Phase 3: Hyphen-Safe PR Regex, Reactive Metadata, Unmapped Values & Validation
# ---------------------------------------------------------------------------
def test_hyphen_safe_pr_mapping_does_not_leak_base_key_to_unmapped_subkey():
    from netsuite_po.transforms import extract_unmapped_pr_values

    df = pd.DataFrame(
        [
            {"PR #": "Job 100", "Customer/Project": "", "Custom WBS Task": ""},
            {"PR #": "Job 100-1", "Customer/Project": "", "Custom WBS Task": ""},
            {"PR #": "Job 100-99", "Customer/Project": "", "Custom WBS Task": ""},
        ]
    )
    mappings = {
        "100": {"Customer/Project": "Base", "Custom WBS Task": "Base WBS"},
        "100-1": {"Customer/Project": "Sub1", "Custom WBS Task": "Sub1 WBS"},
    }

    mapped = apply_project_mappings(df, mappings)
    assert mapped is not None
    assert mapped.iloc[0]["Customer/Project"] == "Base"
    assert mapped.iloc[1]["Customer/Project"] == "Sub1"
    # 100-99 is unmapped and must NOT inherit base key '100'
    assert mapped.iloc[2]["Customer/Project"] == ""
    assert extract_unmapped_pr_values(mapped, mappings.keys()) == ["Job 100-99"]


def test_apply_order_metadata_updates_po_and_expected_date_without_mutating():
    from netsuite_po.transforms import apply_order_metadata

    df = pd.DataFrame([{"Line Item": "1", "PO": "", "Qty": 2.0, "Cost Price": 5.0}])
    updated = apply_order_metadata(df, po_number=" PO-7777 ", expected_date="01/15/2027")
    assert updated is not None
    assert updated["PO"].tolist() == ["PO-7777"]
    assert updated["Expected Date"].tolist() == ["01/15/2027"]
    assert df["PO"].tolist() == [""]

    cleared_date = apply_order_metadata(updated, po_number="PO-7777", expected_date=None)
    assert cleared_date is not None
    assert "Expected Date" not in cleared_date.columns


def test_validate_export_dataframe_catches_zero_cost_blank_mpn_missing_po_and_unmapped_pr():
    from netsuite_po.transforms import validate_export_dataframe

    df = pd.DataFrame(
        [
            {
                "Line Item": "1",
                "PO": "",
                "PR #": "UNKNOWN-42",
                "Customer/Project": "",
                "Custom WBS Task": "",
                "Manufacturer Part Number": "MPN-DUP",
                "Qty": 2.0,
                "Cost Price": 0.0,
                "Amount": 0.0,
            },
            {
                "Line Item": "2",
                "PO": "",
                "PR #": "100",
                "Customer/Project": "Acme",
                "Custom WBS Task": "100 WBS",
                "Manufacturer Part Number": "MPN-DUP",
                "Qty": 1.0,
                "Cost Price": 25.0,
                "Amount": 25.0,
            },
            {
                "Line Item": "3",
                "PO": "",
                "PR #": "100",
                "Customer/Project": "⚠️ MANUAL SPLIT REQ",
                "Custom WBS Task": "⚠️ MANUAL SPLIT REQ",
                "Manufacturer Part Number": "",
                "Qty": 3.0,
                "Cost Price": 10.0,
                "Amount": 30.0,
            },
        ]
    )
    mappings = {"100": {"Customer/Project": "Acme", "Custom WBS Task": "100 WBS"}}
    issues = validate_export_dataframe(df, po_number="", mappings=mappings)
    codes = {i["code"] for i in issues}
    assert codes == {
        "indivisible_split",
        "zero_cost_rows",
        "blank_mpn",
        "missing_po",
        "unmapped_pr",
        "duplicate_mpn",
    }


# ---------------------------------------------------------------------------
# Audit Remediation Regression Tests (D03, D07, D08, D09, D10, D11, D12, D17, D20)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "prefix",
    ["\n", "\x0b", "\x0c", "\x00", "\u00a0", "\ufeff", "\u200b"],
)
def test_sanitize_dataframe_strips_control_and_invisible_prefixes_idempotently(prefix: str):
    df = pd.DataFrame({"A": [f"{prefix}=SUM(A1:A2)", f"{prefix}+1", "benign text"]})
    once = sanitize_dataframe(df)
    twice = sanitize_dataframe(once)
    assert once is not None and twice is not None
    assert once["A"].tolist() == [" =SUM(A1:A2)", " +1", "benign text"]
    pd.testing.assert_frame_equal(once, twice)


def test_split_combo_pr_rows_uses_token_boundaries():
    rules = [ComboSplitRule(patterns=["100-1/2"], targets=["100-1", "100-2"])]
    df = pd.DataFrame(
        [
            {"Line Item": "1", "PR #": "Job 100-1/20", "Qty": 2.0, "Cost Price": 10.0},
            {"Line Item": "2", "PR #": "Job 100-1/2", "Qty": 2.0, "Cost Price": 10.0},
        ]
    )
    out_df, has_indivisible = split_combo_pr_rows(df, combo_rules=rules)
    assert has_indivisible is False
    assert out_df is not None
    assert out_df["PR #"].tolist() == ["Job 100-1/20", "Job 100-1", "Job 100-2"]
    assert out_df["Line Item"].tolist() == ["1", "2A", "2B"]


def test_split_combo_pr_rows_flags_multi_pr_reference_for_manual_split():
    rules = [ComboSplitRule(patterns=["100-1/2"], targets=["100-1", "100-2"])]
    df = pd.DataFrame(
        [
            {
                "Line Item": "1",
                "PR #": "100-1/2 & 200-2",
                "Customer/Project": "",
                "Custom WBS Task": "",
                "Qty": 4.0,
                "Cost Price": 10.0,
                "Amount": 40.0,
                "Confidence Score": 0.95,
            }
        ]
    )
    out_df, has_indivisible = split_combo_pr_rows(df, combo_rules=rules)
    assert has_indivisible is True
    assert out_df is not None
    assert len(out_df) == 1
    assert out_df.iloc[0]["Customer/Project"] == "⚠️ MANUAL SPLIT REQ"
    assert out_df.iloc[0]["Custom WBS Task"] == "⚠️ MANUAL SPLIT REQ"


def test_pr_boundary_blocks_underscore_suffix_leakage():
    mappings = {"PR-100": {"Customer/Project": "Proj", "Custom WBS Task": "WBS"}}
    df = pd.DataFrame(
        [
            {"PR #": "PR-100", "Customer/Project": "", "Custom WBS Task": ""},
            {"PR #": "PR-100_X", "Customer/Project": "", "Custom WBS Task": ""},
        ]
    )
    mapped = apply_project_mappings(df, mappings)
    assert mapped is not None
    assert mapped.iloc[0]["Customer/Project"] == "Proj"
    assert mapped.iloc[1]["Customer/Project"] == ""
    unmapped = find_unmapped_pr_rows(df, mappings.keys())
    assert unmapped["PR #"].tolist() == ["PR-100_X"]


def test_decimal_round_half_up_currency_consistency():
    from netsuite_po.transforms import _expand_combo_row

    # recalculate_amounts
    recalc = recalculate_amounts(
        pd.DataFrame(
            [
                {"Qty": 1.0, "Cost Price": 1.005, "Amount": 0.0},
                {"Qty": 3.0, "Cost Price": 0.335, "Amount": 0.0},
            ]
        )
    )
    assert recalc["Amount"].tolist() == [1.01, 1.01]

    # consolidate_split_items
    merged = consolidate_split_items(
        pd.DataFrame(
            [
                {
                    "Line Item": "1",
                    "Manufacturer Part Number": "M1",
                    "PR #": "100",
                    "Qty": 0.5,
                    "Cost Price": 1.005,
                    "Amount": 0.5,
                },
                {
                    "Line Item": "1",
                    "Manufacturer Part Number": "M1",
                    "PR #": "100",
                    "Qty": 0.5,
                    "Cost Price": 1.005,
                    "Amount": 0.5,
                },
                {
                    "Line Item": "2",
                    "Manufacturer Part Number": "M2",
                    "PR #": "100",
                    "Qty": 1.0,
                    "Cost Price": 0.335,
                    "Amount": 0.34,
                },
                {
                    "Line Item": "2",
                    "Manufacturer Part Number": "M2",
                    "PR #": "100",
                    "Qty": 2.0,
                    "Cost Price": 0.335,
                    "Amount": 0.67,
                },
            ]
        )
    )
    assert merged["Amount"].tolist() == [1.01, 1.01]

    # _expand_combo_row
    row_a = pd.Series({"Line Item": "1", "PR #": "100-1/2", "Qty": 2.0, "Cost Price": 1.005})
    row_b = pd.Series({"Line Item": "2", "PR #": "100-1/2", "Qty": 6.0, "Cost Price": 0.335})
    exp_a = _expand_combo_row(row_a, 1, "100-1/2", ["100-1", "100-2"])
    exp_b = _expand_combo_row(row_b, 2, "100-1/2", ["100-1", "100-2"])
    assert [r["Amount"] for r in exp_a] == [1.01, 1.01]
    assert [r["Amount"] for r in exp_b] == [1.01, 1.01]


def test_validate_export_dataframe_nonpositive_qty_and_subcent_cost_guard():
    from netsuite_po.transforms import validate_export_dataframe

    df = pd.DataFrame(
        [
            {"Qty": 0.0, "Cost Price": 5.0, "Amount": 0.0, "Manufacturer Part Number": "M1"},
            {"Qty": -2.0, "Cost Price": 5.0, "Amount": -10.0, "Manufacturer Part Number": "M2"},
            {"Qty": -3.0, "Cost Price": -5.0, "Amount": 15.0, "Manufacturer Part Number": "M3"},
            {"Qty": 1.0, "Cost Price": 0.0025, "Amount": 0.0, "Manufacturer Part Number": "M4"},
        ]
    )
    issues = validate_export_dataframe(df, po_number="PO-1")
    by_code = {i["code"]: i for i in issues}
    assert "nonpositive_qty_rows" in by_code
    assert by_code["nonpositive_qty_rows"]["level"] == "warning"
    assert by_code["nonpositive_qty_rows"]["row_count"] == 3

    # D12 guard: 1 * 0.0025 must NOT trigger zero_cost_rows
    subcent_only = pd.DataFrame(
        [{"Qty": 1.0, "Cost Price": 0.0025, "Amount": 0.0, "Manufacturer Part Number": "M4"}]
    )
    subcent_issues = validate_export_dataframe(subcent_only, po_number="PO-1")
    assert all(i["code"] != "zero_cost_rows" for i in subcent_issues)
