"""Unit tests for zero-token cached sample order and sample quick-edit helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from netsuite_po.parsers import parse_text_input
from netsuite_po.sample_data import (
    SAMPLE_CACHE_MODEL_ID,
    SAMPLE_ORDER_QUOTE,
    SAMPLE_PO_NUMBER,
    SAMPLE_QUICK_EDITS,
    match_sample_order_cache,
    match_sample_quick_edit_cache,
)
from netsuite_po.transforms import (
    apply_quick_edit,
    process_order_dataframe,
    validate_export_dataframe,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_sample_order_cache_hits_and_matches_pipeline_expectations() -> None:
    parsed = parse_text_input(SAMPLE_ORDER_QUOTE)
    hit = match_sample_order_cache(parsed.text_content, po_number=SAMPLE_PO_NUMBER)
    assert hit is not None
    assert match_sample_order_cache(SAMPLE_ORDER_QUOTE, po_number=SAMPLE_PO_NUMBER) is not None

    order_output, model_used, raw_output = hit
    assert model_used == SAMPLE_CACHE_MODEL_ID
    assert order_output.shipping_cost == 145.0
    assert raw_output["shipping_cost"] == 145.0
    assert any(item.confidence_score < 0.8 for item in order_output.items)

    mappings = json.loads((ROOT_DIR / "project_mappings.example.json").read_text(encoding="utf-8"))
    combo_rules = json.loads((ROOT_DIR / "split_rules.example.json").read_text(encoding="utf-8"))

    raw_df = pd.DataFrame([item.model_dump(by_alias=True) for item in order_output.items])
    processed_df, has_indivisible = process_order_dataframe(
        raw_df,
        mappings=mappings,
        combo_rules=combo_rules,
    )

    assert not has_indivisible
    assert len(processed_df) == 6
    assert round(float(processed_df["Amount"].sum()), 2) == 890.25
    assert list(processed_df["PO"].unique()) == [SAMPLE_PO_NUMBER]

    issues = validate_export_dataframe(processed_df, po_number=SAMPLE_PO_NUMBER, mappings=mappings)
    codes = {issue["code"] for issue in issues}
    assert codes == {"unmapped_pr", "duplicate_mpn"}


def test_sample_order_cache_misses_on_custom_instructions_or_edits() -> None:
    assert (
        match_sample_order_cache(
            SAMPLE_ORDER_QUOTE,
            custom_instructions="Convert 200-2 to 100-1",
            po_number=SAMPLE_PO_NUMBER,
        )
        is None
    )
    assert match_sample_order_cache(SAMPLE_ORDER_QUOTE + "\nExtra line") is None
    assert match_sample_order_cache(None) is None


def test_sample_quick_edit_cache_hits_and_applies_cleanly() -> None:
    hit = match_sample_order_cache(SAMPLE_ORDER_QUOTE, po_number=SAMPLE_PO_NUMBER)
    assert hit is not None
    order_output, _, _ = hit

    mappings = json.loads((ROOT_DIR / "project_mappings.example.json").read_text(encoding="utf-8"))
    combo_rules = json.loads((ROOT_DIR / "split_rules.example.json").read_text(encoding="utf-8"))
    raw_df = pd.DataFrame([item.model_dump(by_alias=True) for item in order_output.items])
    df, _ = process_order_dataframe(raw_df, mappings=mappings, combo_rules=combo_rules)

    for _label, sample_prompt in SAMPLE_QUICK_EDITS:
        cached = match_sample_quick_edit_cache(sample_prompt, list(df.columns))
        assert cached is not None
        cmd, model_used = cached
        assert model_used == SAMPLE_CACHE_MODEL_ID
        df = apply_quick_edit(df, cmd, mappings)

    assert df.loc[df["Line Item"] == "5", "PR #"].iloc[0] == "200-2"
    assert df.loc[df["Line Item"] == "1", "Qty"].iloc[0] == 12.0
    assert match_sample_quick_edit_cache("Set Cost Price to 0 for Line 1", list(df.columns)) is None
