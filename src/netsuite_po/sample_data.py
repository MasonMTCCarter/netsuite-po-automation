"""Sample vendor quote data for one-click interactive demos."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any

from netsuite_po.schemas import LineItem, OrderOutput, QuickEditCommand

SAMPLE_PO_NUMBER = "PO-DEMO-2026"
SAMPLE_CACHE_MODEL_ID = "cached-sample"

SAMPLE_ORDER_QUOTE = """\
APEX INDUSTRIAL SUPPLY CO. — VENDOR QUOTE #Q-88412
Quote Date: 12/20/2026 | Ship Via: UPS Ground | Terms: Net 30
Bill To: Example Manufacturing Inc.
Note: Vendor SKUs are listed for reference only; please use Manufacturer Part Numbers (MPN) for ERP import.

Line 1 | PR: 100-1 | Vendor SKU: APX-901 | MPN: PN-4420-A
Description: Stainless Steel Mounting Bracket, Heavy Duty
Qty: 10 | Unit Price: $14.50 | Extended: $145.00

Line 2 | PR: 100-1/2 | Vendor SKU: APX-902 | MPN: PN-8810-B
Description: 24V DC Industrial Relay Module (Split 50/50 across 100-1 & 100-2)
Qty: 8 | Unit Price: $32.00 | Extended: $256.00

Line 3 | PR: 200-2 | Vendor SKU: APX-903 | MPN: PN-3105-C
Description: Shielded Proximity Sensor, M12 Connector (Shipment 1 of 2 - Ships 01/05)
Qty: 3 | Unit Price: $48.75 | Extended: $146.25

Line 3 | PR: 200-2 | Vendor SKU: APX-903 | MPN: PN-3105-C
Description: Shielded Proximity Sensor, M12 Connector (Shipment 2 of 2 - Ships 01/12)
Qty: 2 | Unit Price: $48.75 | Extended: $97.50

Line 4 | PR: 300-1 | Vendor SKU: APX-904 | MPN: PN-6040-D
Description: DIN Rail Terminal Block Kit (4 main + 2 spare)
Qty: =4+2 | Unit Price: $19.25 | Extended: $115.50

Line 5 | PR: 400-9 Field Commissioning | Vendor SKU: APX-905 | MPN: PN-7750-E
Description: Handheld Loop Calibrator Calibration Cable
Qty: 2 | Unit Price: $65.00 | Extended: $130.00

Subtotal: $890.25
Freight / Shipping (UPS Ground): $145.00
Estimated Sales Tax: $71.22
Grand Total: $1,106.47
"""


SAMPLE_QUICK_EDITS: tuple[tuple[str, str], ...] = (
    ("Reassign Line 5 → PR 200-2", "Set PR # to 200-2 for Line Item 5"),
    ("Mounting Bracket Qty → 12", "Change Qty to 12 for all items containing Mounting Bracket"),
)

_CACHED_SAMPLE_QUICK_EDITS: dict[str, QuickEditCommand] = {
    "Set PR # to 200-2 for Line Item 5": QuickEditCommand(
        target_column="PR #",
        filter_column="Line Item",
        search_keyword="5",
        new_value="200-2",
        exact_match=True,
    ),
    "Change Qty to 12 for all items containing Mounting Bracket": QuickEditCommand(
        target_column="Qty",
        filter_column="Item Description",
        search_keyword="Mounting Bracket",
        new_value="12",
        exact_match=False,
    ),
}


def get_sample_expected_date() -> date:
    """Return a realistic upcoming expected delivery date two weeks from today."""
    return date.today() + timedelta(days=14)


def _normalize_text(value: str) -> str:
    text = value.strip()
    if text.startswith("Order Info:"):
        text = text[len("Order Info:") :].strip()
    return "\n".join(line.rstrip() for line in text.splitlines())


def match_sample_order_cache(
    text_content: str | None,
    *,
    custom_instructions: str = "",
    po_number: str = "",
) -> tuple[OrderOutput, str, dict[str, Any]] | None:
    """Return precomputed OrderOutput for the unmodified sample quote (0 AI tokens)."""
    if text_content is None or custom_instructions.strip():
        return None
    if _normalize_text(text_content) != _normalize_text(SAMPLE_ORDER_QUOTE):
        return None

    resolved_po = po_number.strip()
    order_output = OrderOutput(
        shipping_cost=145.00,
        items=[
            LineItem(
                line_item="1",
                po=resolved_po,
                pr_num="100-1",
                manufacturer_part_number="PN-4420-A",
                item_description="Stainless Steel Mounting Bracket, Heavy Duty",
                qty=10.0,
                cost_price=14.50,
                amount=145.00,
                confidence_score=1.0,
            ),
            LineItem(
                line_item="2",
                po=resolved_po,
                pr_num="100-1/2",
                manufacturer_part_number="PN-8810-B",
                item_description="24V DC Industrial Relay Module (Split 50/50 across 100-1 & 100-2)",
                qty=8.0,
                cost_price=32.00,
                amount=256.00,
                confidence_score=1.0,
            ),
            LineItem(
                line_item="3",
                po=resolved_po,
                pr_num="200-2",
                manufacturer_part_number="PN-3105-C",
                item_description="Shielded Proximity Sensor, M12 Connector",
                qty=3.0,
                cost_price=48.75,
                amount=146.25,
                confidence_score=0.98,
            ),
            LineItem(
                line_item="3",
                po=resolved_po,
                pr_num="200-2",
                manufacturer_part_number="PN-3105-C",
                item_description="Shielded Proximity Sensor, M12 Connector",
                qty=2.0,
                cost_price=48.75,
                amount=97.50,
                confidence_score=0.98,
            ),
            LineItem(
                line_item="4",
                po=resolved_po,
                pr_num="300-1",
                manufacturer_part_number="PN-6040-D",
                item_description="DIN Rail Terminal Block Kit (4 main + 2 spare)",
                qty=6.0,
                cost_price=19.25,
                amount=115.50,
                confidence_score=0.96,
            ),
            LineItem(
                line_item="5",
                po=resolved_po,
                pr_num="400-9 Field Commissioning",
                manufacturer_part_number="PN-7750-E",
                item_description="Handheld Loop Calibrator Calibration Cable",
                qty=2.0,
                cost_price=65.00,
                amount=130.00,
                confidence_score=0.72,
            ),
        ],
    )
    return order_output, SAMPLE_CACHE_MODEL_ID, order_output.model_dump(by_alias=True)


def match_sample_quick_edit_cache(
    edit_prompt: str,
    available_columns: Sequence[str],
) -> tuple[QuickEditCommand, str] | None:
    """Return precomputed QuickEditCommand for built-in example quick edits (0 AI tokens)."""
    cached_cmd = _CACHED_SAMPLE_QUICK_EDITS.get(edit_prompt.strip())
    if cached_cmd is None:
        return None
    col_set = set(available_columns)
    if cached_cmd.target_column not in col_set or cached_cmd.filter_column not in col_set:
        return None
    return cached_cmd.model_copy(), SAMPLE_CACHE_MODEL_ID
