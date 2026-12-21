"""Sample vendor quote data for one-click interactive demos."""

from __future__ import annotations

from datetime import date, timedelta

SAMPLE_PO_NUMBER = "PO-DEMO-2026"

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


def get_sample_expected_date() -> date:
    """Return a realistic upcoming expected delivery date two weeks from today."""
    return date.today() + timedelta(days=14)
