"""Scenario builder generating raw quote rows and Pydantic-validated OrderOutput ground truth."""

from __future__ import annotations

import random
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from faker import Faker

from benchmarks.catalog import (
    FORMULA_INJECTION_DESCRIPTIONS,
    FREIGHT_LABELS,
    NON_SHIPPING_FEE_LABELS,
    PRODUCT_NOUNS,
    SplitCatalog,
    VendorProfile,
    build_vendor_profile,
    generate_mpn,
    generate_pr_string,
)
from netsuite_po.schemas import LineItem, OrderOutput

_CENT = Decimal("0.01")


def _round_cents(val: Decimal) -> float:
    return float(val.quantize(_CENT, rounding=ROUND_HALF_UP))


@dataclass(frozen=True)
class RawDocumentRow:
    """Single row as rendered in the synthetic vendor document (before consolidation/eval)."""

    line_item: str
    pr_num: str
    mpn: str
    vendor_sku: str
    description: str
    qty_display: str
    cost_display: str
    amount_display: str
    qty_val: float
    cost_val: float
    amount_val: float
    row_kind: str = "item"  # "item", "shipping", or "fee"
    ship_note: str = ""


@dataclass(frozen=True)
class EdgeCaseFlags:
    """Structured edge-case tags recorded in manifest.jsonl."""

    has_freight_tax: bool
    blank_pr: bool
    has_split_shipment: bool
    has_math_expr: bool
    has_math_like_mpn: bool
    has_formula_injection: bool

    def to_dict(self) -> dict[str, bool]:
        return {
            "has_freight_tax": self.has_freight_tax,
            "blank_pr": self.blank_pr,
            "has_split_shipment": self.has_split_shipment,
            "has_math_expr": self.has_math_expr,
            "has_math_like_mpn": self.has_math_like_mpn,
            "has_formula_injection": self.has_formula_injection,
        }


@dataclass(frozen=True)
class QuoteScenario:
    """Complete synthetic quote specification and validated ground truth."""

    quote_id: str
    split: str
    archetype: str
    template_id: int
    quote_number: str
    quote_date: str
    po_number: str
    vendor: VendorProfile
    buyer_name: str
    currency_fmt: str
    raw_rows: tuple[RawDocumentRow, ...]
    edge_cases: EdgeCaseFlags
    split_shipment_mpns: tuple[str, ...]
    freight_tax_labels: tuple[str, ...]
    ground_truth: OrderOutput


def format_currency(amount: float, fmt: str) -> str:
    """Format a currency amount using the scenario's chosen vendor convention."""
    if fmt == "usd_prefix":
        return f"USD {amount:,.2f}"
    if fmt == "usd_suffix":
        return f"{amount:,.2f} USD"
    if fmt == "plain":
        return f"{amount:,.2f}"
    return f"${amount:,.2f}"


def _sample_edge_cases(rng: random.Random, archetype: str) -> EdgeCaseFlags:
    """Sample realistic domain edge-case flags (with ~30% blank PR rate)."""
    return EdgeCaseFlags(
        has_freight_tax=rng.random() < 0.70,
        blank_pr=rng.random() < 0.30,
        has_split_shipment=rng.random() < 0.35,
        has_math_expr=rng.random() < (0.40 if archetype in {"html_xls", "email_txt"} else 0.20),
        has_math_like_mpn=rng.random() < 0.35,
        has_formula_injection=rng.random() < (0.35 if archetype == "html_xls" else 0.20),
    )


def _choose_item_count(archetype: str, rng: random.Random) -> int:
    if archetype == "multipage_pdf":
        return rng.randint(15, 35)
    if archetype == "scanned_pdf":
        return rng.randint(4, 10)
    return rng.randint(4, 12)


def _build_math_display(qty: int, cost: Decimal, rng: random.Random) -> tuple[str, str, str]:
    """Return display strings where Qty or Cost Price is expressed as an Excel-like math formula."""
    amount = _round_cents(Decimal(qty) * cost)
    if qty >= 4 and rng.random() < 0.6:
        part_a = rng.randint(1, qty - 1)
        part_b = qty - part_a
        return f"={part_a}+{part_b}", f"{float(cost):.2f}", f"{amount:.2f}"
    base = float(cost)
    half = round(base / 2.0, 2)
    rem = round(base - half, 2)
    return str(qty), f"={half:.2f}+{rem:.2f}", f"{amount:.2f}"


def _make_base_item(
    idx: int,
    catalog: SplitCatalog,
    rng: random.Random,
    *,
    pr_val: str,
    use_math_mpn: bool,
    use_formula_desc: bool,
    use_math_expr: bool,
    currency_fmt: str,
) -> tuple[RawDocumentRow, dict[str, Any]]:
    """Create a single logical line item (raw display + canonical dict)."""
    mpn = generate_mpn(catalog, rng, math_like=use_math_mpn)
    vendor_sku = f"VSKU-{rng.randint(10000, 99999)}"
    description = (
        rng.choice(FORMULA_INJECTION_DESCRIPTIONS)
        if use_formula_desc
        else f"{rng.choice(PRODUCT_NOUNS)} ({rng.choice(('Rev A', 'Rev B', 'Std', 'UL Listed'))})"
    )
    qty = rng.randint(1, 40)
    cost_dec = Decimal(str(rng.randint(850, 98500))) / Decimal("100")
    amount_val = _round_cents(Decimal(qty) * cost_dec)

    if use_math_expr:
        qty_disp, cost_disp, amt_disp = _build_math_display(qty, cost_dec, rng)
    else:
        qty_disp = str(qty)
        cost_disp = format_currency(float(cost_dec), currency_fmt)
        amt_disp = format_currency(amount_val, currency_fmt)

    raw_row = RawDocumentRow(
        line_item=str(idx),
        pr_num=pr_val,
        mpn=mpn,
        vendor_sku=vendor_sku,
        description=description,
        qty_display=qty_disp,
        cost_display=cost_disp,
        amount_display=amt_disp,
        qty_val=float(qty),
        cost_val=float(cost_dec),
        amount_val=amount_val,
    )
    gt_dict: dict[str, Any] = {
        "Line Item": str(idx),
        "Customer/Project": "",
        "Custom WBS Task": "",
        "PO": "",
        "PR #": pr_val,
        "Manufacturer Part Number": mpn,
        "Item Description": description,
        "Qty": float(qty),
        "Cost Price": float(cost_dec),
        "Amount": amount_val,
        "Confidence Score": 1.0,
    }
    return raw_row, gt_dict


def _make_split_pair(
    base_row: RawDocumentRow,
    rng: random.Random,
    currency_fmt: str,
) -> tuple[RawDocumentRow, RawDocumentRow, float, float]:
    """Split a base item into two raw shipment rows whose Qty sums to total."""
    qty_a = max(1, int(base_row.qty_val) // 2)
    qty_b = max(1, int(base_row.qty_val) - qty_a)
    total_qty = float(qty_a + qty_b)
    cost_dec = Decimal(str(base_row.cost_val))
    amt_a = _round_cents(Decimal(qty_a) * cost_dec)
    amt_b = _round_cents(Decimal(qty_b) * cost_dec)
    total_amt = _round_cents(Decimal(str(total_qty)) * cost_dec)

    cost_disp = format_currency(base_row.cost_val, currency_fmt)
    row_a = RawDocumentRow(
        line_item=base_row.line_item,
        pr_num=base_row.pr_num,
        mpn=base_row.mpn,
        vendor_sku=base_row.vendor_sku,
        description=base_row.description,
        qty_display=str(qty_a),
        cost_display=cost_disp,
        amount_display=format_currency(amt_a, currency_fmt),
        qty_val=float(qty_a),
        cost_val=base_row.cost_val,
        amount_val=amt_a,
        ship_note="Shipment 1 of 2 (Immediate)",
    )
    row_b = RawDocumentRow(
        line_item=base_row.line_item,
        pr_num=base_row.pr_num,
        mpn=base_row.mpn,
        vendor_sku=base_row.vendor_sku,
        description=base_row.description,
        qty_display=str(qty_b),
        cost_display=cost_disp,
        amount_display=format_currency(amt_b, currency_fmt),
        qty_val=float(qty_b),
        cost_val=base_row.cost_val,
        amount_val=amt_b,
        ship_note="Shipment 2 of 2 (Backorder +7d)",
    )
    return row_a, row_b, total_qty, total_amt


def _build_freight_tax_rows(
    rng: random.Random,
    currency_fmt: str,
) -> tuple[list[RawDocumentRow], float | None, list[str]]:
    """Build shipping/freight and tax/handling charge rows excluded from ground-truth items."""
    extra_rows: list[RawDocumentRow] = []
    labels: list[str] = []
    shipping_cost: float | None = None

    if rng.random() < 0.80:
        ship_val = _round_cents(Decimal(str(rng.randint(1800, 28500))) / Decimal("100"))
        shipping_cost = ship_val
        label = rng.choice(FREIGHT_LABELS)
        labels.append(label)
        extra_rows.append(
            RawDocumentRow(
                line_item="FRT",
                pr_num="",
                mpn="FREIGHT",
                vendor_sku="CHG-FRT",
                description=label,
                qty_display="1",
                cost_display=format_currency(ship_val, currency_fmt),
                amount_display=format_currency(ship_val, currency_fmt),
                qty_val=1.0,
                cost_val=ship_val,
                amount_val=ship_val,
                row_kind="shipping",
            )
        )

    fee_val = _round_cents(Decimal(str(rng.randint(1200, 14500))) / Decimal("100"))
    fee_label = rng.choice(NON_SHIPPING_FEE_LABELS)
    labels.append(fee_label)
    extra_rows.append(
        RawDocumentRow(
            line_item="TAX",
            pr_num="",
            mpn="TAX-FEE",
            vendor_sku="CHG-TAX",
            description=fee_label,
            qty_display="1",
            cost_display=format_currency(fee_val, currency_fmt),
            amount_display=format_currency(fee_val, currency_fmt),
            qty_val=1.0,
            cost_val=fee_val,
            amount_val=fee_val,
            row_kind="fee",
        )
    )
    return extra_rows, shipping_cost, labels


def _assemble_line_items(
    catalog: SplitCatalog,
    rng: random.Random,
    *,
    item_count: int,
    po_number: str,
    currency_fmt: str,
    edge_cases: EdgeCaseFlags,
) -> tuple[list[RawDocumentRow], list[LineItem], list[str]]:
    """Build all raw rows and Pydantic-validated LineItem records for a quote."""
    shared_pr = "" if edge_cases.blank_pr else generate_pr_string(catalog, rng)
    split_idx = rng.randint(1, item_count) if edge_cases.has_split_shipment else -1
    math_idx = rng.randint(1, item_count) if edge_cases.has_math_expr else -1
    math_mpn_idx = rng.randint(1, item_count) if edge_cases.has_math_like_mpn else -1
    formula_idx = rng.randint(1, item_count) if edge_cases.has_formula_injection else -1

    raw_rows: list[RawDocumentRow] = []
    gt_items: list[LineItem] = []
    split_mpns: list[str] = []

    for idx in range(1, item_count + 1):
        row_pr = "" if edge_cases.blank_pr else (
            shared_pr if rng.random() < 0.7 else generate_pr_string(catalog, rng)
        )
        raw_row, gt_dict = _make_base_item(
            idx,
            catalog,
            rng,
            pr_val=row_pr,
            use_math_mpn=(idx == math_mpn_idx),
            use_formula_desc=(idx == formula_idx),
            use_math_expr=(idx == math_idx and idx != split_idx),
            currency_fmt=currency_fmt,
        )
        gt_dict["PO"] = po_number
        if idx == split_idx:
            row_a, row_b, total_qty, total_amt = _make_split_pair(raw_row, rng, currency_fmt)
            raw_rows.extend([row_a, row_b])
            gt_dict["Qty"] = total_qty
            gt_dict["Amount"] = total_amt
            split_mpns.append(raw_row.mpn)
        else:
            raw_rows.append(raw_row)
        gt_items.append(LineItem.model_validate(gt_dict))

    return raw_rows, gt_items, split_mpns


def build_quote_scenario(
    *,
    quote_id: str,
    split: str,
    archetype: str,
    index: int,
    catalog: SplitCatalog,
    rng: random.Random,
    fake: Faker,
) -> QuoteScenario:
    """Build a complete, Pydantic-validated synthetic QuoteScenario."""
    vendor_name = rng.choice(catalog.vendors)
    vendor = build_vendor_profile(vendor_name, fake)
    buyer_name = rng.choice(catalog.buyers)
    po_number = f"PO-{catalog.po_start + index}"
    quote_number = f"QT-{catalog.split[:2].upper()}-{10000 + index}"
    quote_date = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    currency_fmt = rng.choice(("dollar", "dollar", "usd_prefix", "usd_suffix", "plain"))
    template_id = index % 24
    edge_cases = _sample_edge_cases(rng, archetype)

    raw_rows, gt_items, split_mpns = _assemble_line_items(
        catalog,
        rng,
        item_count=_choose_item_count(archetype, rng),
        po_number=po_number,
        currency_fmt=currency_fmt,
        edge_cases=edge_cases,
    )

    shipping_cost: float | None = None
    freight_labels: list[str] = []
    if edge_cases.has_freight_tax:
        extra_rows, shipping_cost, freight_labels = _build_freight_tax_rows(rng, currency_fmt)
        raw_rows.extend(extra_rows)

    ground_truth = OrderOutput.model_validate(
        {
            "shipping_cost": shipping_cost,
            "items": [item.model_dump(by_alias=True) for item in gt_items],
        }
    )

    return QuoteScenario(
        quote_id=quote_id,
        split=split,
        archetype=archetype,
        template_id=template_id,
        quote_number=quote_number,
        quote_date=quote_date,
        po_number=po_number,
        vendor=vendor,
        buyer_name=buyer_name,
        currency_fmt=currency_fmt,
        raw_rows=tuple(raw_rows),
        edge_cases=edge_cases,
        split_shipment_mpns=tuple(split_mpns),
        freight_tax_labels=tuple(freight_labels),
        ground_truth=ground_truth,
    )
