"""Pydantic v2 data schemas for NetSuite PO extraction, edits, rules, and audit logs."""

from __future__ import annotations

import math
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

NETSUITE_BASE_COLUMNS: list[str] = [
    "Line Item",
    "Customer/Project",
    "Custom WBS Task",
    "PO",
    "PR #",
    "Manufacturer Part Number",
    "Item Description",
    "Qty",
    "Cost Price",
    "Amount",
    "Confidence Score",
]


_CURRENCY_PREFIX_RE = re.compile(r"^(?:USD|CAD|EUR|GBP)\b\s*", re.IGNORECASE)
_CURRENCY_SUFFIX_RE = re.compile(r"\s*\b(?:USD|CAD|EUR|GBP)$", re.IGNORECASE)
_CURRENCY_SYMBOLS_TRANS = str.maketrans("", "", "$£€¥,")


def _strip_currency(raw: str) -> str:
    cleaned = raw.translate(_CURRENCY_SYMBOLS_TRANS).strip()
    cleaned = _CURRENCY_PREFIX_RE.sub("", cleaned)
    cleaned = _CURRENCY_SUFFIX_RE.sub("", cleaned)
    return cleaned.strip()


def _coerce_float(value: Any, *, default: float | None = 0.0) -> float | None:
    """Strictly coerce numeric inputs (including currency/comma strings) into floats."""
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid numeric value.")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        if not value.strip():
            return default
        return float(_strip_currency(value))
    raise ValueError(f"Cannot coerce {value!r} to float.")


def _coerce_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


class LineItem(BaseModel):
    """Single purchase order line item aligned to NetSuite CSV export columns."""

    model_config = ConfigDict(populate_by_name=True)

    line_item: str = Field(alias="Line Item", default="")
    customer_project: str = Field(alias="Customer/Project", default="")
    custom_wbs_task: str = Field(alias="Custom WBS Task", default="")
    po: str = Field(alias="PO", default="")
    pr_num: str = Field(alias="PR #", default="")
    manufacturer_part_number: str = Field(alias="Manufacturer Part Number", default="")
    item_description: str = Field(alias="Item Description", default="")
    qty: float = Field(alias="Qty", default=1.0)
    cost_price: float = Field(alias="Cost Price", default=0.0)
    amount: float = Field(alias="Amount", default=0.0)
    confidence_score: float = Field(alias="Confidence Score", default=1.0)

    @field_validator(
        "line_item",
        "customer_project",
        "custom_wbs_task",
        "po",
        "pr_num",
        "manufacturer_part_number",
        "item_description",
        mode="before",
    )
    @classmethod
    def _validate_strings(cls, value: Any) -> str:
        return _coerce_str(value)

    @field_validator("qty", mode="before")
    @classmethod
    def _validate_qty(cls, value: Any) -> float:
        coerced = _coerce_float(value, default=1.0)
        return 1.0 if coerced is None else coerced

    @field_validator("cost_price", "amount", mode="before")
    @classmethod
    def _validate_currency(cls, value: Any) -> float:
        coerced = _coerce_float(value, default=0.0)
        return 0.0 if coerced is None else coerced

    @field_validator("confidence_score", mode="before")
    @classmethod
    def _validate_confidence(cls, value: Any) -> float:
        coerced = _coerce_float(value, default=1.0)
        return 1.0 if coerced is None else coerced


class OrderOutput(BaseModel):
    """Structured extraction output returned by Gemini."""

    model_config = ConfigDict(populate_by_name=True)

    shipping_cost: float | None = None
    items: list[LineItem] = Field(default_factory=list)

    @field_validator("shipping_cost", mode="before")
    @classmethod
    def _validate_shipping_cost(cls, value: Any) -> float | None:
        return _coerce_float(value, default=None)


class QuickEditCommand(BaseModel):
    """Structured table-editing command generated from natural language."""

    model_config = ConfigDict(populate_by_name=True)

    target_column: str = Field(description="The exact column to modify (e.g. Qty, Cost Price)")
    filter_column: str = Field(description="The exact column to check for the condition")
    search_keyword: str = Field(
        description="The text to look for. Use 'ALL' if applying to every row"
    )
    new_value: str = Field(description="The new value to insert")
    exact_match: bool = Field(
        description="True if it must match perfectly, False if substring search"
    )


class ComboSplitRule(BaseModel):
    """Configuration rule for splitting combined PR strings across multiple target PRs."""

    model_config = ConfigDict(populate_by_name=True)

    patterns: list[str] = Field(min_length=1)
    targets: list[str] = Field(min_length=2)

    @field_validator("patterns", mode="before")
    @classmethod
    def _clean_patterns(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("patterns must be a list of strings.")
        cleaned = [str(item) for item in value if item is not None and str(item).strip()]
        if not cleaned:
            raise ValueError("patterns must contain at least one non-empty string.")
        return cleaned

    @field_validator("targets", mode="before")
    @classmethod
    def _clean_targets(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("targets must be a list of strings.")
        cleaned = [str(item) for item in value if item is not None and str(item).strip()]
        if len(cleaned) < 2:
            raise ValueError("targets must contain at least two non-empty strings.")
        return cleaned


class AuditEntry(BaseModel):
    """Audit log entry recorded for each processed order."""

    model_config = ConfigDict(populate_by_name=True)

    timestamp: str = Field(alias="Timestamp")
    po_number: str = Field(alias="PO Number", default="None")
    source: str = Field(alias="Source", default="Pasted Text")
    line_items: int = Field(alias="Line Items", default=0)
    order_total: float = Field(alias="Order Total ($)", default=0.0)
    shipping: float = Field(alias="Shipping ($)", default=0.0)
    model_used: str = Field(alias="Model Used", default="")
