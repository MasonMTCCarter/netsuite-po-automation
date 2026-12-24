"""Tests for schema coercion helpers (currency stripping, strict guards, NaN handling)."""

from __future__ import annotations

import pytest

from netsuite_po.schemas import _coerce_float, _coerce_str


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("USD 32.00", 32.0),
        ("32.00 USD", 32.0),
        ("CAD 1,250.50", 1250.5),
        ("€99.95", 99.95),
        ("£1,000.00 GBP", 1000.0),
        ("¥5000", 5000.0),
        ("$45.25", 45.25),
        ("EUR 12.34", 12.34),
        ("  ", 0.0),
    ],
)
def test_coerce_float_strips_currency_codes_and_symbols(raw: str, expected: float) -> None:
    assert _coerce_float(raw) == expected


@pytest.mark.parametrize("raw", ["N/A", "TBD", "USD"])
def test_coerce_float_rejects_non_numeric_tokens(raw: str) -> None:
    with pytest.raises(ValueError):
        _coerce_float(raw)


def test_coerce_str_turns_nan_into_empty_string() -> None:
    assert _coerce_str(float("nan")) == ""
    assert _coerce_str(None) == ""
    assert _coerce_str("N/A") == "N/A"
