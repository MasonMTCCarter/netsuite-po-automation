"""Pure, deterministic DataFrame transformation pipeline for NetSuite PO imports."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

import pandas as pd

from netsuite_po.config import parse_split_rules
from netsuite_po.schemas import NETSUITE_BASE_COLUMNS, ComboSplitRule, QuickEditCommand

FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")
_LEADING_STRIP_CHARS = (
    " \x00\n\r\t\x0b\x0c\u00a0\ufeff\u200b\u200c\u200d\u200e\u200f\u2028\u2029\u2060"
)
_CURRENCY_CENT = Decimal("0.01")
NUMERIC_COLUMNS = ("Qty", "Cost Price", "Amount", "Confidence Score")


def _is_missing_value(value: Any) -> bool:
    """Return True when a scalar value is None or a float NaN."""
    if value is None:
        return True
    if not isinstance(value, float):
        return False
    return bool(pd.isna(value))


def _to_decimal(value: Any, default: str = "0") -> Decimal:
    """Convert a numeric-like value to Decimal via str() without float rounding artifacts."""
    if _is_missing_value(value):
        return Decimal(default)
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return Decimal(default)


def _round_currency(value: Decimal) -> float:
    """Quantize a Decimal amount to cents using ROUND_HALF_UP."""
    return float(value.quantize(_CURRENCY_CENT, rounding=ROUND_HALF_UP))


def _calc_line_amount(qty: Any, cost: Any) -> float:
    """Calculate rounded line amount (Qty * Cost Price) using Decimal ROUND_HALF_UP."""
    return _round_currency(_to_decimal(qty) * _to_decimal(cost))


def coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce numeric NetSuite columns to floats without mutating the input DataFrame."""
    if df is None or df.empty:
        return df.copy() if df is not None else pd.DataFrame(columns=NETSUITE_BASE_COLUMNS)

    result = df.copy()
    defaults = {
        "Qty": 1.0,
        "Cost Price": 0.0,
        "Amount": 0.0,
        "Confidence Score": 1.0,
    }
    for col, default in defaults.items():
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce").fillna(default)
    return result


def recalculate_amounts(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute Amount = round(Qty * Cost Price, 2) without mutating the input DataFrame."""
    if df is None or df.empty:
        return df.copy() if df is not None else pd.DataFrame(columns=NETSUITE_BASE_COLUMNS)

    result = df.copy()
    if "Qty" in result.columns and "Cost Price" in result.columns:
        qty = pd.to_numeric(result["Qty"], errors="coerce").fillna(1.0)
        cost = pd.to_numeric(result["Cost Price"], errors="coerce").fillna(0.0)
        result["Qty"] = qty
        result["Cost Price"] = cost
        result["Amount"] = [_calc_line_amount(q, c) for q, c in zip(qty, cost, strict=False)]
    return result


def _clean_key_str(value: Any) -> str:
    if _is_missing_value(value):
        return ""
    return str(value).strip()


def _build_merge_key(row: pd.Series) -> tuple[str, str, float, str] | None:
    """Build a consolidation key, or return None when Line Item or MPN is blank."""
    line_item = _clean_key_str(row.get("Line Item"))
    mpn = _clean_key_str(row.get("Manufacturer Part Number"))
    if not line_item or not mpn:
        return None
    cost_price = round(float(row.get("Cost Price", 0.0)), 6)
    pr_val = _clean_key_str(row.get("PR #", ""))
    return (line_item, mpn, cost_price, pr_val)


def _merge_into_existing_row(existing: dict[str, Any], row: pd.Series) -> None:
    """Accumulate Qty, recompute Amount, and keep the lower Confidence Score in place."""
    merged_qty = _to_decimal(existing.get("Qty", 0.0)) + _to_decimal(row.get("Qty", 0.0))
    existing["Qty"] = float(merged_qty)
    existing["Amount"] = _calc_line_amount(merged_qty, existing.get("Cost Price", 0.0))
    if "Confidence Score" in existing and "Confidence Score" in row:
        existing["Confidence Score"] = min(
            float(existing["Confidence Score"]),
            float(row["Confidence Score"]),
        )


def _record_consolidated_row(
    row: pd.Series,
    merged_rows: list[dict[str, Any]],
    key_to_idx: dict[tuple[str, str, float, str], int],
) -> None:
    """Append a row or merge it into the matching existing consolidated row."""
    merge_key = _build_merge_key(row)
    if merge_key is None:
        merged_rows.append(row.to_dict())
        return
    if merge_key in key_to_idx:
        _merge_into_existing_row(merged_rows[key_to_idx[merge_key]], row)
        return
    key_to_idx[merge_key] = len(merged_rows)
    merged_rows.append(row.to_dict())


def consolidate_split_items(df: pd.DataFrame) -> pd.DataFrame:
    """Merge split-shipment rows only when Line Item and MPN are non-empty and Cost Price & PR # match."""
    if df is None or df.empty:
        return df.copy() if df is not None else pd.DataFrame(columns=NETSUITE_BASE_COLUMNS)

    required = {"Line Item", "Manufacturer Part Number"}
    if not required.issubset(df.columns):
        return df.copy()

    work = coerce_numeric_columns(df)
    merged_rows: list[dict[str, Any]] = []
    key_to_idx: dict[tuple[str, str, float, str], int] = {}

    for _, row in work.iterrows():
        _record_consolidated_row(row, merged_rows, key_to_idx)

    return pd.DataFrame(merged_rows, columns=list(work.columns)).reset_index(drop=True)


def _compile_combo_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a boundary-aware regex for a combo PR token."""
    return re.compile(r"(?<![A-Za-z0-9_-])" + re.escape(pattern) + r"(?![A-Za-z0-9_/-])")


def _find_combo_rule(
    pr_str: str,
    rules: Sequence[ComboSplitRule],
) -> tuple[str, list[str]] | None:
    """Return the first (pattern, targets) matching pr_str on token boundaries, or None."""
    for rule in rules:
        for pattern in rule.patterns:
            if _compile_combo_pattern(pattern).search(pr_str):
                return pattern, rule.targets
    return None


def _has_extra_pr_references(pr_str: str, matched_pattern: str) -> bool:
    """Return True if pr_str contains additional PR references outside matched_pattern."""
    remainder = _compile_combo_pattern(matched_pattern).sub(" ", pr_str, count=1)
    return bool(re.search(r"\d", remainder))


def _expand_combo_row(
    row: pd.Series,
    row_pos: int,
    matched_pattern: str,
    matched_targets: list[str],
) -> list[pd.Series]:
    """Expand a divisible combo PR row into one suffixed row per target PR."""
    qty_val = float(row.get("Qty", 1.0))
    cost_val = row.get("Cost Price", 0.0)
    split_qty = int(qty_val / len(matched_targets))
    split_amount = _calc_line_amount(split_qty, cost_val)

    line_base = str(row.get("Line Item", row_pos))
    clean_digits = "".join(c for c in line_base if c.isdigit())
    base_number = clean_digits if clean_digits else str(row_pos)
    pr_str = str(row.get("PR #", ""))
    combo_re = _compile_combo_pattern(matched_pattern)

    expanded: list[pd.Series] = []
    for idx_t, target_pr in enumerate(matched_targets):
        split_row = row.copy()
        split_row["Line Item"] = f"{base_number}{chr(ord('A') + idx_t)}"
        split_row["PR #"] = combo_re.sub(lambda _, t=target_pr: t, pr_str, count=1)
        split_row["Qty"] = split_qty
        split_row["Amount"] = split_amount
        expanded.append(split_row)
    return expanded


def _flag_indivisible_combo_row(row: pd.Series) -> pd.Series:
    """Mark an indivisible combo PR row for manual adjustment."""
    flagged = row.copy()
    flagged["Confidence Score"] = 0.0
    flagged["Customer/Project"] = "⚠️ MANUAL SPLIT REQ"
    flagged["Custom WBS Task"] = "⚠️ MANUAL SPLIT REQ"
    return flagged


def _is_evenly_divisible(qty_val: float, target_count: int) -> bool:
    """Return True when a positive quantity splits evenly across target_count rows."""
    return qty_val > 0 and qty_val % target_count == 0


def _can_auto_split_combo(
    pr_str: str,
    matched_pattern: str,
    qty_val: float,
    target_count: int,
) -> bool:
    """Return True when a matched combo PR row can be split unambiguously and evenly."""
    if _has_extra_pr_references(pr_str, matched_pattern):
        return False
    return _is_evenly_divisible(qty_val, target_count)


def _process_combo_row(
    row: pd.Series,
    row_pos: int,
    rules: Sequence[ComboSplitRule],
) -> tuple[list[pd.Series], bool]:
    """Process one row against combo split rules; return (output_rows, is_indivisible)."""
    pr_str = str(row.get("PR #", ""))
    match = _find_combo_rule(pr_str, rules)
    if match is None:
        return [row.copy()], False

    matched_pattern, matched_targets = match
    qty_val = float(row.get("Qty", 1.0))
    if _can_auto_split_combo(pr_str, matched_pattern, qty_val, len(matched_targets)):
        return _expand_combo_row(row, row_pos, matched_pattern, matched_targets), False
    return [_flag_indivisible_combo_row(row)], True


def _resolve_combo_rules(
    combo_rules: Sequence[ComboSplitRule | dict[str, Any]] | None,
) -> list[ComboSplitRule]:
    """Normalize optional raw combo split rules into ComboSplitRule objects."""
    if combo_rules is None:
        return []
    return parse_split_rules(list(combo_rules))


def split_combo_pr_rows(
    df: pd.DataFrame | None,
    combo_rules: Sequence[ComboSplitRule | dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame | None, bool]:
    """Split combo PR rows using config-driven rules; flag odd/indivisible quantities."""
    if df is None:
        return None, False
    if df.empty:
        return df.copy(), False

    rules = _resolve_combo_rules(combo_rules)
    if not rules:
        return df.copy(), False

    new_rows: list[pd.Series] = []
    has_indivisible = False

    for row_pos, (_, row) in enumerate(df.iterrows(), start=1):
        row_outputs, row_indivisible = _process_combo_row(row, row_pos, rules)
        new_rows.extend(row_outputs)
        has_indivisible = has_indivisible or row_indivisible

    return pd.DataFrame(new_rows).reset_index(drop=True), has_indivisible


def _compile_pr_key_pattern(key: str) -> re.Pattern[str]:
    """Compile a boundary-aware regex so base key '100' never matches '100-99' or '100_X'."""
    return re.compile(r"(?<![A-Za-z0-9_-])" + re.escape(key) + r"(?![A-Za-z0-9_-])", re.IGNORECASE)


def _has_warning_flag(row: pd.Series) -> bool:
    return str(row.get("Custom WBS Task", "")).startswith("⚠️") or str(
        row.get("Customer/Project", "")
    ).startswith("⚠️")


def _find_matching_pr_key(
    pr_val: str,
    compiled_rules: Sequence[tuple[str, re.Pattern[str]]],
) -> str | None:
    for key, pattern in compiled_rules:
        if pattern.search(pr_val):
            return key
    return None


def _can_apply_project_mappings(
    df: pd.DataFrame,
    mappings: Mapping[str, Mapping[str, str]] | None,
) -> bool:
    """Return True when df and mappings are both ready for PR mapping assignment."""
    if df.empty or "PR #" not in df.columns:
        return False
    return bool(mappings)


def _compile_pr_rules(
    mappings: Mapping[str, Mapping[str, str]],
) -> list[tuple[str, re.Pattern[str]]]:
    """Compile longest-key-first boundary-aware regex rules for non-empty mapping keys."""
    sorted_keys = sorted((k for k in mappings if k), key=len, reverse=True)
    return [(key, _compile_pr_key_pattern(key)) for key in sorted_keys]


def _resolve_pr_mapping(
    row: pd.Series,
    compiled_rules: Sequence[tuple[str, re.Pattern[str]]],
    mappings: Mapping[str, Mapping[str, str]],
) -> Mapping[str, str] | None:
    """Return the matching PR mapping entry for one row, or None when skipped or unmatched."""
    if _has_warning_flag(row):
        return None
    matched_key = _find_matching_pr_key(str(row.get("PR #", "")), compiled_rules)
    if matched_key is None:
        return None
    return mappings[matched_key]


def apply_project_mappings(
    df: pd.DataFrame | None,
    mappings: Mapping[str, Mapping[str, str]] | None = None,
) -> pd.DataFrame | None:
    """Apply longest-key-first hyphen-safe PR mappings without mutating df or overwriting ⚠️ flags."""
    if df is None:
        return None
    result = df.copy()
    if not _can_apply_project_mappings(result, mappings):
        return result

    assert mappings is not None
    compiled_rules = _compile_pr_rules(mappings)
    if not compiled_rules:
        return result

    for idx, row in result.iterrows():
        matched = _resolve_pr_mapping(row, compiled_rules, mappings)
        if matched is not None:
            result.at[idx, "Customer/Project"] = matched["Customer/Project"]
            result.at[idx, "Custom WBS Task"] = matched["Custom WBS Task"]

    return result


def apply_order_metadata(
    df: pd.DataFrame | None,
    *,
    po_number: str = "",
    expected_date: str | None = None,
) -> pd.DataFrame | None:
    """Apply Step 1 PO Number and Expected Date reactively without mutating df or re-calling AI."""
    if df is None:
        return None
    result = df.copy()
    if result.empty:
        return result

    cleaned_po = po_number.strip()
    if cleaned_po:
        result["PO"] = cleaned_po

    if expected_date and expected_date.strip():
        result["Expected Date"] = expected_date.strip()
    elif "Expected Date" in result.columns:
        result = result.drop(columns=["Expected Date"])

    return result


def process_order_dataframe(
    df: pd.DataFrame,
    *,
    mappings: Mapping[str, Mapping[str, str]] | None = None,
    combo_rules: Sequence[ComboSplitRule | dict[str, Any]] | None = None,
    expected_date: str | None = None,
) -> tuple[pd.DataFrame, bool]:
    """Run the canonical order-processing pipeline in strict deterministic order."""
    if df is None or df.empty:
        empty_df = pd.DataFrame(columns=NETSUITE_BASE_COLUMNS)
        if expected_date:
            empty_df["Expected Date"] = pd.Series(dtype="object")
        return empty_df, False

    result = df.copy()
    if expected_date:
        result["Expected Date"] = expected_date

    # 1. Coerce numeric columns
    result = coerce_numeric_columns(result)
    # 2. Consolidate split shipments FIRST (so split shipments of combo PRs merge before splitting)
    result = consolidate_split_items(result)
    # 3. Split combo PR rows SECOND
    result, has_indivisible = split_combo_pr_rows(result, combo_rules=combo_rules)
    assert result is not None
    # 4. Apply PR mappings
    result = apply_project_mappings(result, mappings=mappings)
    assert result is not None
    # 5. Recalculate amounts
    result = recalculate_amounts(result)
    return result, has_indivisible


def _coerce_quick_edit_value(column: str, raw_value: str) -> Any:
    if column in NUMERIC_COLUMNS:
        cleaned = str(raw_value).strip().replace(",", "").replace("$", "")
        try:
            return float(cleaned)
        except ValueError as exc:
            raise ValueError(
                f"Cannot set numeric column '{column}' to non-numeric value '{raw_value}'."
            ) from exc
    return raw_value


def apply_quick_edit(
    df: pd.DataFrame,
    cmd: QuickEditCommand,
    mappings: Mapping[str, Mapping[str, str]] | None = None,
) -> pd.DataFrame:
    """Apply a validated QuickEditCommand safely, then recalculate amounts and PR mappings."""
    result = df.copy()
    if cmd.target_column not in result.columns:
        raise ValueError(f"Column '{cmd.target_column}' not found.")

    typed_value = _coerce_quick_edit_value(cmd.target_column, cmd.new_value)

    if cmd.search_keyword.strip().upper() == "ALL":
        result[cmd.target_column] = typed_value
    else:
        if cmd.filter_column not in result.columns:
            raise ValueError(f"Filter column '{cmd.filter_column}' not found.")
        series = result[cmd.filter_column].astype(str)
        if cmd.exact_match:
            mask = series.str.strip().str.lower() == cmd.search_keyword.strip().lower()
        else:
            mask = series.str.contains(
                cmd.search_keyword,
                case=False,
                na=False,
                regex=False,
            )
        result.loc[mask, cmd.target_column] = typed_value

    result = recalculate_amounts(result)
    result = apply_project_mappings(result, mappings=mappings)
    assert result is not None
    return result


def build_pr_regex(mapping_keys: Iterable[str]) -> str:
    """Build an escaped, boundary-aware regex for matching PR mapping keys."""
    escaped = [re.escape(k) for k in sorted((k for k in mapping_keys if k), key=len, reverse=True)]
    if not escaped:
        return ""
    return r"(?<![A-Za-z0-9_-])(?:" + "|".join(escaped) + r")(?![A-Za-z0-9_-])"


def find_unmapped_pr_rows(df: pd.DataFrame, mapping_keys: Iterable[str]) -> pd.DataFrame:
    """Return rows whose PR # does not match any configured mapping key."""
    if df is None or df.empty or "PR #" not in df.columns:
        return pd.DataFrame()
    pr_pattern = build_pr_regex(mapping_keys)
    if not pr_pattern:
        return pd.DataFrame()
    return df[~df["PR #"].astype(str).str.contains(pr_pattern, case=False, na=False, regex=True)]


def extract_unmapped_pr_values(df: pd.DataFrame, mapping_keys: Iterable[str]) -> list[str]:
    """Return sorted unique non-empty PR # values that did not match any configured mapping key."""
    unmapped = find_unmapped_pr_rows(df, mapping_keys)
    if unmapped.empty or "PR #" not in unmapped.columns:
        return []
    values = {_clean_key_str(val) for val in unmapped["PR #"].tolist() if _clean_key_str(val)}
    return sorted(values)


def _make_issue(level: str, code: str, message: str, row_count: int) -> dict[str, Any]:
    return {"level": level, "code": code, "message": message, "row_count": row_count}


def _check_indivisible_splits(df: pd.DataFrame) -> dict[str, Any] | None:
    if "Customer/Project" not in df.columns and "Custom WBS Task" not in df.columns:
        return None
    cp_flag = (
        df["Customer/Project"].astype(str).str.startswith("⚠️")
        if "Customer/Project" in df.columns
        else pd.Series(False, index=df.index)
    )
    wbs_flag = (
        df["Custom WBS Task"].astype(str).str.startswith("⚠️")
        if "Custom WBS Task" in df.columns
        else pd.Series(False, index=df.index)
    )
    flagged_count = int((cp_flag | wbs_flag).sum())
    if flagged_count <= 0:
        return None
    return _make_issue(
        "error",
        "indivisible_split",
        f"{flagged_count} row(s) require manual combo-PR split adjustment.",
        flagged_count,
    )


def _check_zero_cost_rows(df: pd.DataFrame) -> dict[str, Any] | None:
    if "Cost Price" not in df.columns:
        return None
    costs = pd.to_numeric(df["Cost Price"], errors="coerce").fillna(0.0)
    zero_cost_count = int((costs <= 0.0).sum())
    if zero_cost_count <= 0:
        return None
    return _make_issue(
        "warning",
        "zero_cost_rows",
        f"{zero_cost_count} row(s) have a $0.00 (or negative) Cost Price.",
        zero_cost_count,
    )


def _check_nonpositive_qty_rows(df: pd.DataFrame) -> dict[str, Any] | None:
    if "Qty" not in df.columns:
        return None
    qtys = pd.to_numeric(df["Qty"], errors="coerce").fillna(0.0)
    bad_qty_count = int((qtys <= 0.0).sum())
    if bad_qty_count <= 0:
        return None
    return _make_issue(
        "warning",
        "nonpositive_qty_rows",
        f"{bad_qty_count} row(s) have a zero or negative Qty.",
        bad_qty_count,
    )


def _check_blank_mpns(df: pd.DataFrame) -> dict[str, Any] | None:
    if "Manufacturer Part Number" not in df.columns:
        return None
    blank_mpn_count = int(
        df["Manufacturer Part Number"].apply(lambda v: not _clean_key_str(v)).sum()
    )
    if blank_mpn_count <= 0:
        return None
    return _make_issue(
        "warning",
        "blank_mpn",
        f"{blank_mpn_count} row(s) are missing a Manufacturer Part Number.",
        blank_mpn_count,
    )


def _check_missing_po(df: pd.DataFrame, po_number: str) -> dict[str, Any] | None:
    if "PO" not in df.columns or po_number.strip():
        return None
    blank_po_count = int(df["PO"].apply(lambda v: not _clean_key_str(v)).sum())
    if blank_po_count <= 0:
        return None
    return _make_issue(
        "warning",
        "missing_po",
        f"PO Number is blank on {blank_po_count} row(s) — add it in Step 1 if required.",
        blank_po_count,
    )


def _check_unmapped_prs(
    df: pd.DataFrame,
    mappings: Mapping[str, Mapping[str, str]] | None,
) -> dict[str, Any] | None:
    if not mappings:
        return None
    unmapped_rows = find_unmapped_pr_rows(df, mappings.keys())
    if unmapped_rows.empty:
        return None
    unmapped_vals = extract_unmapped_pr_values(df, mappings.keys())
    sample = ", ".join(unmapped_vals[:4])
    suffix = f" ({sample})" if sample else ""
    return _make_issue(
        "warning",
        "unmapped_pr",
        f"{len(unmapped_rows)} row(s) have unrecognized or blank PR # values{suffix}.",
        len(unmapped_rows),
    )


def _check_duplicate_mpns(df: pd.DataFrame) -> dict[str, Any] | None:
    if "Manufacturer Part Number" not in df.columns:
        return None
    clean_mpns = df["Manufacturer Part Number"].apply(_clean_key_str)
    dup_counts = clean_mpns[clean_mpns != ""].value_counts()
    dup_mpns = dup_counts[dup_counts > 1]
    if dup_mpns.empty:
        return None
    return _make_issue(
        "warning",
        "duplicate_mpn",
        (
            f"{len(dup_mpns)} Manufacturer Part Number(s) appear on multiple rows "
            "(e.g., differing unit price or PR #)."
        ),
        int(dup_mpns.sum()),
    )


def validate_export_dataframe(
    df: pd.DataFrame | None,
    *,
    po_number: str = "",
    mappings: Mapping[str, Mapping[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Run deterministic NetSuite pre-export sanity checks and return structured issues."""
    if df is None or df.empty:
        return [_make_issue("error", "empty_order", "Order contains no line items to export.", 0)]

    checks = (
        _check_indivisible_splits(df),
        _check_zero_cost_rows(df),
        _check_nonpositive_qty_rows(df),
        _check_blank_mpns(df),
        _check_missing_po(df, po_number),
        _check_unmapped_prs(df, mappings),
        _check_duplicate_mpns(df),
    )
    return [issue for issue in checks if issue is not None]


def sanitize_dataframe(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Neutralize spreadsheet formula injection in string cells idempotently."""
    if df is None or df.empty:
        return df.copy() if df is not None else None

    def sanitize_cell(val: Any) -> Any:
        if isinstance(val, str):
            cleaned_val = val.lstrip(_LEADING_STRIP_CHARS)
            if cleaned_val.startswith(FORMULA_PREFIXES):
                return f" {cleaned_val}"
        return val

    if hasattr(df, "map"):
        return df.map(sanitize_cell)
    return df.applymap(sanitize_cell)


def sanitize_filename_prefix(raw: str | None) -> str:
    """Strip path traversal/separators and unsafe characters; fall back to 'Order'."""
    if not raw:
        return "Order"
    cleaned = str(raw).replace("..", "")
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", cleaned)
    return cleaned if cleaned else "Order"
