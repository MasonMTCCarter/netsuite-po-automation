"""Pure, deterministic DataFrame transformation pipeline for NetSuite PO imports."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import pandas as pd

from netsuite_po.config import parse_combo_splits
from netsuite_po.schemas import NETSUITE_BASE_COLUMNS, ComboSplitRule, QuickEditCommand

FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
NUMERIC_COLUMNS = ("Qty", "Cost Price", "Amount", "Confidence Score")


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
        result["Amount"] = (qty * cost).round(2)
    return result


def _clean_key_str(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip()


def consolidate_split_items(df: pd.DataFrame) -> pd.DataFrame:
    """Merge split-shipment rows only when Line Item and MPN are non-empty and Cost Price & PR # match."""
    if df is None or df.empty:
        return df.copy() if df is not None else pd.DataFrame(columns=NETSUITE_BASE_COLUMNS)

    required = {"Line Item", "Manufacturer Part Number"}
    if not required.issubset(df.columns):
        return df.copy()

    work = coerce_numeric_columns(df)
    original_cols = list(work.columns)

    merged_rows: list[dict[str, Any]] = []
    key_to_idx: dict[tuple[str, str, float, str], int] = {}

    for _, row in work.iterrows():
        line_item = _clean_key_str(row.get("Line Item"))
        mpn = _clean_key_str(row.get("Manufacturer Part Number"))

        # Never merge blank Line Item or blank Manufacturer Part Number rows.
        if not line_item or not mpn:
            merged_rows.append(row.to_dict())
            continue

        cost_price = round(float(row.get("Cost Price", 0.0)), 6)
        pr_val = _clean_key_str(row.get("PR #", ""))
        merge_key = (line_item, mpn, cost_price, pr_val)

        if merge_key in key_to_idx:
            existing = merged_rows[key_to_idx[merge_key]]
            existing["Qty"] = float(existing.get("Qty", 0.0)) + float(row.get("Qty", 0.0))
            existing["Amount"] = round(
                float(existing.get("Amount", 0.0)) + float(row.get("Amount", 0.0)),
                2,
            )
            if "Confidence Score" in existing and "Confidence Score" in row:
                existing["Confidence Score"] = min(
                    float(existing["Confidence Score"]),
                    float(row["Confidence Score"]),
                )
        else:
            key_to_idx[merge_key] = len(merged_rows)
            merged_rows.append(row.to_dict())

    return pd.DataFrame(merged_rows, columns=original_cols).reset_index(drop=True)


def split_combo_pr_rows(
    df: pd.DataFrame | None,
    combo_rules: Sequence[ComboSplitRule | dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame | None, bool]:
    """Split combo PR rows using config-driven rules; flag odd/indivisible quantities."""
    if df is None or df.empty:
        return (df.copy() if df is not None else None), False

    rules = parse_combo_splits(list(combo_rules) if combo_rules is not None else [])
    if not rules:
        return df.copy(), False

    new_rows: list[pd.Series] = []
    has_indivisible = False

    for row_pos, (_, row) in enumerate(df.iterrows(), start=1):
        pr_str = str(row.get("PR #", ""))
        matched_pattern: str | None = None
        matched_targets: list[str] | None = None

        for rule in rules:
            for pattern in rule.patterns:
                if pattern in pr_str:
                    matched_pattern = pattern
                    matched_targets = rule.targets
                    break
            if matched_pattern:
                break

        if matched_pattern and matched_targets:
            qty_val = float(row.get("Qty", 1.0))
            cost_val = float(row.get("Cost Price", 0.0))
            divisor = len(matched_targets)

            if qty_val > 0 and qty_val % divisor == 0:
                split_qty = int(qty_val / divisor)
                split_amount = round(float(split_qty) * cost_val, 2)

                line_base = str(row.get("Line Item", row_pos))
                clean_digits = "".join(c for c in line_base if c.isdigit())
                base_number = clean_digits if clean_digits else str(row_pos)

                for idx_t, target_pr in enumerate(matched_targets):
                    suffix = chr(ord("A") + idx_t)
                    split_row = row.copy()
                    split_row["Line Item"] = f"{base_number}{suffix}"
                    split_row["PR #"] = pr_str.replace(matched_pattern, target_pr)
                    split_row["Qty"] = split_qty
                    split_row["Amount"] = split_amount
                    new_rows.append(split_row)
            else:
                has_indivisible = True
                row_copy = row.copy()
                row_copy["Confidence Score"] = 0.0
                row_copy["Customer/Project"] = "⚠️ MANUAL SPLIT REQ"
                row_copy["Custom WBS Task"] = "⚠️ MANUAL SPLIT REQ"
                new_rows.append(row_copy)
        else:
            new_rows.append(row.copy())

    return pd.DataFrame(new_rows).reset_index(drop=True), has_indivisible


def _compile_pr_key_pattern(key: str) -> re.Pattern[str]:
    """Compile a hyphen-aware boundary regex so base key '100' never matches '100-99'."""
    return re.compile(r"(?<![A-Za-z0-9-])" + re.escape(key) + r"(?![A-Za-z0-9-])", re.IGNORECASE)


def apply_pr_mappings(
    df: pd.DataFrame | None,
    mappings: Mapping[str, Mapping[str, str]] | None = None,
) -> pd.DataFrame | None:
    """Apply longest-key-first hyphen-safe PR mappings without mutating df or overwriting ⚠️ flags."""
    if df is None:
        return None
    result = df.copy()
    if result.empty or "PR #" not in result.columns or not mappings:
        return result

    sorted_keys = sorted((k for k in mappings if k), key=len, reverse=True)
    if not sorted_keys:
        return result

    compiled_rules = [(key, _compile_pr_key_pattern(key)) for key in sorted_keys]

    for idx, row in result.iterrows():
        if str(row.get("Custom WBS Task", "")).startswith("⚠️") or str(
            row.get("Customer/Project", "")
        ).startswith("⚠️"):
            continue

        pr_val = str(row.get("PR #", ""))
        for key, pattern in compiled_rules:
            if pattern.search(pr_val):
                result.at[idx, "Customer/Project"] = mappings[key]["Customer/Project"]
                result.at[idx, "Custom WBS Task"] = mappings[key]["Custom WBS Task"]
                break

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
    result = apply_pr_mappings(result, mappings=mappings)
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
    result = apply_pr_mappings(result, mappings=mappings)
    assert result is not None
    return result


def build_pr_regex(mapping_keys: Iterable[str]) -> str:
    """Build an escaped, hyphen-aware boundary regex for matching PR mapping keys."""
    escaped = [re.escape(k) for k in sorted((k for k in mapping_keys if k), key=len, reverse=True)]
    if not escaped:
        return ""
    return r"(?<![A-Za-z0-9-])(?:" + "|".join(escaped) + r")(?![A-Za-z0-9-])"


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


def validate_export_dataframe(
    df: pd.DataFrame | None,
    *,
    po_number: str = "",
    mappings: Mapping[str, Mapping[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Run deterministic NetSuite pre-export sanity checks and return structured issues."""
    if df is None or df.empty:
        return [
            {
                "level": "error",
                "code": "empty_order",
                "message": "Order contains no line items to export.",
                "row_count": 0,
            }
        ]

    issues: list[dict[str, Any]] = []

    # 1. Indivisible combo split flags
    if "Customer/Project" in df.columns or "Custom WBS Task" in df.columns:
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
        if flagged_count > 0:
            issues.append(
                {
                    "level": "error",
                    "code": "indivisible_split",
                    "message": f"{flagged_count} row(s) require manual combo-PR split adjustment.",
                    "row_count": flagged_count,
                }
            )

    # 2. Zero or negative Cost Price rows
    if "Cost Price" in df.columns:
        costs = pd.to_numeric(df["Cost Price"], errors="coerce").fillna(0.0)
        zero_cost_count = int((costs <= 0.0).sum())
        if zero_cost_count > 0:
            issues.append(
                {
                    "level": "warning",
                    "code": "zero_cost_rows",
                    "message": f"{zero_cost_count} row(s) have a $0.00 (or negative) Cost Price.",
                    "row_count": zero_cost_count,
                }
            )

    # 3. Blank Manufacturer Part Number
    if "Manufacturer Part Number" in df.columns:
        blank_mpn_count = int(
            df["Manufacturer Part Number"].apply(lambda v: not _clean_key_str(v)).sum()
        )
        if blank_mpn_count > 0:
            issues.append(
                {
                    "level": "warning",
                    "code": "blank_mpn",
                    "message": f"{blank_mpn_count} row(s) are missing a Manufacturer Part Number.",
                    "row_count": blank_mpn_count,
                }
            )

    # 4. Missing PO Number
    if "PO" in df.columns:
        blank_po_count = int(df["PO"].apply(lambda v: not _clean_key_str(v)).sum())
        if not po_number.strip() and blank_po_count > 0:
            issues.append(
                {
                    "level": "warning",
                    "code": "missing_po",
                    "message": f"PO Number is blank on {blank_po_count} row(s) — add it in Step 1 if required.",
                    "row_count": blank_po_count,
                }
            )

    # 5. Unmapped PR # values
    if mappings:
        unmapped_rows = find_unmapped_pr_rows(df, mappings.keys())
        if not unmapped_rows.empty:
            unmapped_vals = extract_unmapped_pr_values(df, mappings.keys())
            sample = ", ".join(unmapped_vals[:4])
            suffix = f" ({sample})" if sample else ""
            issues.append(
                {
                    "level": "warning",
                    "code": "unmapped_pr",
                    "message": f"{len(unmapped_rows)} row(s) have unrecognized or blank PR # values{suffix}.",
                    "row_count": len(unmapped_rows),
                }
            )

    # 6. Duplicate non-blank MPNs (sanity check for unmerged lines)
    if "Manufacturer Part Number" in df.columns:
        clean_mpns = df["Manufacturer Part Number"].apply(_clean_key_str)
        non_blank = clean_mpns[clean_mpns != ""]
        dup_counts = non_blank.value_counts()
        dup_mpns = dup_counts[dup_counts > 1]
        if not dup_mpns.empty:
            issues.append(
                {
                    "level": "warning",
                    "code": "duplicate_mpn",
                    "message": (
                        f"{len(dup_mpns)} Manufacturer Part Number(s) appear on multiple rows "
                        "(e.g., differing unit price or PR #)."
                    ),
                    "row_count": int(dup_mpns.sum()),
                }
            )

    return issues


def sanitize_dataframe(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Neutralize spreadsheet formula injection in string cells idempotently."""
    if df is None or df.empty:
        return df.copy() if df is not None else None

    def sanitize_cell(val: Any) -> Any:
        if isinstance(val, str):
            cleaned_val = val.lstrip(" ")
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
