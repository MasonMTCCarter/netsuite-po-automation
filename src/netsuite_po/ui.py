"""Streamlit UI rendering helpers for the NetSuite PO Import Generator."""

from __future__ import annotations

import base64
import io
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from netsuite_po.config import AppSettings
from netsuite_po.gemini_client import GeminiClient, GeminiFallbackExhaustedError
from netsuite_po.rate_limit import DailyRateLimiter, check_and_consume_quota
from netsuite_po.sample_data import (
    SAMPLE_ORDER_QUOTE,
    SAMPLE_PO_NUMBER,
    SAMPLE_QUICK_EDITS,
    get_sample_expected_date,
    match_sample_quick_edit_cache,
)
from netsuite_po.storage import save_project_mappings
from netsuite_po.styles import (
    BASE_CSS,
    LIGHT_VARS,
    get_theme_css,
)
from netsuite_po.transforms import (
    apply_order_metadata,
    apply_project_mappings,
    apply_quick_edit,
    extract_unmapped_pr_values,
    recalculate_amounts,
    sanitize_dataframe,
    sanitize_filename_prefix,
    validate_export_dataframe,
)

__all__ = [
    "BASE_CSS",
    "LIGHT_VARS",
    "Step3Context",
    "_drop_blank_editor_rows",
    "_has_pending_editor_changes",
    "_parse_mappings_editor_df",
    "build_header_html",
    "get_base64_image",
    "render_config_expander",
    "render_demo_banner",
    "render_footer",
    "render_progress_stepper",
    "render_session_export_history",
    "render_step1_po_details",
    "render_step2_order_input",
    "render_step3_results",
    "render_theme_and_header",
]


@dataclass(frozen=True)
class Step3Context:
    """Bundled configuration and callbacks for Step 3 review and export."""

    gemini_client: GeminiClient
    po_number: str
    debug_mode: bool
    on_clear: Callable[[], None]
    expected_date: str | None = None
    settings: AppSettings | None = None
    mappings_path: Path | None = None
    daily_limiter: DailyRateLimiter | None = None


@st.cache_data(show_spinner=False)
def get_base64_image(image_path: str) -> str:
    """Encode a local PNG asset as a base64 data URI (cached across reruns)."""
    path = Path(image_path)
    if path.exists():
        encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"
    return ""


PUBLIC_REPO_URL = "https://github.com/MasonMTCCarter/netsuite-po-automation"


def _render_toolbar() -> None:
    """Render top quick-guide popover and public GitHub repository link."""
    col_guide, col_repo, _ = st.columns([1.9, 2.0, 6.1], vertical_alignment="center")
    with col_guide:
        with st.popover("Quick Guide", width="stretch"):
            st.markdown(
                """
1. Enter a **PO Number** and **Expected Date** in Step 1 (or click **Load Sample Quote** in Step 2).
2. Upload a **PDF, Image, Excel, or CSV** or paste raw order text in Step 2.
3. Click **Process Order & Generate CSV**, review any pre-export checks, and download.
"""
            )
    with col_repo:
        st.link_button("GitHub Repo", PUBLIC_REPO_URL, width="stretch")


def render_theme_and_header(logo_path: Path) -> None:
    """Render light-mode CSS, quick-guide toolbar, and application header."""
    _render_toolbar()
    st.markdown(get_theme_css(), unsafe_allow_html=True)
    logo_src = get_base64_image(str(logo_path))
    st.markdown(build_header_html(logo_src), unsafe_allow_html=True)


def render_demo_banner() -> None:
    """Render a compact 1-line quick-start callout before results are generated."""
    if st.session_state.get("processed_df") is not None:
        return
    st.info(
        "**Try it in 15 seconds:** Click **Load Sample Quote** in Step 2, then "
        "**Process Order & Generate CSV** to test AI extraction, combo PR splitting, "
        "and NetSuite pre-export checks."
    )


def render_footer() -> None:
    """Render subtle attribution footer with GitHub link at the bottom of the app."""
    st.caption(
        f"NetSuite PO Import Generator · Built by Mason Carter · "
        f"[GitHub Repository]({PUBLIC_REPO_URL}) · "
        "Public Interactive Demo (ephemeral session — no uploaded files are stored)"
    )


def build_header_html(logo_src: str = "") -> str:
    """Build single-line zero-indentation hero header HTML so CommonMark never parses code blocks."""
    logo_html = (
        f'<div class="po-logo-wrap"><img src="{logo_src}" alt="Company Logo"></div>'
        if logo_src
        else ""
    )
    return (
        '<div class="po-header">'
        '<div class="po-header-inner">'
        "<div>"
        '<div class="po-eyebrow"><span>PROCUREMENT UTILITY</span></div>'
        "<h1>NetSuite PO Import Generator</h1>"
        "<p>Convert vendor quotes, confirmations, and spreadsheets into NetSuite-ready CSV imports</p>"
        "</div>"
        f"{logo_html}"
        "</div>"
        "</div>"
    )


def render_progress_stepper(*, has_order_input: bool, has_results: bool) -> None:
    """Render a compact 3-step horizontal workflow progress bar."""
    if has_results:
        s1, s2, s3 = "done", "done", "active"
    elif has_order_input:
        s1, s2, s3 = "done", "active", ""
    else:
        s1, s2, s3 = "active", "", ""

    st.markdown(
        '<div class="po-stepper" aria-label="Workflow Progress">'
        f'<div class="po-step {s1}"><span class="po-step-num">1</span> PO Details</div>'
        f'<div class="po-step {s2}"><span class="po-step-num">2</span> Order Input</div>'
        f'<div class="po-step {s3}"><span class="po-step-num">3</span> Review &amp; Export</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def _clean_mapping_cell(value: Any) -> str:
    if pd.isna(value):
        return ""
    cleaned = str(value).strip()
    return "" if cleaned.lower() == "nan" else cleaned


def _is_valid_mapping_entry(kw: str, cp: str, wbs: str) -> bool:
    """Return True when all three PR mapping fields are non-empty."""
    return all((kw, cp, wbs))


def _parse_mappings_editor_df(edited_df: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Extract valid PR mapping entries from the Manage Mappings data editor DataFrame."""
    new_mappings: dict[str, dict[str, str]] = {}
    for _, row in edited_df.iterrows():
        kw = _clean_mapping_cell(row.get("PR Keyword"))
        cp = _clean_mapping_cell(row.get("Customer/Project"))
        wbs = _clean_mapping_cell(row.get("Custom WBS Task"))
        if _is_valid_mapping_entry(kw, cp, wbs):
            new_mappings[kw] = {"Customer/Project": cp, "Custom WBS Task": wbs}
    return new_mappings


def _persist_project_mappings(
    new_mappings: dict[str, dict[str, str]],
    *,
    settings: AppSettings,
    mappings_path: Path,
) -> bool:
    """Save PR mappings to session state, and persist to disk/GitHub only when configured."""
    st.session_state.project_mappings = new_mappings
    if settings.github_config is None and not mappings_path.exists():
        # Demo mode: keep visitor edits isolated to this browser session.
        st.session_state.mapping_version = st.session_state.get("mapping_version", 0) + 1
        return True

    ok, err = save_project_mappings(
        new_mappings,
        local_path=mappings_path,
        config=settings.github_config,
    )
    if ok:
        st.session_state.mapping_version = st.session_state.get("mapping_version", 0) + 1
        return True
    if err:
        st.error(err)
    return False


def _render_mappings_tab(settings: AppSettings, mappings_path: Path) -> None:
    """Render the Manage Mappings editor and save handler inside the config expander."""
    if settings.github_config is not None:
        st.markdown("Add, remove, or edit keyword mappings. Click **Save** to sync with GitHub.")
    else:
        st.markdown(
            "Loaded from example mappings (`project_mappings.example.json`). "
            "Edits apply to your current session only."
        )
    current_map_data = [
        {
            "PR Keyword": k,
            "Customer/Project": v.get("Customer/Project", ""),
            "Custom WBS Task": v.get("Custom WBS Task", ""),
        }
        for k, v in st.session_state.project_mappings.items()
    ]
    mappings_df = pd.DataFrame(
        current_map_data,
        columns=["PR Keyword", "Customer/Project", "Custom WBS Task"],
    )
    edited_mappings_df = st.data_editor(
        mappings_df,
        num_rows="dynamic",
        width="stretch",
        key=f"mappings_editor_{st.session_state.mapping_version}",
    )

    if not st.button("Save Changes", type="primary", width="stretch"):
        return

    new_mappings = _parse_mappings_editor_df(edited_mappings_df)
    if not new_mappings:
        st.error("⚠️ No valid mapping rows detected to save.")
        return

    if _persist_project_mappings(new_mappings, settings=settings, mappings_path=mappings_path):
        toast_msg = (
            "Mappings updated and synced!"
            if settings.github_config is not None
            else "Mappings updated for this session!"
        )
        st.toast(toast_msg, icon="✅")


def render_config_expander(
    settings: AppSettings,
    mappings_path: Path,
    on_clear: Callable[[], None],
) -> str:
    """Render Special Instructions & Manage Mappings tabs; return custom instructions text."""
    with st.expander("Configuration & Settings", expanded=False):
        tab1, tab2 = st.tabs(["📝 Special Instructions", "🛠️ Manage Mappings"])

        with tab1:
            st.markdown(
                "💡 *Note: Updating the PR # column will automatically recalculate "
                "Customer/Project and WBS Task.*"
            )
            custom_instructions = st.text_area(
                "Additional rules for this order:",
                placeholder="e.g. Convert all instances of 200 to 100-2 in PR #",
                height=80,
                on_change=on_clear,
            )

        with tab2:
            _render_mappings_tab(settings, mappings_path)

    return custom_instructions


UPLOAD_INPUT_OPTION = "📁 Upload File (PDF, Image, Excel, CSV)"
TEXT_INPUT_OPTION = "📋 Copy & Paste Order Text"


def _notify_step1_metadata_updated() -> None:
    """Fire a contextual toast when Step 1 metadata is edited while Step 3 is active."""
    if st.session_state.get("processed_df") is not None:
        st.toast("Order metadata updated in Step 3.", icon="✅")


def _load_sample_quote(on_clear: Callable[[], None]) -> None:
    """Populate Step 1 and Step 2 with the full-feature demo vendor quote."""
    on_clear()
    st.session_state["po_number_input"] = SAMPLE_PO_NUMBER
    st.session_state["expected_date_input"] = get_sample_expected_date()
    st.session_state["order_input_type"] = TEXT_INPUT_OPTION
    st.session_state["order_text_input"] = SAMPLE_ORDER_QUOTE
    st.session_state["sample_quote_loaded_toast"] = True


def render_step1_po_details(
    on_clear: Callable[[], None] | None = None,
) -> tuple[str, date | None]:
    """Render compact 2-column Step 1 PO Number and Expected Date inputs with contextual edit toast."""
    _ = on_clear  # Retained as optional parameter for backwards compatibility.
    with st.container(border=True, key="po_card_step1"):
        st.subheader("Step 1 · PO Details")
        col_po, col_date = st.columns(2)
        with col_po:
            po_number = st.text_input(
                "PO Number (Optional)",
                placeholder="Example: PO1001",
                help="Enter or update the Purchase Order number anytime — updates Step 3 live without re-running AI.",
                key="po_number_input",
                on_change=_notify_step1_metadata_updated,
            )
        with col_date:
            expected_date = st.date_input(
                "Expected Date (Optional)",
                value=None,
                help="Select or update the expected date anytime — updates Step 3 live without re-running AI.",
                key="expected_date_input",
                on_change=_notify_step1_metadata_updated,
            )
    return po_number, expected_date


def render_step2_order_input(on_clear: Callable[[], None]) -> tuple[str, Any, str]:
    """Render Step 2 file uploader or text area, plus one-click Load Sample Quote button."""
    uploaded_file_obj = None
    text_input = ""
    if st.session_state.pop("sample_quote_loaded_toast", False):
        st.toast(
            "Sample vendor quote loaded! Click 'Process Order & Generate CSV' to try it.",
            icon="📄",
        )
    with st.container(border=True, key="po_card_step2"):
        header_col, sample_col = st.columns([3, 1.35])
        with header_col:
            st.subheader("Step 2 · Order Source")
        with sample_col:
            st.button(
                "Load Sample Quote",
                on_click=_load_sample_quote,
                args=(on_clear,),
                help=(
                    "Load a realistic demo vendor quote showcasing PR/WBS auto-mapping, "
                    "combo PR splitting, split-shipment consolidation, math evaluation, "
                    "shipping/tax exclusion, and unmapped PR quick-add."
                ),
                width="stretch",
            )
        input_type = st.radio(
            "Choose how you want to provide order details:",
            [UPLOAD_INPUT_OPTION, TEXT_INPUT_OPTION],
            horizontal=True,
            key="order_input_type",
            on_change=on_clear,
        )
        if input_type == UPLOAD_INPUT_OPTION:
            uploaded_file_obj = st.file_uploader(
                "Upload file",
                type=["pdf", "png", "jpg", "jpeg", "xlsx", "xls", "csv"],
                help="Supports PDF invoices, screenshots/images, and quote spreadsheets.",
                on_change=on_clear,
            )
        else:
            text_input = st.text_area(
                "Paste order details here:",
                height=140,
                placeholder="Paste raw order text or copy-pasted invoice content here...",
                key="order_text_input",
                on_change=on_clear,
            )
    return input_type, uploaded_file_obj, text_input


def _style_low_confidence(row: pd.Series) -> list[str]:
    try:
        if float(row.get("Confidence Score", 1.0)) < 0.8:
            return ["background-color: rgba(255, 99, 71, 0.4)"] * len(row)
    except (ValueError, TypeError):
        pass
    return [""] * len(row)


def _render_validation_checklist(issues: list[dict[str, Any]]) -> None:
    """Render compact NetSuite pre-export validation status above the download button."""
    if not issues:
        st.success("✅ **Pre-Export Check Passed:** Ready for NetSuite CSV import.")
        return

    errors = [issue for issue in issues if issue["level"] == "error"]
    warnings = [issue for issue in issues if issue["level"] != "error"]

    if errors:
        st.error(
            "🛑 **Action Required Before Export:** "
            + " | ".join(issue["message"] for issue in errors)
        )
    if warnings:
        with st.expander(
            f"⚠️ NetSuite Pre-Export Checks ({len(warnings)} warning(s))",
            expanded=True,
        ):
            for issue in warnings:
                st.markdown(f"- {issue['message']}")


def _render_inline_pr_form(unmapped_values: list[str]) -> tuple[bool, str, str, str]:
    """Render the inline PR quick-add form and return (submitted, keyword, customer_project, wbs)."""
    with st.form("inline_pr_quick_add_form", clear_on_submit=True):
        col_pr, col_kw = st.columns(2)
        with col_pr:
            selected_pr = st.selectbox("Unmapped PR #", options=unmapped_values)
        with col_kw:
            custom_kw = st.text_input(
                "Keyword to match (optional override)",
                value="",
                placeholder=f"Defaults to '{selected_pr}'",
            )
        col_cp, col_wbs = st.columns(2)
        with col_cp:
            new_cp = st.text_input("Customer/Project", placeholder="e.g., Client : Project Name")
        with col_wbs:
            new_wbs = st.text_input("Custom WBS Task", placeholder="e.g., 100-1 Fabrication")

        submitted = st.form_submit_button(
            "💾 Save & Apply Mapping", type="primary", width="stretch"
        )

    kw = custom_kw.strip() or selected_pr.strip()
    return submitted, kw, new_cp.strip(), new_wbs.strip()


def _can_quick_add_pr_mapping(unmapped_values: list[str], ctx: Step3Context) -> bool:
    """Return True when inline PR quick-add can be rendered with persistence targets."""
    if not unmapped_values:
        return False
    return ctx.settings is not None and ctx.mappings_path is not None


def _apply_inline_pr_update(
    kw: str,
    updated_mappings: dict[str, dict[str, str]],
    live_df: pd.DataFrame,
) -> None:
    """Re-apply updated PR mappings to live data, bump editor version, notify, and rerun."""
    remapped = apply_project_mappings(live_df, updated_mappings)
    if remapped is not None:
        st.session_state.processed_df = recalculate_amounts(remapped)
    st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
    st.toast(f"Mapping '{kw}' saved and applied!", icon="✅")
    st.rerun()


def _save_and_apply_inline_pr_mapping(
    entry: tuple[str, str, str],
    live_df: pd.DataFrame,
    ctx: Step3Context,
) -> None:
    """Validate, persist, and immediately apply a new PR mapping from Step 3."""
    kw, cp, wbs = entry
    if not _is_valid_mapping_entry(kw, cp, wbs):
        st.error("⚠️ Please provide PR Keyword, Customer/Project, and Custom WBS Task.")
        return
    if ctx.settings is None or ctx.mappings_path is None:
        return

    updated_mappings = {
        **st.session_state.project_mappings,
        kw: {"Customer/Project": cp, "Custom WBS Task": wbs},
    }
    if not _persist_project_mappings(
        updated_mappings, settings=ctx.settings, mappings_path=ctx.mappings_path
    ):
        return
    _apply_inline_pr_update(kw, updated_mappings, live_df)


def _render_inline_pr_quick_add(
    unmapped_values: list[str],
    live_df: pd.DataFrame,
    ctx: Step3Context,
) -> None:
    """Allow users to map unrecognized PR # values directly inside Step 3 without re-running AI."""
    if not _can_quick_add_pr_mapping(unmapped_values, ctx):
        return

    with st.expander(
        f"➕ Quick-Add Unmapped PR Mapping ({len(unmapped_values)} unrecognized)",
        expanded=False,
    ):
        submitted, kw, cp, wbs = _render_inline_pr_form(unmapped_values)
        if not submitted:
            return
        _save_and_apply_inline_pr_mapping((kw, cp, wbs), live_df, ctx)


def _has_pending_editor_changes(editor_state: Any) -> bool:
    """Return True when st.data_editor state contains uncommitted row edits, additions, or deletions."""
    if not isinstance(editor_state, dict):
        return False
    return bool(
        editor_state.get("edited_rows")
        or editor_state.get("added_rows")
        or editor_state.get("deleted_rows")
    )


def _render_debug_output(debug_mode: bool) -> None:
    if not debug_mode or not st.session_state.raw_ai_output:
        return
    with st.expander("Debug Mode: Raw AI API Output", expanded=True):
        fallback_notes = st.session_state.get("fallback_notes", [])
        if fallback_notes:
            st.caption("Fallback chain notes: " + " → ".join(fallback_notes))
        st.json(st.session_state.raw_ai_output)


def _execute_quick_edit(
    edit_prompt: str,
    synced_df: pd.DataFrame,
    gemini_client: GeminiClient,
    daily_limiter: DailyRateLimiter | None,
) -> None:
    """Check quota, invoke Gemini quick-edit parser (or sample cache), and apply the table edit."""
    cached_edit = match_sample_quick_edit_cache(edit_prompt, list(synced_df.columns))
    if cached_edit is not None:
        cmd, _model_used = cached_edit
        updated_df = apply_quick_edit(synced_df, cmd, st.session_state.project_mappings)
        st.session_state.processed_df = updated_df
        st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
        st.rerun(scope="fragment")
        return

    allowed, limit_msg = check_and_consume_quota(
        st.session_state,
        daily_limiter,
        action="quick_edit",
    )
    if not allowed:
        st.warning(f"⏳ {limit_msg}")
        return

    with st.spinner("Applying AI Quick Edit..."):
        try:
            cmd, _model_used = gemini_client.parse_quick_edit(
                edit_prompt,
                list(synced_df.columns),
            )
            updated_df = apply_quick_edit(synced_df, cmd, st.session_state.project_mappings)
            st.session_state.processed_df = updated_df
            st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
            st.rerun(scope="fragment")
        except GeminiFallbackExhaustedError:
            st.error("⏳ Server busy across all backup models. Please wait and try again.")
        except Exception as exc:
            st.error(f"⚠️ Failed to apply edit. Please try rewording your prompt. Error: {exc}")


def _render_quick_edit_card(
    synced_df: pd.DataFrame,
    gemini_client: GeminiClient,
    daily_limiter: DailyRateLimiter | None = None,
) -> None:
    """Render the AI Quick Edits form, one-click sample buttons, and natural-language edit handler."""
    with st.container(border=True, key="po_card_quick_edit"):
        st.markdown("✨ **AI Quick Edits**")
        st.markdown(
            "Type a natural language command to modify the table below "
            "(e.g., *'Change Qty to 5 for all items containing Widget'* or *'Set WBS to 100-1'*)."
        )
        with st.form("quick_edit_form", clear_on_submit=True):
            col_input, col_submit = st.columns([4, 1])
            with col_input:
                edit_prompt = st.text_input(
                    "Edit command:",
                    placeholder="e.g., Set Cost Price to 0 for Line Item 1B",
                    label_visibility="collapsed",
                )
            with col_submit:
                submit_edit = st.form_submit_button("Apply Edit", type="secondary", width="stretch")

        chosen_prompt = edit_prompt.strip() if submit_edit and edit_prompt else ""

        example_cols = st.columns(
            [1.2] + [2.2] * len(SAMPLE_QUICK_EDITS),
            vertical_alignment="center",
        )
        with example_cols[0]:
            st.caption("Try an example:")
        for idx, (label, sample_prompt) in enumerate(SAMPLE_QUICK_EDITS):
            with example_cols[idx + 1]:
                if st.button(
                    label,
                    key=f"sample_quick_edit_{idx}",
                    help=f'Runs: "{sample_prompt}"',
                    width="stretch",
                ):
                    chosen_prompt = sample_prompt

        if chosen_prompt:
            _execute_quick_edit(chosen_prompt, synced_df, gemini_client, daily_limiter)


def _render_order_data_editor(synced_df: pd.DataFrame, editor_key: str) -> pd.DataFrame:
    """Render the interactive order DataFrame editor with low-confidence row highlighting."""
    with st.container(border=True, key="po_card_editor"):
        st.markdown(
            "💡 **Tip:** Double-click any cell to edit values before downloading. "
            "Rows highlighted in red indicate a low AI confidence score (< 0.8)."
        )
        display_df = synced_df.copy()
        if "Confidence Score" in display_df.columns:
            display_df["Confidence Score"] = pd.to_numeric(
                display_df["Confidence Score"], errors="coerce"
            ).fillna(1.0)

        column_config = {
            "Qty": st.column_config.NumberColumn("Qty", min_value=0, step=1),
            "Cost Price": st.column_config.NumberColumn("Cost Price", min_value=0.0, format="$%.2f"),
            "Amount": st.column_config.NumberColumn("Amount", format="$%.2f", disabled=True),
            "Confidence Score": st.column_config.NumberColumn(
                "Confidence Score", format="%.2f", disabled=True
            ),
        }
        styled_df = display_df.style.apply(_style_low_confidence, axis=1)
        return st.data_editor(
            styled_df,
            width="stretch",
            num_rows="dynamic",
            hide_index=True,
            disabled=["Confidence Score", "Amount"],
            column_config=column_config,
            key=editor_key,
        )


_EDITOR_BLANK_CHECK_COLUMNS = (
    "Line Item",
    "Manufacturer Part Number",
    "Item Description",
    "PR #",
    "Qty",
    "Cost Price",
)


def _cell_has_value(value: Any) -> bool:
    if value is None or pd.isna(value):
        return False
    return bool(str(value).strip())


def _drop_blank_editor_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows where every user-editable field is empty, None, NaN, or whitespace."""
    cols = [col for col in _EDITOR_BLANK_CHECK_COLUMNS if col in df.columns]
    if df.empty or not cols:
        return df.copy()
    has_data = df[cols].map(_cell_has_value).any(axis=1)
    return df.loc[has_data].reset_index(drop=True)


def _to_rounded_decimal(value: Any) -> Decimal:
    numeric = pd.to_numeric(value, errors="coerce")
    if pd.isna(numeric):
        return Decimal("0.00")
    return Decimal(str(numeric)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _format_order_total(live_df: pd.DataFrame) -> str:
    try:
        if "Amount" in live_df.columns:
            total = sum((_to_rounded_decimal(v) for v in live_df["Amount"]), Decimal("0.00"))
        else:
            qty = pd.to_numeric(live_df["Qty"], errors="coerce").fillna(0.0)
            cost = pd.to_numeric(live_df["Cost Price"], errors="coerce").fillna(0.0)
            total = sum(
                (_to_rounded_decimal(q * c) for q, c in zip(qty, cost, strict=False)),
                Decimal("0.00"),
            )
        return f"${total:,.2f}"
    except Exception:
        return "N/A"


def _format_shipping_cost(shipping_val: Any) -> str:
    if shipping_val is None:
        return "None detected"
    try:
        return f"${float(shipping_val):,.2f}"
    except (ValueError, TypeError):
        return str(shipping_val)


def _render_kpi_metrics(live_df: pd.DataFrame) -> None:
    """Render the 3-column KPI summary bar from live edited order data."""
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Total Line Items", value=len(live_df))
    with col2:
        st.metric(label="Total Order Value", value=_format_order_total(live_df))
    with col3:
        st.metric(
            label="Shipping Cost",
            value=_format_shipping_cost(st.session_state.get("shipping_cost")),
        )


def _render_export_actions(live_df: pd.DataFrame, ctx: Step3Context) -> None:
    """Sanitize final DataFrame and render NetSuite CSV download, refresh, and reset controls."""
    export_df = sanitize_dataframe(live_df)
    assert export_df is not None
    export_df = export_df.drop(columns=["Confidence Score"], errors="ignore")

    csv_buffer = io.BytesIO()
    export_df.to_csv(csv_buffer, index=False)
    file_prefix = sanitize_filename_prefix(ctx.po_number)

    col_dl, col_sync, col_reset = st.columns([2, 1.3, 1])
    with col_dl:
        st.download_button(
            label="Download NetSuite CSV File",
            data=csv_buffer.getvalue(),
            file_name=f"{file_prefix}_NetSuite_Import.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
    with col_sync:
        if st.button("Refresh Grid Values", width="stretch"):
            st.session_state.processed_df = live_df
            st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
            st.rerun(scope="fragment")
    with col_reset:
        if st.button("Start Next Order", width="stretch"):
            ctx.on_clear()
            st.session_state["_reset_order_inputs"] = True
            st.rerun()


@st.fragment
def _render_step3_fragment(ctx: Step3Context) -> None:
    """Fragment-isolated Step 3 review UI with live metric recalculation and pre-export checks."""
    df: pd.DataFrame | None = st.session_state.processed_df
    if df is None:
        return

    _render_debug_output(ctx.debug_mode)
    st.subheader("Step 3 · Review & Export")

    synced_df = apply_order_metadata(
        df,
        po_number=ctx.po_number,
        expected_date=ctx.expected_date,
    )
    assert synced_df is not None

    metrics_container = st.container()
    validation_container = st.container()
    quick_add_container = st.container()

    _render_quick_edit_card(synced_df, ctx.gemini_client, ctx.daily_limiter)

    editor_key = f"order_data_editor_{st.session_state.get('editor_version', 0)}"
    edited_df = _render_order_data_editor(synced_df, editor_key)
    edited_df = _drop_blank_editor_rows(edited_df)

    live_df = recalculate_amounts(edited_df)
    live_df = apply_project_mappings(live_df, st.session_state.project_mappings)
    live_df = apply_order_metadata(
        live_df,
        po_number=ctx.po_number,
        expected_date=ctx.expected_date,
    )
    assert live_df is not None

    if _has_pending_editor_changes(st.session_state.get(editor_key)):
        st.session_state.processed_df = live_df.copy()
        st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
        st.rerun(scope="fragment")

    with metrics_container:
        _render_kpi_metrics(live_df)

    issues = validate_export_dataframe(
        live_df,
        po_number=ctx.po_number,
        mappings=st.session_state.project_mappings,
    )
    with validation_container:
        _render_validation_checklist(issues)

    unmapped_vals = extract_unmapped_pr_values(live_df, st.session_state.project_mappings.keys())
    with quick_add_container:
        _render_inline_pr_quick_add(unmapped_vals, live_df, ctx)

    _render_export_actions(live_df, ctx)


def render_step3_results(ctx: Step3Context) -> None:
    """Render Step 3 metrics, pre-export checks, inline PR quick-add, editor, and CSV download."""
    if st.session_state.processed_df is None:
        return
    _render_step3_fragment(ctx)


def render_session_export_history() -> None:
    """Render the in-session audit history table and sanitized CSV download."""
    if not st.session_state.audit_history:
        return

    with st.expander("Session Export History"):
        st.markdown("Overview of all orders processed during this session:")
        history_df = pd.DataFrame(st.session_state.audit_history)
        st.dataframe(history_df, width="stretch", hide_index=True)

        sanitized_hist = sanitize_dataframe(history_df)
        assert sanitized_hist is not None
        hist_buffer = io.BytesIO()
        sanitized_hist.to_csv(hist_buffer, index=False)

        col_hist_dl, col_hist_clear = st.columns([2, 1])
        with col_hist_dl:
            st.download_button(
                label="Download Local Export History (CSV)",
                data=hist_buffer.getvalue(),
                file_name=f"Export_History_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                width="stretch",
            )
        with col_hist_clear:
            if st.button("Clear Local Export History", width="stretch"):
                st.session_state.audit_history = []
                st.rerun()
