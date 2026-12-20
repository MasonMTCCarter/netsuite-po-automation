"""Streamlit UI rendering helpers for the NetSuite PO Import Generator."""

from __future__ import annotations

import base64
import io
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from netsuite_po.config import AppSettings
from netsuite_po.gemini_client import GeminiClient, GeminiFallbackExhaustedError
from netsuite_po.storage import save_pr_mappings
from netsuite_po.styles import (
    BASE_CSS,
    DARK_VARS,
    HOLIDAY_SNOW_HTML,
    HOLIDAY_VARS,
    LIGHT_VARS,
    THEME_OPTIONS,
    ThemeKey,
    get_theme_css,
)
from netsuite_po.transforms import (
    apply_order_metadata,
    apply_pr_mappings,
    apply_quick_edit,
    extract_unmapped_pr_values,
    recalculate_amounts,
    sanitize_dataframe,
    sanitize_filename_prefix,
    validate_export_dataframe,
)

__all__ = [
    "BASE_CSS",
    "DARK_VARS",
    "HOLIDAY_SNOW_HTML",
    "HOLIDAY_VARS",
    "LIGHT_VARS",
    "THEME_OPTIONS",
    "Step3Context",
    "ThemeKey",
    "_has_pending_editor_changes",
    "_parse_mappings_editor_df",
    "build_header_html",
    "get_base64_image",
    "render_config_expander",
    "render_progress_stepper",
    "render_session_audit_log",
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
    theme_key: ThemeKey = "light"


@st.cache_data(show_spinner=False)
def get_base64_image(image_path: str) -> str:
    """Encode a local PNG asset as a base64 data URI (cached across reruns)."""
    path = Path(image_path)
    if path.exists():
        encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"
    return ""


def _render_toolbar() -> ThemeKey:
    """Render top quick-guide popover and theme segmented control; return active theme."""
    if "ui_theme_label" not in st.session_state:
        st.session_state.ui_theme_label = "☀️ Light"

    guide_col, _, theme_col = st.columns([1.8, 4.0, 4.2])
    with guide_col:
        with st.popover("❓ Quick Guide"):
            st.markdown(
                """
1. Enter a **PO Number** and **Expected Date** in Step 1 (optional—you can update these anytime after extraction).
2. Upload a **PDF, Image, Excel, or CSV** or paste raw order text in Step 2.
3. Click **Process Order & Generate CSV**, review any pre-export checks, and download.
"""
            )
    with theme_col:
        selected_label = st.segmented_control(
            "Theme",
            options=list(THEME_OPTIONS.keys()),
            default=st.session_state.ui_theme_label,
            label_visibility="collapsed",
            key="theme_segmented_control",
        )
        if selected_label in THEME_OPTIONS:
            st.session_state.ui_theme_label = selected_label

    return THEME_OPTIONS.get(st.session_state.ui_theme_label, "light")


def render_theme_and_header(logo_path: Path) -> ThemeKey:
    """Render 3-mode theme switcher (Light / Dark / Holiday), CSS, and application header."""
    if "holiday_snow_shown" not in st.session_state:
        st.session_state.holiday_snow_shown = False

    theme_key = _render_toolbar()
    if theme_key == "holiday" and not st.session_state.holiday_snow_shown:
        st.snow()
        st.session_state.holiday_snow_shown = True
    elif theme_key != "holiday":
        st.session_state.holiday_snow_shown = False

    st.markdown(get_theme_css(theme_key), unsafe_allow_html=True)
    if theme_key == "holiday":
        st.markdown(HOLIDAY_SNOW_HTML, unsafe_allow_html=True)

    logo_src = get_base64_image(str(logo_path))
    st.markdown(build_header_html(theme_key, logo_src), unsafe_allow_html=True)
    return theme_key


def build_header_html(theme_key: ThemeKey, logo_src: str = "") -> str:
    """Build single-line zero-indentation hero header HTML so CommonMark never parses code blocks."""
    logo_html = (
        f'<div class="po-logo-wrap"><img src="{logo_src}" alt="Company Logo"></div>'
        if logo_src
        else ""
    )
    holiday_pill = (
        '<span class="po-holiday-pill">🎄 Season\'s Greetings</span>'
        if theme_key == "holiday"
        else ""
    )
    return (
        '<div class="po-header">'
        '<div class="po-header-inner">'
        "<div>"
        f'<div class="po-eyebrow"><span>PROCUREMENT UTILITY</span>{holiday_pill}</div>'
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


def _parse_mappings_editor_df(edited_df: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Extract valid PR mapping entries from the Manage Mappings data editor DataFrame."""
    new_mappings: dict[str, dict[str, str]] = {}
    for _, row in edited_df.iterrows():
        kw = _clean_mapping_cell(row.get("PR Keyword"))
        cp = _clean_mapping_cell(row.get("Customer/Project"))
        wbs = _clean_mapping_cell(row.get("Custom WBS Task"))
        if kw and cp and wbs:
            new_mappings[kw] = {"Customer/Project": cp, "Custom WBS Task": wbs}
    return new_mappings


def _persist_pr_mappings(
    new_mappings: dict[str, dict[str, str]],
    *,
    settings: AppSettings,
    mappings_path: Path,
) -> bool:
    """Save PR mappings to session state, local disk, and GitHub; show error on failure."""
    st.session_state.pr_mappings = new_mappings
    ok, err = save_pr_mappings(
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
    st.markdown("Add, remove, or edit keyword mappings. Click **Save** to sync with GitHub.")
    current_map_data = [
        {
            "PR Keyword": k,
            "Customer/Project": v.get("Customer/Project", ""),
            "Custom WBS Task": v.get("Custom WBS Task", ""),
        }
        for k, v in st.session_state.pr_mappings.items()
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

    if not st.button("💾 Save Changes", type="primary", width="stretch"):
        return

    new_mappings = _parse_mappings_editor_df(edited_mappings_df)
    if not new_mappings:
        st.error("⚠️ No valid mapping rows detected to save.")
        return

    if _persist_pr_mappings(new_mappings, settings=settings, mappings_path=mappings_path):
        st.toast("Mappings updated and synced!", icon="✅")


def render_config_expander(
    settings: AppSettings,
    mappings_path: Path,
    on_clear: Callable[[], None],
) -> str:
    """Render Special Instructions & Manage Mappings tabs; return custom instructions text."""
    with st.expander("⚙️ Configuration & Settings", expanded=False):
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


def _notify_step1_metadata_updated() -> None:
    """Fire a contextual toast when Step 1 metadata is edited while Step 3 is active."""
    if st.session_state.get("processed_df") is not None:
        st.toast("Order metadata updated in Step 3.", icon="✅")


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
                on_change=_notify_step1_metadata_updated,
            )
        with col_date:
            expected_date = st.date_input(
                "Expected Date (Optional)",
                value=None,
                help="Select or update the expected date anytime — updates Step 3 live without re-running AI.",
                on_change=_notify_step1_metadata_updated,
            )
    return po_number, expected_date


def render_step2_order_input(on_clear: Callable[[], None]) -> tuple[str, Any, str]:
    """Render Step 2 file uploader or text area."""
    uploaded_file_obj = None
    text_input = ""
    with st.container(border=True, key="po_card_step2"):
        st.subheader("Step 2 · Order Source")
        input_type = st.radio(
            "Choose how you want to provide order details:",
            ["📁 Upload File (PDF, Image, Excel, CSV)", "📋 Copy & Paste Order Text"],
            horizontal=True,
            on_change=on_clear,
        )
        if input_type == "📁 Upload File (PDF, Image, Excel, CSV)":
            uploaded_file_obj = st.file_uploader(
                "Upload file",
                type=["pdf", "png", "jpg", "jpeg", "xlsx", "xls", "csv"],
                help="Supports PDF invoices, screenshots/images, and quote spreadsheets.",
                on_change=on_clear,
            )
        else:
            text_input = st.text_area(
                "Paste order details here:",
                height=180,
                placeholder="Paste raw order text or copy-pasted invoice content here...",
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

        submitted = st.form_submit_button("💾 Save & Apply Mapping", type="primary", width="stretch")

    kw = custom_kw.strip() or selected_pr.strip()
    return submitted, kw, new_cp.strip(), new_wbs.strip()


def _render_inline_pr_quick_add(
    unmapped_values: list[str],
    live_df: pd.DataFrame,
    ctx: Step3Context,
) -> None:
    """Allow users to map unrecognized PR # values directly inside Step 3 without re-running AI."""
    if not unmapped_values or ctx.settings is None or ctx.mappings_path is None:
        return

    with st.expander(
        f"➕ Quick-Add Unmapped PR Mapping ({len(unmapped_values)} unrecognized)",
        expanded=False,
    ):
        submitted, kw, cp, wbs = _render_inline_pr_form(unmapped_values)
        if not submitted:
            return
        if not kw or not cp or not wbs:
            st.error("⚠️ Please provide PR Keyword, Customer/Project, and Custom WBS Task.")
            return

        updated_mappings = dict(st.session_state.pr_mappings)
        updated_mappings[kw] = {"Customer/Project": cp, "Custom WBS Task": wbs}
        if not _persist_pr_mappings(
            updated_mappings,
            settings=ctx.settings,
            mappings_path=ctx.mappings_path,
        ):
            return

        remapped = apply_pr_mappings(live_df, updated_mappings)
        if remapped is not None:
            st.session_state.processed_df = recalculate_amounts(remapped)
        st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
        st.toast(f"Mapping '{kw}' saved and applied!", icon="✅")
        st.rerun()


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
    with st.expander("🐞 Debug Mode: Raw AI API Output", expanded=True):
        fallback_notes = st.session_state.get("fallback_notes", [])
        if fallback_notes:
            st.caption("Fallback chain notes: " + " → ".join(fallback_notes))
        st.json(st.session_state.raw_ai_output)


def _render_quick_edit_card(synced_df: pd.DataFrame, gemini_client: GeminiClient) -> None:
    """Render the AI Quick Edits form and apply natural-language table edits."""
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

        if not submit_edit or not edit_prompt:
            return

        with st.spinner("Executing command..."):
            try:
                cmd, _model_used = gemini_client.parse_quick_edit(
                    edit_prompt,
                    list(synced_df.columns),
                )
                updated_df = apply_quick_edit(synced_df, cmd, st.session_state.pr_mappings)
                st.session_state.processed_df = updated_df
                st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
                st.rerun(scope="fragment")
            except GeminiFallbackExhaustedError:
                st.error("⏳ Server busy across all backup models. Please wait and try again.")
            except Exception as exc:
                st.error(f"⚠️ Failed to apply edit. Please try rewording your prompt. Error: {exc}")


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
            "Cost Price": st.column_config.NumberColumn("Cost Price", format="$%.2f"),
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


def _format_order_total(live_df: pd.DataFrame) -> str:
    try:
        total_val = (
            pd.to_numeric(live_df["Qty"], errors="coerce").fillna(0.0)
            * pd.to_numeric(live_df["Cost Price"], errors="coerce").fillna(0.0)
        ).sum()
        return f"${total_val:,.2f}"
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
    dl_label = (
        "🎁 Download NetSuite CSV File"
        if ctx.theme_key == "holiday"
        else "📥 Download NetSuite CSV File"
    )

    col_dl, col_sync, col_reset = st.columns([2, 1.3, 1])
    with col_dl:
        st.download_button(
            label=dl_label,
            data=csv_buffer.getvalue(),
            file_name=f"{file_prefix}_NetSuite_Import.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
    with col_sync:
        if st.button("🔄 Refresh Grid Values", width="stretch"):
            st.session_state.processed_df = live_df
            st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
            st.rerun(scope="fragment")
    with col_reset:
        if st.button("🆕 Start Next Order", width="stretch"):
            ctx.on_clear()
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

    _render_quick_edit_card(synced_df, ctx.gemini_client)

    editor_key = f"order_data_editor_{st.session_state.get('editor_version', 0)}"
    edited_df = _render_order_data_editor(synced_df, editor_key)

    live_df = recalculate_amounts(edited_df)
    live_df = apply_pr_mappings(live_df, st.session_state.pr_mappings)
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
        mappings=st.session_state.pr_mappings,
    )
    with validation_container:
        _render_validation_checklist(issues)

    unmapped_vals = extract_unmapped_pr_values(live_df, st.session_state.pr_mappings.keys())
    with quick_add_container:
        _render_inline_pr_quick_add(unmapped_vals, live_df, ctx)

    _render_export_actions(live_df, ctx)


def render_step3_results(ctx: Step3Context) -> None:
    """Render Step 3 metrics, pre-export checks, inline PR quick-add, editor, and CSV download."""
    if st.session_state.processed_df is None:
        return
    _render_step3_fragment(ctx)


def render_session_audit_log() -> None:
    """Render the in-session audit history table and sanitized CSV download."""
    if not st.session_state.audit_history:
        return

    with st.expander("📜 Session Audit Log & History"):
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
                label="📥 Download Local Audit Log (CSV)",
                data=hist_buffer.getvalue(),
                file_name=f"Audit_Log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                width="stretch",
            )
        with col_hist_clear:
            if st.button("🗑️ Clear Local Audit Log", width="stretch"):
                st.session_state.audit_history = []
                st.rerun()
