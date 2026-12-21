"""Unit tests for UI HTML generation, CSS guardrails, and Step 3 editor state helpers."""

from __future__ import annotations

from netsuite_po.ui import (
    BASE_CSS,
    DARK_VARS,
    _has_pending_editor_changes,
    build_header_html,
)


def test_build_header_html_has_no_blank_lines_or_indented_code_blocks() -> None:
    """Header HTML must stay single-line without indented blocks so CommonMark never renders code blocks."""
    for theme in ("light", "dark", "holiday"):
        html = build_header_html(theme, "data:image/png;base64,AAAA")
        assert "\n" not in html
        assert "    " not in html
        assert "PROCUREMENT UTILITY" in html
        assert "<h1>NetSuite PO Import Generator</h1>" in html
        assert 'src="data:image/png;base64,AAAA"' in html
        if theme == "holiday":
            assert "Season's Greetings" in html
        else:
            assert "Season's Greetings" not in html


def test_build_header_html_omits_logo_when_unset() -> None:
    """Ensure the logo wrapper is omitted cleanly when no logo image is provided."""
    for theme in ("light", "dark", "holiday"):
        html = build_header_html(theme, "")
        assert "po-logo-wrap" not in html
        assert "<h1>NetSuite PO Import Generator</h1>" in html


def test_has_pending_editor_changes() -> None:
    """Detect uncommitted edits, additions, or deletions in st.data_editor state."""
    assert not _has_pending_editor_changes(None)
    assert not _has_pending_editor_changes({})
    assert not _has_pending_editor_changes(
        {"edited_rows": {}, "added_rows": [], "deleted_rows": []}
    )
    assert _has_pending_editor_changes(
        {"edited_rows": {0: {"Qty": 10}}, "added_rows": [], "deleted_rows": []}
    )
    assert _has_pending_editor_changes(
        {"edited_rows": {}, "added_rows": [{"Qty": 1}], "deleted_rows": []}
    )
    assert _has_pending_editor_changes({"edited_rows": {}, "added_rows": [], "deleted_rows": [0]})


def test_css_regression_guardrails() -> None:
    """Verify core layout, responsive, and dark-theme CSS rules remain intact."""
    assert "padding-top: 4.25rem !important;" in BASE_CSS
    assert '[data-testid="stColumn"]:nth-of-type(2)' in BASE_CSS
    assert '[class*="st-key-po_card_"]' in BASE_CSS
    assert 'button[kind="primaryFormSubmit"]' in BASE_CSS
    assert "@media (max-width: 640px)" in BASE_CSS

    assert '[data-testid="stHeader"]' in DARK_VARS
    assert 'button[kind="secondaryFormSubmit"]' in DARK_VARS
    assert '[data-testid="stExpander"] details[open] > summary' in DARK_VARS
    assert '[data-testid="stFileUploaderFile"]' in DARK_VARS
    assert '[data-testid="stPopoverBody"]' in DARK_VARS


def test_parse_mappings_editor_df_filters_blank_and_nan_rows() -> None:
    """Verify Manage Mappings editor parser strips whitespace and ignores incomplete/NaN rows."""
    import pandas as pd

    from netsuite_po.ui import _parse_mappings_editor_df

    df = pd.DataFrame(
        [
            {"PR Keyword": " 100-1 ", "Customer/Project": "Acme", "Custom WBS Task": "100-1 Fab"},
            {"PR Keyword": None, "Customer/Project": "Missing", "Custom WBS Task": "WBS"},
            {"PR Keyword": "nan", "Customer/Project": "Bad", "Custom WBS Task": "WBS"},
            {"PR Keyword": "200", "Customer/Project": " ", "Custom WBS Task": "200 WBS"},
        ]
    )
    assert _parse_mappings_editor_df(df) == {
        "100-1": {"Customer/Project": "Acme", "Custom WBS Task": "100-1 Fab"}
    }


def test_sample_order_quote_covers_all_showcase_features() -> None:
    """Verify bundled sample quote includes combo PR, split shipments, math, tax/shipping, and unmapped PR."""
    from datetime import date

    from netsuite_po.sample_data import (
        SAMPLE_ORDER_QUOTE,
        SAMPLE_PO_NUMBER,
        get_sample_expected_date,
    )

    assert SAMPLE_PO_NUMBER == "PO-DEMO-2026"
    assert get_sample_expected_date() > date.today()
    assert "100-1/2" in SAMPLE_ORDER_QUOTE  # Combo PR split
    assert "Shipment 1 of 2" in SAMPLE_ORDER_QUOTE and "Shipment 2 of 2" in SAMPLE_ORDER_QUOTE
    assert "300-1" in SAMPLE_ORDER_QUOTE  # Hyphen-safe longest-key mapping
    assert "=4+2" in SAMPLE_ORDER_QUOTE  # Math evaluation
    assert "400-9" in SAMPLE_ORDER_QUOTE  # Unmapped PR quick-add trigger
    assert "Freight / Shipping" in SAMPLE_ORDER_QUOTE
    assert "Sales Tax" in SAMPLE_ORDER_QUOTE


def test_public_theme_options_hide_holiday_and_sample_quick_edits_exist() -> None:
    """Public mode exposes Light/Dark only and includes one-click sample Quick Edit prompts."""
    from netsuite_po.sample_data import SAMPLE_QUICK_EDITS
    from netsuite_po.styles import PUBLIC_THEME_OPTIONS

    assert list(PUBLIC_THEME_OPTIONS.values()) == ["light", "dark"]
    assert len(SAMPLE_QUICK_EDITS) >= 2
    for label, prompt in SAMPLE_QUICK_EDITS:
        assert label.strip() and prompt.strip()


def test_rate_limiter_enforces_session_and_daily_caps_with_day_rollover() -> None:
    """Verify per-session and global daily rate caps block over-limit calls and reset next day."""
    from datetime import date

    from netsuite_po.rate_limit import DailyRateLimiter, check_and_consume_quota

    limiter = DailyRateLimiter(max_daily_calls=3)
    session_a: dict[str, int] = {}
    day1 = date(2026, 12, 20)
    day2 = date(2026, 12, 21)

    # Session A hits its 2-extraction cap before the daily cap of 3.
    assert check_and_consume_quota(
        session_a, limiter, action="extract", max_session_extractions=2, today=day1
    ) == (True, None)
    assert check_and_consume_quota(
        session_a, limiter, action="extract", max_session_extractions=2, today=day1
    ) == (True, None)
    allowed, msg = check_and_consume_quota(
        session_a, limiter, action="extract", max_session_extractions=2, today=day1
    )
    assert allowed is False and msg is not None and "session limit" in msg.lower()
    assert limiter.remaining(today=day1) == 1

    # Session B consumes the last remaining daily call, then hits the daily cap.
    session_b: dict[str, int] = {}
    assert check_and_consume_quota(session_b, limiter, action="quick_edit", today=day1) == (
        True,
        None,
    )
    allowed_daily, daily_msg = check_and_consume_quota(
        session_b, limiter, action="quick_edit", today=day1
    )
    assert allowed_daily is False and daily_msg is not None and "demo quota" in daily_msg.lower()

    # Next day resets the global daily counter cleanly.
    assert limiter.remaining(today=day2) == 3
    assert check_and_consume_quota(session_b, limiter, action="quick_edit", today=day2) == (
        True,
        None,
    )
