"""Unit tests for UI HTML generation, CSS guardrails, and Step 3 editor state helpers."""

from __future__ import annotations

from netsuite_po.ui import (
    BASE_CSS,
    DARK_VARS,
    _has_pending_editor_changes,
    build_header_html,
)


def test_build_header_html_has_no_blank_lines_or_indented_code_blocks() -> None:
    """Regression test for BUG-01: Light/Dark header HTML must never trigger CommonMark code blocks."""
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
    """Regression test for BUG-03/BUG-08: detect pending st.data_editor mutations."""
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
    """Verify P0-P3 CSS fixes remain intact in BASE_CSS and DARK_VARS."""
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
