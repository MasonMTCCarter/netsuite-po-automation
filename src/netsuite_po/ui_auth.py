"""Streamlit password authentication gate with timing-safe HMAC verification."""

from __future__ import annotations

import base64
import hmac
from pathlib import Path

LOGIN_PAGE_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #e2ecf5 0%, #eef3f7 55%, #f6f9fb 100%) !important;
    }
    .po-login-stripe {
        height: 4px;
        border-radius: 8px 8px 0 0;
        background: linear-gradient(90deg, #1d4ed8 0%, #1d4ed8 46%, #c89b3c 50%, #b91c1c 54%, #b91c1c 100%);
        margin: -16px -16px 18px -16px;
    }
</style>
"""


def verify_password(entered_password: str, expected_password: str) -> bool:
    """Compare passwords using constant-time HMAC comparison."""
    return hmac.compare_digest(entered_password, str(expected_password))


def _build_login_logo_html(logo_path: Path | str | None) -> str:
    if logo_path is None:
        return ""
    path = Path(logo_path)
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return (
        '<div style="display:flex;justify-content:center;margin-bottom:14px;">'
        f'<img src="data:image/png;base64,{encoded}" alt="Company Logo" '
        'style="height:54px;width:auto;object-fit:contain;" /></div>'
    )


def _render_login_header_html(logo_html: str) -> str:
    return (
        '<div class="po-login-stripe"></div>'
        f"{logo_html}"
        '<div style="text-align:center;font-size:1.75rem;line-height:1.25;'
        'margin:0 0 6px 0;font-weight:800;color:#141a21;letter-spacing:-0.02em;">'
        "NetSuite PO Import Generator"
        "</div>"
        '<p style="text-align:center;margin:0 0 16px 0;font-size:13.5px;color:#526273;">'
        "Enter your team password to access the procurement import workspace."
        "</p>"
    )


def require_authentication(
    app_password: str | None,
    *,
    logo_path: Path | str | None = None,
) -> None:
    """Gate access behind APP_PASSWORD using hmac.compare_digest; no-op if unset."""
    if not app_password or not str(app_password).strip():
        return

    import streamlit as st

    if st.session_state.get("authenticated", False):
        return

    logo_html = _build_login_logo_html(logo_path)
    st.markdown(LOGIN_PAGE_CSS, unsafe_allow_html=True)

    _, center_col, _ = st.columns([1, 1.35, 1])
    with center_col:
        st.write("")
        st.write("")
        with st.container(border=True):
            st.markdown(_render_login_header_html(logo_html), unsafe_allow_html=True)
            with st.form("app_auth_form", border=False):
                entered_pw = st.text_input("Application Password", type="password")
                submitted = st.form_submit_button("Sign In", type="primary", width="stretch")

            if submitted:
                if verify_password(entered_pw, str(app_password)):
                    st.session_state.authenticated = True
                    st.rerun()
                else:
                    st.error("Incorrect password. Please try again.")

    st.stop()
