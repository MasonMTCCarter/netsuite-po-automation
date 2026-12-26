"""Unit tests for quote preview rendering and XSS/mXSS sanitization."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.human_baseline.preview import render_quote_preview

_XSS_HTML_PAYLOAD = """<!DOCTYPE html>
<html>
<head><title>Quote</title></head>
<body>
  <script>alert('xss1')</script>
  <img src="x" onerror="alert('xss2')">
  <a href="javascript:alert('xss3')">Click</a>
  <div style="background:url(javascript:alert('xss4'))">Safe Cell</div>
  <svg>
    <animate attributeName="href" values="javascript:alert('xss5')"/>
    <foreignObject><script>alert('xss6')</script></foreignObject>
  </svg>
</body>
</html>
"""


def test_preview_renders_plain_text_quote(tmp_path: Path) -> None:
    txt_file = tmp_path / "quote.txt"
    txt_file.write_text("Line 1: ABC Qty 3", encoding="utf-8")
    ctype, body = render_quote_preview(txt_file)
    assert ctype.startswith("text/html")
    assert b"Line 1: ABC Qty 3" in body


@pytest.mark.parametrize(
    ("filename", "prefix"),
    [("quote.html", b""), ("quote_disguised.xls", b"\xef\xbb\xbf")],
)
def test_preview_sanitizes_xss_in_html_and_bom_xls(
    tmp_path: Path, filename: str, prefix: bytes
) -> None:
    target = tmp_path / filename
    target.write_bytes(prefix + _XSS_HTML_PAYLOAD.encode("utf-8"))

    ctype, body = render_quote_preview(target)
    rendered = body.decode("utf-8")
    lowered = rendered.lower()

    assert ctype == "text/html; charset=utf-8"
    assert "content-security-policy" in lowered
    assert "default-src 'none'" in lowered
    for dangerous in ("<script", "onerror", "javascript:", "<animate", "<foreignobject"):
        assert dangerous not in lowered
    assert "Safe Cell" in rendered
    assert "Click" in rendered


@pytest.mark.parametrize(
    "payload",
    [
        "<svg><style><img src=x onerror=alert(1)></style></svg><div>Quote</div>",
        "<svg><style><script>alert(1)</script></style></svg><div>Quote</div>",
        "<math><style><script>alert(1)</script></style></math><div>Quote</div>",
    ],
)
def test_preview_sanitizes_svg_and_math_style_mxss(tmp_path: Path, payload: str) -> None:
    target = tmp_path / "mxss_quote.html"
    target.write_text(payload, encoding="utf-8")

    ctype, body = render_quote_preview(target)
    rendered = body.decode("utf-8")
    lowered = rendered.lower()

    assert ctype == "text/html; charset=utf-8"
    assert "<script" not in lowered
    assert "onerror" not in lowered
    assert "Quote" in rendered
