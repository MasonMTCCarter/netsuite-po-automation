"""Browser-ready preview renderers for PDF, spreadsheet, HTML, and text quotes."""

from __future__ import annotations

import html
import io
import re
from pathlib import Path
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup, Doctype, ProcessingInstruction

_DANGEROUS_TAGS: frozenset[str] = frozenset(
    {
        "script",
        "iframe",
        "frame",
        "frameset",
        "object",
        "embed",
        "applet",
        "base",
        "link",
        "form",
        "input",
        "button",
        "textarea",
        "select",
        "meta",
        "noscript",
        "noembed",
        "noframes",
        "xmp",
        "animate",
        "animatetransform",
        "set",
        "foreignobject",
    }
)

_URI_ATTRS: frozenset[str] = frozenset(
    {"href", "src", "action", "formaction", "xlink:href", "poster"}
)

_UNSAFE_URI_PREFIXES: tuple[str, ...] = (
    "javascript:",
    "vbscript:",
    "data:text/html",
    "data:application/xhtml+xml",
    "data:image/svg+xml",
)

_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CSS_IMPORT_RE = re.compile(r"@import\b[^;\n]*(?:;|$)", re.IGNORECASE)
_CSS_UNSAFE_RE = re.compile(r"(?:expression\s*\(|javascript\s*:|vbscript\s*:|@import\b)", re.IGNORECASE)
_CSS_EXPR_RE = re.compile(r"expression\s*\([^)]*\)", re.IGNORECASE)
_CSS_PROTO_RE = re.compile(r"(?:javascript|vbscript)\s*:", re.IGNORECASE)

_CSP_META = (
    '<meta http-equiv="Content-Security-Policy" '
    "content=\"default-src 'none'; style-src 'unsafe-inline'; img-src data:;\">"
)

_PREVIEW_CSS = """
<style>
  body {
    margin: 0;
    padding: 16px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
    color: #111827;
    background: #ffffff;
    line-height: 1.45;
  }
  h3 {
    margin: 18px 0 8px;
    font-size: 14px;
    color: #1f2937;
    border-bottom: 1px solid #e5e7eb;
    padding-bottom: 4px;
  }
  h3:first-child { margin-top: 0; }
  table {
    border-collapse: collapse;
    width: 100%;
    margin-bottom: 16px;
    font-size: 12px;
  }
  th, td {
    border: 1px solid #d1d5db;
    padding: 5px 8px;
    text-align: left;
    vertical-align: top;
    white-space: pre-wrap;
  }
  th {
    background: #f3f4f6;
    font-weight: 600;
  }
  pre {
    margin: 0;
    white-space: pre-wrap;
    word-break: break-word;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12.5px;
    line-height: 1.5;
  }
  .notice {
    padding: 10px 12px;
    background: #fef3c7;
    border: 1px solid #f59e0b;
    border-radius: 6px;
    color: #78350f;
  }
</style>
"""


def _wrap_html(body: str) -> str:
    return (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'>{_CSP_META}"
        f"{_PREVIEW_CSS}</head><body>{body}</body></html>"
    )


def _is_unsafe_uri(value: Any) -> bool:
    if isinstance(value, list):
        raw = " ".join(str(v) for v in value)
    else:
        raw = str(value)
    normalized = re.sub(r"[\x00-\x20]+", "", raw).lower()
    return normalized.startswith(_UNSAFE_URI_PREFIXES)


def _sanitize_css(css_text: str) -> tuple[str, bool]:
    cleaned = _CSS_COMMENT_RE.sub("", css_text)
    cleaned = _CSS_IMPORT_RE.sub("", cleaned)
    cleaned = _CSS_EXPR_RE.sub("", cleaned)
    cleaned = _CSS_PROTO_RE.sub("", cleaned)
    still_unsafe = bool(_CSS_UNSAFE_RE.search(cleaned))
    return cleaned.strip(), not still_unsafe


def _sanitize_tag_attrs(tag: Any) -> None:
    if not tag.attrs:
        return
    for attr in list(tag.attrs.keys()):
        attr_lower = attr.lower()
        if attr_lower.startswith("on") or attr_lower == "srcset":
            del tag.attrs[attr]
            continue
        if attr_lower in _URI_ATTRS:
            if _is_unsafe_uri(tag.attrs[attr]):
                tag.attrs[attr] = "#"
            continue
        if attr_lower == "style":
            raw_style = tag.attrs[attr]
            style_str = " ".join(raw_style) if isinstance(raw_style, list) else str(raw_style)
            cleaned_style, is_safe = _sanitize_css(style_str)
            if not is_safe or not cleaned_style:
                del tag.attrs[attr]
            else:
                tag.attrs[attr] = cleaned_style


def _has_foreign_ancestor(tag: Any) -> bool:
    return any((parent.name or "").lower() in {"svg", "math"} for parent in tag.parents)


def _sanitize_style_tag(tag: Any) -> None:
    raw_css = tag.get_text()
    if _has_foreign_ancestor(tag) or "<" in raw_css:
        tag.decompose()
        return
    cleaned_css, is_safe = _sanitize_css(raw_css)
    cleaned_css = cleaned_css.replace("<", "").replace(">", "").strip()
    tag.clear()
    if is_safe and cleaned_css:
        tag.append(cleaned_css)
    else:
        tag.decompose()


def _sanitize_html(raw_html: str) -> str:
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in list(soup.find_all(True)):
        if tag.decomposed or tag.attrs is None:
            continue
        name_lower = (tag.name or "").lower()
        if name_lower in _DANGEROUS_TAGS:
            tag.decompose()
            continue
        if name_lower == "style":
            _sanitize_style_tag(tag)
            continue
        _sanitize_tag_attrs(tag)

    if soup.body is not None:
        head_styles = (
            "".join(str(st) for st in soup.head.find_all("style"))
            if soup.head is not None
            else ""
        )
        body_html = head_styles + soup.body.decode_contents()
    else:
        for node in list(soup.contents):
            if isinstance(node, (Doctype, ProcessingInstruction)):
                node.extract()
        body_html = str(soup)

    return _wrap_html(body_html)


def _render_spreadsheet_html(file_path: Path) -> str:
    raw_bytes = file_path.read_bytes()
    trimmed = raw_bytes.removeprefix(b"\xef\xbb\xbf")
    head_lower = trimmed[:512].lstrip().lower()
    if head_lower.startswith((b"<html", b"<!doctype", b"<table", b"<?xml")):
        decoded = trimmed.decode("utf-8", errors="replace")
        return _sanitize_html(decoded)

    try:
        sheets = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=None, header=None)
    except Exception as exc:  # noqa: BLE001
        escaped = html.escape(str(exc))
        return _wrap_html(
            f"<div class='notice'>Could not render spreadsheet inline ({escaped}). "
            "Use the button above to open or download the file.</div>"
        )

    parts: list[str] = []
    for sheet_name, df in sheets.items():
        clean_df = df.dropna(how="all").fillna("")
        parts.append(f"<h3>Sheet: {html.escape(str(sheet_name))}</h3>")
        parts.append(clean_df.to_html(index=False, header=False, escape=True))
    return _wrap_html("".join(parts) or "<div class='notice'>Empty workbook.</div>")


def render_quote_preview(file_path: Path) -> tuple[str, bytes]:
    """Return (content_type, body_bytes) for rendering a quote inside the left-pane iframe."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return "application/pdf", file_path.read_bytes()
    if ext in {".html", ".htm"}:
        raw_html = file_path.read_text(encoding="utf-8", errors="replace")
        return "text/html; charset=utf-8", _sanitize_html(raw_html).encode("utf-8")
    if ext in {".xlsx", ".xls", ".xlsm"}:
        return "text/html; charset=utf-8", _render_spreadsheet_html(file_path).encode("utf-8")
    if ext in {".txt", ".eml", ".csv"}:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        body = _wrap_html(f"<pre>{html.escape(text)}</pre>")
        return "text/html; charset=utf-8", body.encode("utf-8")

    fallback = _wrap_html(
        f"<div class='notice'>Inline preview unavailable for <code>{html.escape(file_path.name)}</code>. "
        "Use the button above to open or download the file.</div>"
    )
    return "text/html; charset=utf-8", fallback.encode("utf-8")
