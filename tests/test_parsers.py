"""Tests for file ingestion parsers (CSV, XLSX, HTML-masked XLS, PDF/image, empty, >10 MB)."""

from __future__ import annotations

import io

import openpyxl
import pytest

from netsuite_po.parsers import MAX_FILE_SIZE_BYTES, FileParseError, parse_uploaded_file


def test_parse_csv_file():
    csv_bytes = b"Line Item,MPN,Qty,Cost Price\n1,PART-100,4,12.50\n"
    parsed = parse_uploaded_file("order.csv", csv_bytes)

    assert parsed.kind == "text"
    assert parsed.source_name == "order.csv"
    assert parsed.text_content is not None
    assert "PART-100" in parsed.text_content
    assert "12.5" in parsed.text_content


def test_parse_xlsx_generated_in_memory():
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "PO Lines"
    ws.append(["Line Item", "Manufacturer Part Number", "Qty", "Cost Price"])
    ws.append(["1", "XLSX-MPN-99", 5, 22.75])

    buf = io.BytesIO()
    wb.save(buf)

    parsed = parse_uploaded_file("quote.xlsx", buf.getvalue())
    assert parsed.kind == "text"
    assert parsed.text_content is not None
    assert "Sheet: PO Lines" in parsed.text_content
    assert "XLSX-MPN-99" in parsed.text_content


def test_parse_html_masked_xls():
    html_xls = (
        b"<html><body><table>"
        b"<tr><th>Line</th><th>Part</th><th>Qty</th></tr>"
        b"<tr><td>1</td><td>HTML-PART-42</td><td>8</td></tr>"
        b"</table></body></html>"
    )
    parsed = parse_uploaded_file("vendor_export.xls", html_xls)

    assert parsed.kind == "text"
    assert parsed.text_content is not None
    assert "HTML-PART-42" in parsed.text_content


def test_parse_pdf_and_image_return_binary_parts():
    pdf = parse_uploaded_file("invoice.pdf", b"%PDF-1.7 fake pdf bytes")
    assert pdf.kind == "binary"
    assert pdf.mime_type == "application/pdf"
    assert pdf.file_bytes == b"%PDF-1.7 fake pdf bytes"

    png = parse_uploaded_file("scan.png", b"\x89PNG\r\n\x1a\n")
    assert png.kind == "binary"
    assert png.mime_type == "image/png"


def test_reject_empty_file_and_oversized_file():
    with pytest.raises(FileParseError, match="empty"):
        parse_uploaded_file("empty.csv", b"")

    oversized = b"x" * (MAX_FILE_SIZE_BYTES + 1)
    with pytest.raises(FileParseError, match="10 MB"):
        parse_uploaded_file("huge.pdf", oversized)


def test_parse_csv_with_preamble_preserves_metadata_and_all_columns():
    csv_bytes = (
        b"Vendor Export - Acme Corp\n"
        b"Generated: 2026-01-15\n"
        b"\n"
        b"Line Item,MPN,Qty,Cost Price\n"
        b"1,PREAMBLE-01,3,19.99\n"
        b"2,PREAMBLE-02,1,5.00\n"
    )
    parsed = parse_uploaded_file("preamble.csv", csv_bytes)
    assert parsed.text_content is not None
    assert "Vendor Export - Acme Corp" in parsed.text_content
    assert "Generated: 2026-01-15" in parsed.text_content
    assert "Line Item,MPN,Qty,Cost Price" in parsed.text_content
    assert "1,PREAMBLE-01,3,19.99" in parsed.text_content
    assert "2,PREAMBLE-02,1,5.0" in parsed.text_content


def test_parse_csv_cp1252_encoding_parses_cleanly():
    csv_text = "Line Item,MPN,Item Description,Cost Price\n1,WIN-1,Adapter \u2013 Euro \u20ac,12.50\n"
    parsed = parse_uploaded_file("legacy.csv", csv_text.encode("cp1252"))
    assert parsed.text_content is not None
    assert "WIN-1" in parsed.text_content
    assert "Adapter \u2013 Euro \u20ac" in parsed.text_content


def test_parse_csv_semicolon_delimited_preserved_verbatim():
    csv_bytes = b"Line;Part;Qty;Notes\n1;SEMI-100;4;N/A\n"
    parsed = parse_uploaded_file("semi.csv", csv_bytes)
    assert parsed.text_content is not None
    assert "Line;Part;Qty;Notes" in parsed.text_content
    assert "1;SEMI-100;4;N/A" in parsed.text_content


def test_parse_preserves_literal_na_across_csv_html_and_xlsx():
    csv_parsed = parse_uploaded_file("na.csv", b"Line,MPN,Notes\n1,CSV-NA,N/A\n")
    assert csv_parsed.text_content is not None
    assert "N/A" in csv_parsed.text_content

    html_xls = (
        b"<html><body><table>"
        b"<tr><th>Line</th><th>Part</th><th>Notes</th></tr>"
        b"<tr><td>1</td><td>HTML-NA</td><td>N/A</td></tr>"
        b"</table></body></html>"
    )
    html_parsed = parse_uploaded_file("na.xls", html_xls)
    assert html_parsed.text_content is not None
    assert "N/A" in html_parsed.text_content

    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(["Line", "MPN", "Notes"])
    ws.append([1, "XLSX-NA", "N/A"])
    buf = io.BytesIO()
    wb.save(buf)
    xlsx_parsed = parse_uploaded_file("na.xlsx", buf.getvalue())
    assert xlsx_parsed.text_content is not None
    assert "N/A" in xlsx_parsed.text_content


def test_parse_csv_whitespace_only_raises_error():
    with pytest.raises(FileParseError, match="empty"):
        parse_uploaded_file("blank.csv", b"   \r\n\t\n")
