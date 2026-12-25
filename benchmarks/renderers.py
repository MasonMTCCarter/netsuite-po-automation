"""Archetype renderers for digital PDF, scanned PDF, multipage PDF, HTML/XLSX, and email TXT."""

from __future__ import annotations

import html
import io
import random
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from benchmarks.scenarios import QuoteScenario, RawDocumentRow, format_currency

_PALETTES: tuple[tuple[str, str], ...] = (
    ("#1B365D", "#EEF3F8"),
    ("#2C3E50", "#F2F4F6"),
    ("#7A1C1C", "#FBF0F0"),
    ("#1E4D3B", "#EDF6F2"),
    ("#3D3D3D", "#F4F4F4"),
    ("#284B63", "#EFF5F8"),
)

_FONTS: tuple[tuple[str, str], ...] = (
    ("Helvetica", "Helvetica-Bold"),
    ("Times-Roman", "Times-Bold"),
    ("Courier", "Courier-Bold"),
)

_COLUMN_PERMUTATIONS: tuple[tuple[str, ...], ...] = (
    ("Line", "PR / Job", "Mfr Part #", "Description", "Qty", "Unit Cost", "Amount"),
    ("Line", "Mfr Part #", "Description", "PR / Job", "Qty", "Unit Cost", "Amount"),
    ("Line", "Mfr Part #", "Qty", "Description", "PR / Job", "Unit Cost", "Amount"),
    ("Line", "Description", "Mfr Part #", "Qty", "Unit Cost", "Amount", "PR / Job"),
)

_SYSTEM_FONT_PATHS: tuple[str, ...] = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
)


def _row_cell_map(row: RawDocumentRow) -> dict[str, str]:
    desc = f"{row.description} [{row.ship_note}]" if row.ship_note else row.description
    return {
        "Line": row.line_item,
        "PR / Job": row.pr_num,
        "Mfr Part #": row.mpn,
        "Description": desc,
        "Qty": row.qty_display,
        "Unit Cost": row.cost_display,
        "Amount": row.amount_display,
    }


def _col_widths_for_headers(headers: tuple[str, ...]) -> list[float]:
    width_map = {
        "Line": 0.48 * inch,
        "PR / Job": 1.35 * inch,
        "Mfr Part #": 1.15 * inch,
        "Description": 2.02 * inch,
        "Qty": 0.62 * inch,
        "Unit Cost": 0.84 * inch,
        "Amount": 0.84 * inch,
    }
    return [width_map[col] for col in headers]


def _build_pdf_header_elements(
    scenario: QuoteScenario,
    *,
    header_style: int,
    primary_hex: str,
    font_regular: str,
    font_bold: str,
) -> list[Any]:
    styles = getSampleStyleSheet()
    align_map = {0: 0, 1: 1, 2: 2, 3: 0}
    title_style = ParagraphStyle(
        "QuoteTitle",
        parent=styles["Normal"],
        fontName=font_bold,
        fontSize=14,
        leading=17,
        alignment=align_map[header_style],
        textColor=colors.white if header_style == 3 else colors.HexColor(primary_hex),
    )
    meta_style = ParagraphStyle(
        "QuoteMeta",
        parent=styles["Normal"],
        fontName=font_regular,
        fontSize=8.5,
        leading=11,
        alignment=align_map[header_style],
        textColor=colors.HexColor("#222222"),
    )

    vendor_block = (
        f"<b>{html.escape(scenario.vendor.name)}</b><br/>"
        f"{html.escape(scenario.vendor.address)} | {html.escape(scenario.vendor.city_state_zip)}<br/>"
        f"{html.escape(scenario.vendor.phone)} | {html.escape(scenario.vendor.email)}"
    )
    quote_block = (
        f"<b>Quote #:</b> {html.escape(scenario.quote_number)} &nbsp;&nbsp; "
        f"<b>Date:</b> {html.escape(scenario.quote_date)}<br/>"
        f"<b>Buyer:</b> {html.escape(scenario.buyer_name)} &nbsp;&nbsp; "
        f"<b>PO #:</b> {html.escape(scenario.po_number)}"
    )

    elements: list[Any] = []
    if header_style == 3:
        banner = Table(
            [[Paragraph(f"SALES QUOTATION — {html.escape(scenario.vendor.name)}", title_style)]],
            colWidths=[7.3 * inch],
        )
        banner.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(primary_hex)),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ]
            )
        )
        elements.extend([banner, Spacer(1, 6), Paragraph(vendor_block, meta_style)])
    else:
        elements.extend(
            [
                Paragraph("SALES QUOTATION", title_style),
                Spacer(1, 3),
                Paragraph(vendor_block, meta_style),
            ]
        )

    elements.extend([Spacer(1, 6), Paragraph(quote_block, meta_style), Spacer(1, 10)])
    return elements


def _build_pdf_table(
    rows: list[RawDocumentRow],
    headers: tuple[str, ...],
    *,
    primary_hex: str,
    tint_hex: str,
    font_regular: str,
    font_bold: str,
    border_style: int,
    subtotal_label: str | None = None,
    subtotal_value: str | None = None,
) -> Table:
    cell_style = ParagraphStyle(
        "CellText",
        fontName=font_regular,
        fontSize=7.5,
        leading=9.5,
    )
    header_style = ParagraphStyle(
        "HeaderText",
        fontName=font_bold,
        fontSize=8.0,
        leading=10.0,
        textColor=colors.white,
    )

    table_data: list[list[Any]] = [[Paragraph(html.escape(h), header_style) for h in headers]]
    for row in rows:
        cmap = _row_cell_map(row)
        table_data.append([Paragraph(html.escape(cmap[h]), cell_style) for h in headers])

    if subtotal_label and subtotal_value:
        sub_row = [""] * len(headers)
        sub_row[-2] = subtotal_label
        sub_row[-1] = subtotal_value
        table_data.append(sub_row)

    table = Table(table_data, colWidths=_col_widths_for_headers(headers), repeatRows=1)
    style_cmds: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(primary_hex)),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    if border_style == 0:
        style_cmds.append(("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CCCCCC")))
    elif border_style == 1:
        style_cmds.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(tint_hex)]))
        style_cmds.append(("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#DDDDDD")))
    else:
        style_cmds.append(("LINEBELOW", (0, 0), (-1, 0), 1.0, colors.HexColor(primary_hex)))
        style_cmds.append(("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#E0E0E0")))

    if subtotal_label:
        style_cmds.extend(
            [
                ("FONTNAME", (0, -1), (-1, -1), font_bold),
                ("FONTSIZE", (0, -1), (-1, -1), 8),
                ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor(tint_hex)),
                ("LINEABOVE", (0, -1), (-1, -1), 0.8, colors.HexColor(primary_hex)),
            ]
        )
    table.setStyle(TableStyle(style_cmds))
    return table


def render_digital_pdf(scenario: QuoteScenario, out_path: Path, rng: random.Random) -> Path:
    """Render a clean digital multi-column PDF across 24 randomized vendor layout templates."""
    tpl = scenario.template_id
    primary_hex, tint_hex = _PALETTES[tpl % len(_PALETTES)]
    font_regular, font_bold = _FONTS[(tpl // 6) % len(_FONTS)]
    header_style = tpl % 4
    headers = _COLUMN_PERMUTATIONS[(tpl // 4) % len(_COLUMN_PERMUTATIONS)]
    border_style = tpl % 3

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=scenario.quote_number,
        author=scenario.vendor.name,
        invariant=1,
    )
    elements = _build_pdf_header_elements(
        scenario,
        header_style=header_style,
        primary_hex=primary_hex,
        font_regular=font_regular,
        font_bold=font_bold,
    )
    grand_total = sum(r.amount_val for r in scenario.raw_rows)
    table = _build_pdf_table(
        list(scenario.raw_rows),
        headers,
        primary_hex=primary_hex,
        tint_hex=tint_hex,
        font_regular=font_regular,
        font_bold=font_bold,
        border_style=border_style,
        subtotal_label="Quote Total",
        subtotal_value=format_currency(grand_total, scenario.currency_fmt),
    )
    elements.append(table)
    if rng.random() < 0.5:
        note_style = ParagraphStyle("Note", fontName=font_regular, fontSize=7.5, leading=10)
        elements.extend(
            [
                Spacer(1, 10),
                Paragraph(
                    "Terms: Net 30. Prices valid for 30 days. Reference Quote # on remittance.",
                    note_style,
                ),
            ]
        )
    doc.build(elements)
    return out_path


def render_multipage_pdf(scenario: QuoteScenario, out_path: Path, rng: random.Random) -> Path:
    """Render a dense 2-4 page PDF with repeated table headers and per-page subtotals."""
    primary_hex, tint_hex = _PALETTES[scenario.template_id % len(_PALETTES)]
    font_regular, font_bold = _FONTS[scenario.template_id % len(_FONTS)]
    headers = _COLUMN_PERMUTATIONS[scenario.template_id % len(_COLUMN_PERMUTATIONS)]

    rows = list(scenario.raw_rows)
    chunk_size = max(7, min(11, (len(rows) + 2) // 3))
    chunks = [rows[i : i + chunk_size] for i in range(0, len(rows), chunk_size)]
    if len(chunks) == 1 and len(rows) > 4:
        mid = len(rows) // 2
        chunks = [rows[:mid], rows[mid:]]

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.65 * inch,
        title=scenario.quote_number,
        author=scenario.vendor.name,
        invariant=1,
    )
    elements = _build_pdf_header_elements(
        scenario,
        header_style=scenario.template_id % 4,
        primary_hex=primary_hex,
        font_regular=font_regular,
        font_bold=font_bold,
    )
    running_total = 0.0
    total_pages = len(chunks)
    for page_idx, chunk in enumerate(chunks, start=1):
        page_sum = sum(r.amount_val for r in chunk)
        running_total += page_sum
        label = (
            f"Grand Total (P.{page_idx}/{total_pages})"
            if page_idx == total_pages
            else f"Page {page_idx} Subtotal"
        )
        val = running_total if page_idx == total_pages else page_sum
        table = _build_pdf_table(
            chunk,
            headers,
            primary_hex=primary_hex,
            tint_hex=tint_hex,
            font_regular=font_regular,
            font_bold=font_bold,
            border_style=page_idx % 2,
            subtotal_label=label,
            subtotal_value=format_currency(val, scenario.currency_fmt),
        )
        elements.append(table)
        if page_idx < total_pages:
            elements.append(PageBreak())

    def _draw_footer(canvas_obj: Any, doc_obj: Any) -> None:
        canvas_obj.saveState()
        canvas_obj.setFont(font_regular, 8)
        canvas_obj.drawRightString(
            7.9 * inch,
            0.35 * inch,
            f"Quote {scenario.quote_number} — Page {doc_obj.page} of {total_pages}",
        )
        canvas_obj.restoreState()

    doc.build(elements, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    return out_path


def _load_pil_font(size: int, font_idx: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = _SYSTEM_FONT_PATHS[font_idx % len(_SYSTEM_FONT_PATHS)]
    if Path(path).exists():
        return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _apply_scanner_artifacts(img: Image.Image, rng: random.Random) -> Image.Image:
    """Apply realistic rotation, skew, Gaussian blur, noise, and contrast jitter."""
    angle = rng.uniform(-2.5, 2.5)
    bg_color = (246, 244, 240)
    skew = rng.uniform(-0.012, 0.012)
    warped = img.transform(
        img.size,
        Image.Transform.AFFINE,
        (1.0, skew, 0.0, 0.0, 1.0, 0.0),
        resample=Image.Resampling.BICUBIC,
        fillcolor=bg_color,
    )
    rotated = warped.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=bg_color)
    blurred = rotated.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.0)))

    arr = np.asarray(blurred, dtype=np.int16)
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise_sigma = rng.uniform(3.0, 9.0)
    noise = np_rng.normal(0.0, noise_sigma, size=arr.shape).astype(np.int16)
    noisy = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")

    noisy = ImageEnhance.Contrast(noisy).enhance(rng.uniform(0.85, 1.18))
    return ImageEnhance.Brightness(noisy).enhance(rng.uniform(0.92, 1.06))


def _draw_scanned_table(
    draw: ImageDraw.ImageDraw,
    scenario: QuoteScenario,
    *,
    x0: int,
    y: int,
    dpi: int,
    font_sm: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_bold: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> int:
    scale = dpi / 150.0
    col_x = [
        x0,
        x0 + int(55 * scale),
        x0 + int(235 * scale),
        x0 + int(420 * scale),
        x0 + int(760 * scale),
        x0 + int(850 * scale),
        x0 + int(990 * scale),
    ]
    headers = ("Line", "PR #", "Mfr Part #", "Description", "Qty", "Cost", "Amount")
    row_h = int(34 * scale)
    draw.rectangle([x0, y, x0 + int(1120 * scale), y + row_h], fill=(35, 55, 85))
    for cx, title in zip(col_x, headers, strict=True):
        draw.text((cx + 4, y + int(7 * scale)), title, fill=(255, 255, 255), font=font_bold)
    y += row_h

    for idx, row in enumerate(scenario.raw_rows):
        if idx % 2 == 1:
            draw.rectangle([x0, y, x0 + int(1120 * scale), y + row_h], fill=(240, 243, 247))
        desc = row.description[:34]
        vals = (
            row.line_item,
            row.pr_num[:20],
            row.mpn[:18],
            desc,
            row.qty_display,
            row.cost_display,
            row.amount_display,
        )
        for cx, text in zip(col_x, vals, strict=True):
            draw.text((cx + 4, y + int(7 * scale)), text, fill=(20, 20, 20), font=font_sm)
        draw.line([(x0, y + row_h), (x0 + int(1120 * scale), y + row_h)], fill=(200, 200, 200))
        y += row_h
    return y


def render_scanned_pdf(scenario: QuoteScenario, out_path: Path, rng: random.Random) -> Path:
    """Render an image-based PDF at 150-200 DPI with randomized scanner artifacts."""
    dpi = rng.randint(150, 200)
    width = int(8.5 * dpi)
    height = int(11.0 * dpi)
    scale = dpi / 150.0

    img = Image.new("RGB", (width, height), color=(250, 249, 246))
    draw = ImageDraw.Draw(img)
    font_idx = scenario.template_id % len(_SYSTEM_FONT_PATHS)
    font_lg = _load_pil_font(int(26 * scale), font_idx)
    font_md = _load_pil_font(int(17 * scale), font_idx)
    font_sm = _load_pil_font(int(14 * scale), font_idx)

    x0 = int(75 * scale)
    y = int(70 * scale)
    draw.text((x0, y), scenario.vendor.name, fill=(20, 35, 60), font=font_lg)
    y += int(38 * scale)
    draw.text(
        (x0, y),
        f"{scenario.vendor.address}, {scenario.vendor.city_state_zip} | {scenario.vendor.phone}",
        fill=(50, 50, 50),
        font=font_sm,
    )
    y += int(30 * scale)
    draw.text(
        (x0, y),
        f"QUOTE #: {scenario.quote_number}    DATE: {scenario.quote_date}    PO #: {scenario.po_number}",
        fill=(15, 15, 15),
        font=font_md,
    )
    y += int(26 * scale)
    draw.text((x0, y), f"BUYER: {scenario.buyer_name}", fill=(30, 30, 30), font=font_md)
    y += int(42 * scale)

    y = _draw_scanned_table(
        draw,
        scenario,
        x0=x0,
        y=y,
        dpi=dpi,
        font_sm=font_sm,
        font_bold=font_sm,
    )
    total = sum(r.amount_val for r in scenario.raw_rows)
    draw.text(
        (x0 + int(820 * scale), y + int(18 * scale)),
        f"TOTAL: {format_currency(total, scenario.currency_fmt)}",
        fill=(15, 15, 15),
        font=font_md,
    )

    scanned = _apply_scanner_artifacts(img, rng)
    if rng.random() < 0.6:
        scanned = scanned.convert("L")
    buf = io.BytesIO()
    scanned.save(buf, format="JPEG", quality=62, optimize=True)
    buf.seek(0)
    pdf_canvas = rl_canvas.Canvas(str(out_path), pagesize=letter, invariant=1)
    pdf_canvas.setTitle(scenario.quote_number)
    pdf_canvas.setAuthor(scenario.vendor.name)
    pdf_canvas.drawImage(ImageReader(buf), 0, 0, width=letter[0], height=letter[1])
    pdf_canvas.showPage()
    pdf_canvas.save()
    return out_path


def _render_html_masked_xls(scenario: QuoteScenario, out_path: Path) -> Path:
    rows_html = []
    for r in scenario.raw_rows:
        desc = f"{r.description} ({r.ship_note})" if r.ship_note else r.description
        cells = [
            r.line_item,
            "STD-FORM",
            scenario.vendor.name,
            r.vendor_sku,
            r.mpn,
            desc,
            r.pr_num,
            r.qty_display,
            r.cost_display,
            r.amount_display,
            "In Stock",
        ]
        td_str = "".join(f"<td>{html.escape(c)}</td>" for c in cells)
        rows_html.append(f"<tr>{td_str}</tr>")

    doc_html = f"""<html><head><meta charset="utf-8"><title>{html.escape(scenario.quote_number)}</title></head>
<body>
<table border="1">
  <tr><th colspan="11">{html.escape(scenario.vendor.name)} — Vendor Quote Export</th></tr>
  <tr><td colspan="4">Quote #: {html.escape(scenario.quote_number)}</td>
      <td colspan="4">Buyer: {html.escape(scenario.buyer_name)}</td>
      <td colspan="3">PO #: {html.escape(scenario.po_number)}</td></tr>
  <tr>
    <th>Line Item</th><th>Form</th><th>Vendor</th><th>Vendor SKU</th>
    <th>Manufacturer Part Number</th><th>Item Description</th><th>PR #</th>
    <th>Qty</th><th>Cost Price</th><th>Amount</th><th>Lead Time</th>
  </tr>
  {"".join(rows_html)}
</table>
</body></html>
"""
    out_path.write_text(doc_html, encoding="utf-8")
    return out_path


def _render_messy_xlsx(scenario: QuoteScenario, out_path: Path) -> Path:
    wb = openpyxl.Workbook()
    fixed_dt = datetime(2026, 1, 1, 0, 0, 0)
    wb.properties.created = fixed_dt
    wb.properties.modified = fixed_dt
    ws = wb.active
    assert ws is not None
    ws.title = "VendorQuote"

    ws.merge_cells("A1:K1")
    ws["A1"] = f"{scenario.vendor.name} — QUOTATION {scenario.quote_number}"
    ws["A1"].font = Font(bold=True, size=13)
    ws["A1"].alignment = Alignment(horizontal="center")

    ws.merge_cells("A2:K2")
    ws["A2"] = f"Buyer: {scenario.buyer_name} | PO: {scenario.po_number} | Date: {scenario.quote_date}"

    headers = [
        "Line Item",
        "Form",
        "Vendor",
        "Vendor SKU",
        "Manufacturer Part Number",
        "Item Description",
        "PR #",
        "Qty",
        "Cost Price",
        "Amount",
        "Warehouse",
    ]
    ws.append([])
    ws.append(headers)
    header_fill = PatternFill("solid", fgColor="1B365D")
    for cell in ws[4]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = header_fill

    for r in scenario.raw_rows:
        desc = f"{r.description} ({r.ship_note})" if r.ship_note else r.description
        ws.append(
            [
                r.line_item,
                "QTE-2026",
                scenario.vendor.name,
                r.vendor_sku,
                r.mpn,
                desc,
                r.pr_num,
                r.qty_display,
                r.cost_display,
                r.amount_display,
                "KC-WH2",
            ]
        )
    raw_buf = io.BytesIO()
    wb.save(raw_buf)
    raw_buf.seek(0)
    with (
        zipfile.ZipFile(raw_buf, "r") as src_zip,
        zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as dst_zip,
    ):
        for info in src_zip.infolist():
            payload = src_zip.read(info.filename)
            if info.filename == "docProps/core.xml":
                payload = re.sub(
                    rb"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
                    b"2026-01-01T00:00:00Z",
                    payload,
                )
            fixed_info = zipfile.ZipInfo(info.filename, date_time=(2026, 1, 1, 0, 0, 0))
            fixed_info.compress_type = zipfile.ZIP_DEFLATED
            dst_zip.writestr(fixed_info, payload)
    return out_path


def render_html_xls(scenario: QuoteScenario, out_dir: Path, rng: random.Random) -> Path:
    """Render either an HTML-table-masked .xls (50%) or a messy .xlsx workbook (50%)."""
    if rng.random() < 0.5:
        return _render_html_masked_xls(scenario, out_dir / f"{scenario.quote_id}.xls")
    return _render_messy_xlsx(scenario, out_dir / f"{scenario.quote_id}.xlsx")


def render_email_txt(scenario: QuoteScenario, out_path: Path, rng: random.Random) -> Path:
    """Render a messy raw vendor email thread with forwarded headers, inline table, and signature."""
    sep = rng.choice((" | ", "\t", "  |  "))
    header_line = sep.join(
        ("Line", "PR #", "Mfr Part #", "Description", "Qty", "Unit Price", "Ext Amount")
    )
    body_lines = [header_line, "-" * 86]
    for r in scenario.raw_rows:
        desc = f"{r.description} [{r.ship_note}]" if r.ship_note else r.description
        body_lines.append(
            sep.join(
                (
                    r.line_item,
                    r.pr_num or "-",
                    r.mpn,
                    desc,
                    r.qty_display,
                    r.cost_display,
                    r.amount_display,
                )
            )
        )

    total = sum(r.amount_val for r in scenario.raw_rows)
    email_text = (
        f"From: Inside Sales <{scenario.vendor.email}>\n"
        f"To: Purchasing Desk <purchasing@buyer-ops.example.com>\n"
        f"Date: {scenario.quote_date} 09:42:18 -0600\n"
        f"Subject: Fwd: Quote {scenario.quote_number} / {scenario.po_number}\n\n"
        f"Hi team,\n\n"
        f"Forwarding the updated pricing for {scenario.buyer_name}. "
        f"Please reference PO {scenario.po_number} when releasing.\n"
        f"Note: any split deliveries below ship from two regional depots.\n\n"
        f"---------- Forwarded message ---------\n"
        f"From: Quotes Desk <{scenario.vendor.email}>\n"
        f"Quote Number: {scenario.quote_number}\n\n"
        + "\n".join(body_lines)
        + f"\n\nEstimated Total (incl. any freight/tax listed above): "
        f"{format_currency(total, scenario.currency_fmt)}\n\n"
        f"Best regards,\n"
        f"Account Team | {scenario.vendor.name}\n"
        f"{scenario.vendor.address}, {scenario.vendor.city_state_zip}\n"
        f"Direct: {scenario.vendor.phone}\n"
        f"CONFIDENTIALITY NOTICE: This synthetic benchmark email contains no proprietary data.\n"
    )
    out_path.write_text(email_text, encoding="utf-8")
    return out_path


def render_scenario(scenario: QuoteScenario, quotes_dir: Path, rng: random.Random) -> Path:
    """Dispatch rendering to the scenario's archetype handler and return the created file path."""
    quotes_dir.mkdir(parents=True, exist_ok=True)
    if scenario.archetype == "digital_pdf":
        return render_digital_pdf(scenario, quotes_dir / f"{scenario.quote_id}.pdf", rng)
    if scenario.archetype == "scanned_pdf":
        return render_scanned_pdf(scenario, quotes_dir / f"{scenario.quote_id}.pdf", rng)
    if scenario.archetype == "multipage_pdf":
        return render_multipage_pdf(scenario, quotes_dir / f"{scenario.quote_id}.pdf", rng)
    if scenario.archetype == "html_xls":
        return render_html_xls(scenario, quotes_dir, rng)
    if scenario.archetype == "email_txt":
        return render_email_txt(scenario, quotes_dir / f"{scenario.quote_id}.txt", rng)
    raise ValueError(f"Unsupported archetype: {scenario.archetype}")
