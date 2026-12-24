"""File ingestion handlers for PDF, image, CSV, Excel, and HTML-masked XLS uploads."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".png", ".jpg", ".jpeg", ".csv", ".xlsx", ".xls"}
)


class FileParseError(ValueError):
    """Raised when an uploaded file cannot be accepted or parsed."""


@dataclass(frozen=True)
class ParsedInput:
    """Normalized order input ready for Gemini extraction."""

    source_name: str
    kind: Literal["binary", "text"]
    text_content: str | None = None
    file_bytes: bytes | None = None
    mime_type: str | None = None


def parse_text_input(raw_text: str) -> ParsedInput:
    """Validate and wrap pasted order text."""
    if not raw_text or not raw_text.strip():
        raise FileParseError("Please paste non-empty order text before processing.")
    return ParsedInput(
        source_name="Pasted Text",
        kind="text",
        text_content=f"Order Info:\n{raw_text}",
    )


_CSV_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "cp1252", "latin-1")


def _decode_csv_bytes(file_bytes: bytes) -> str:
    for encoding in _CSV_ENCODINGS:
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise FileParseError("Failed to decode the CSV file with supported encodings.")


def _decode_non_empty_csv(file_bytes: bytes) -> str:
    """Decode CSV bytes using supported encodings and reject blank content."""
    decoded_text = _decode_csv_bytes(file_bytes)
    if not decoded_text.strip():
        raise FileParseError("The uploaded CSV file is empty.")
    return decoded_text


def _is_csv_header_row(row: list[str]) -> bool:
    """Return True when a CSV row contains at least two non-empty cells."""
    return sum(1 for cell in row if cell.strip()) >= 2


def _find_csv_header_index(rows: list[list[str]]) -> int | None:
    """Return the first row index containing at least two non-empty cells."""
    return next((idx for idx, row in enumerate(rows) if _is_csv_header_row(row)), None)


def _join_non_empty_cells(row: list[str]) -> str:
    """Join trimmed non-empty cells from a CSV row with ', '."""
    return ", ".join(cell.strip() for cell in row if cell.strip())


def _format_preamble_lines(preamble_rows: list[list[str]]) -> list[str]:
    """Format non-empty CSV preamble rows as comma-separated metadata strings."""
    raw_lines = [_join_non_empty_cells(row) for row in preamble_rows]
    return [line for line in raw_lines if line]


def _split_csv_preamble(text: str) -> tuple[list[str], str]:
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return [], ""
    header_idx = _find_csv_header_index(rows)
    if header_idx is None or header_idx == 0:
        return [], text

    preamble_lines = _format_preamble_lines(rows[:header_idx])
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows[header_idx:])
    return preamble_lines, buf.getvalue()


def _read_csv_dataframe(table_text: str) -> pd.DataFrame:
    """Parse CSV table text into a DataFrame, raising FileParseError on empty or invalid input."""
    try:
        csv_df = pd.read_csv(io.StringIO(table_text), keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise FileParseError("The uploaded CSV file is empty.") from exc
    except Exception as exc:
        raise FileParseError(
            f"Failed to read the CSV file. It may be corrupted or use an unsupported encoding: {exc}"
        ) from exc

    if csv_df.empty and len(csv_df.columns) == 0:
        raise FileParseError("The uploaded CSV file contains no data.")
    return csv_df


def _format_csv_document(preamble_lines: list[str], csv_df: pd.DataFrame) -> str:
    """Serialize optional preamble metadata and CSV table into the prompt document string."""
    table_csv = csv_df.to_csv(index=False)
    if preamble_lines:
        preamble_block = "\n".join(preamble_lines)
        return f"Document Content (CSV Table):\n{preamble_block}\n\n{table_csv}"
    return f"Document Content (CSV Table):\n{table_csv}"


def _parse_csv(file_bytes: bytes) -> str:
    decoded_text = _decode_non_empty_csv(file_bytes)
    preamble_lines, table_text = _split_csv_preamble(decoded_text)
    csv_df = _read_csv_dataframe(table_text)
    return _format_csv_document(preamble_lines, csv_df)


def _parse_html_tables(file_bytes: bytes) -> str:
    html_text = file_bytes.decode("utf-8", errors="replace")
    html_dfs = pd.read_html(io.StringIO(html_text), keep_default_na=False)
    if not html_dfs:
        raise FileParseError("No HTML tables were found in the uploaded file.")
    tables_text = [
        f"--- Table {idx} ---\n{table_df.to_csv(index=False)}"
        for idx, table_df in enumerate(html_dfs)
    ]
    return "Document Content (Extracted Tables):\n" + "\n\n".join(tables_text)


def _parse_excel(file_bytes: bytes, file_ext: str) -> str:
    engine = "openpyxl" if file_ext == ".xlsx" else "calamine"
    try:
        with pd.ExcelFile(io.BytesIO(file_bytes), engine=engine) as xls:
            sheets_text = [
                f"--- Sheet: {sheet_name} ---\n"
                f"{pd.read_excel(xls, sheet_name=sheet_name, keep_default_na=False).to_csv(index=False)}"
                for sheet_name in xls.sheet_names
            ]
        if not sheets_text:
            raise FileParseError("The uploaded Excel workbook contains no worksheets.")
        return "Document Content (Spreadsheet):\n" + "\n\n".join(sheets_text)
    except FileParseError:
        raise
    except Exception as excel_exc:
        # Many legacy vendor exports save HTML tables with an .xls extension.
        try:
            return _parse_html_tables(file_bytes)
        except Exception:
            raise FileParseError(
                f"Failed to read the Excel file ({file_ext}). "
                f"Ensure it is a valid workbook or HTML table export. Details: {excel_exc}"
            ) from excel_exc


def parse_uploaded_file(
    filename: str,
    file_bytes: bytes,
    *,
    max_bytes: int = MAX_FILE_SIZE_BYTES,
) -> ParsedInput:
    """Validate and parse an uploaded file into a Gemini-ready ParsedInput."""
    if not file_bytes:
        raise FileParseError("The uploaded file is empty.")

    if len(file_bytes) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise FileParseError(
            f"File size exceeds the {limit_mb:.0f} MB limit. "
            "Please compress or split the file and try again."
        )

    file_ext = Path(filename).suffix.lower()
    if file_ext not in SUPPORTED_EXTENSIONS:
        raise FileParseError(
            f"Unsupported file type '{file_ext or '(none)'}'. "
            "Supported formats: PDF, PNG, JPG, JPEG, CSV, XLSX, XLS."
        )

    if file_ext == ".pdf":
        return ParsedInput(
            source_name=filename,
            kind="binary",
            file_bytes=file_bytes,
            mime_type="application/pdf",
        )

    if file_ext in {".png", ".jpg", ".jpeg"}:
        mime = "image/png" if file_ext == ".png" else "image/jpeg"
        return ParsedInput(
            source_name=filename,
            kind="binary",
            file_bytes=file_bytes,
            mime_type=mime,
        )

    if file_ext == ".csv":
        return ParsedInput(
            source_name=filename,
            kind="text",
            text_content=_parse_csv(file_bytes),
        )

    return ParsedInput(
        source_name=filename,
        kind="text",
        text_content=_parse_excel(file_bytes, file_ext),
    )
