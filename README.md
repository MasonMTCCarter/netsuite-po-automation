# NetSuite PO Import Generator

**[Live Demo: netsuite-po-automation.streamlit.app](https://netsuite-po-automation.streamlit.app)**
*(Click **Load Sample Quote** in Step 2, then **Process Order & Generate CSV** to test the full pipeline in 15 seconds with no files or setup required.)*

**NetSuite PO Import Generator** is an open-source Python and Streamlit application built to turn vendor quotes, order confirmations, and spreadsheets (PDF, image, Excel, CSV, or raw text) into clean NetSuite purchase order CSV imports. Rather than relying on manual spreadsheet cleanup, the workflow pairs Google Gemini API extraction with Pydantic validation, configurable PR-to-WBS mapping tables (`project_mappings.example.json`), automated combo PR splitting, and an editable review grid with pre-export checks. Try the interactive public demo with built-in sample data at https://netsuite-po-automation.streamlit.app (ephemeral session; no uploaded files are stored).

## Screenshots

### 1. App Overview & Workflow

![NetSuite PO Import Generator overview showing hero header, 15-second demo callout, 3-step workflow bar, and Step 1 PO Details](docs/screenshots/NetSuite-PO-01-Overview.png)

### 2. Configurable PR & WBS Mappings

![Expanded Configuration & Settings showing the editable project_mappings.example.json session table](docs/screenshots/NetSuite-PO-02-PR-Mappings.png)

### 3. Order-Specific Extraction Rules

![Special Instructions tab showing custom per-order extraction rules](docs/screenshots/NetSuite-PO-03-Special-Instructions.png)

### 4. Sample Quote Input & Processing

![Filled PO-DEMO-2026 details, pasted sample vendor quote text, and Process Order & Generate CSV action bar](docs/screenshots/NetSuite-PO-04-Quote-Input.png)

### 5. Structured AI JSON Debug Output

![Debug Mode Raw AI API Output showing structured JSON parsing of line items, MPNs, PR numbers, and shipping costs](docs/screenshots/NetSuite-PO-05-AI-JSON-Output.png)

### 6. Interactive Review Grid & NetSuite CSV Export

![Step 3 editable review grid showing combo PR split lines 2A and 2B, CSV download bar, and Session Audit Log](docs/screenshots/NetSuite-PO-06-Review-Export.png)

## Key Features

- **One-Click Interactive Demo Mode:** Includes a **📄 Load Sample Quote** button, default `*.example.json` PR/WBS and combo-split fallbacks, one-click **AI Quick Edit** presets, ephemeral session isolation, and a thread-safe per-session / daily rate limiter for safe public hosting.
- **Multi-Format Ingestion:** Supports PDF, PNG, JPG/JPEG, CSV, XLSX, XLS, and legacy HTML-masked `.xls` vendor exports (10 MB upload limit), as well as raw pasted text.
- **Structured AI Extraction & Fallback:** Uses Pydantic v2 schemas (`OrderOutput`, `LineItem`, `QuickEditCommand`) with `tenacity` retries and multi-model fallback chains for both document extraction and Flash-first natural-language **AI Quick Edits**.
- **Deterministic Post-Processing Pipeline:** Coerces numeric fields, consolidates split shipments, splits combo PR rows from config-driven rules (flagging indivisible quantities for review), applies longest-key-first hyphen-safe PR mappings, and recalculates line amounts live.
- **Interactive Review & Pre-Export Validation:** Fragment-isolated Step 3 review grid highlights low-confidence rows (`< 0.8`), supports reactive Step 1 PO/date edits without re-running extraction, offers inline quick-add for unmapped PR numbers, and flags zero-cost rows, missing MPNs, blank PO numbers, unmapped PRs, or duplicate MPNs before export.
- **Hardened Export & Persistence:** Neutralizes spreadsheet formula injection (`=`, `+`, `-`, `@`) on CSV export, sanitizes download filenames, supports optional HMAC-protected password gating (`APP_PASSWORD`), and optionally syncs `project_mappings.json` and `export_history.json` to GitHub via the Contents API (15s timeout, 409 conflict retry/merge, 500-entry cap, and local fallback).
- **Clean Light UI:** Executive light-mode styling with optional drop-in branding (`logo.png` in the project root).

## Sample NetSuite CSV Output

Each export drops the internal `Confidence Score` review column, neutralizes spreadsheet formula prefixes (`=`, `+`, `-`, `@`), and produces a NetSuite-ready CSV (`<PO>_NetSuite_Import.csv`). The `Expected Date` column is included automatically when set in Step 1.

```csv
Line Item,Customer/Project,Custom WBS Task,PO,PR #,Manufacturer Part Number,Item Description,Qty,Cost Price,Amount,Expected Date
1,Acme Corp : Building A Retrofit,100-1 Fabrication,PO1001,100-1,PN-4420-A,Stainless Steel Mounting Bracket,10,14.50,145.00,2027-01-15
2A,Acme Corp : Building A Retrofit,100-1 Fabrication,PO1001,100-1,PN-8810-B,24V Industrial Relay Module,4,32.00,128.00,2027-01-15
2B,Globex Industries : Warehouse Upgrade,200-2 Installation,PO1001,200-2,PN-8810-B,24V Industrial Relay Module,4,32.00,128.00,2027-01-15
```

## Project Structure

```text
app.py                          # Streamlit entrypoint
pyproject.toml                  # Package metadata, runtime/dev dependencies, Ruff & Pytest config
requirements.txt                # Streamlit Community Cloud dependency list
project_mappings.example.json        # Example PR -> NetSuite Customer/Project & WBS Task mappings
split_rules.example.json       # Example combo PR split rules
docs/screenshots/               # UI screenshots embedded in README.md
.streamlit/
└── config.toml                 # Default Streamlit theme configuration
src/netsuite_po/
├── config.py                   # Streamlit Secrets loading (surfaces TOML syntax errors) & combo-split fallback
├── schemas.py                  # Pydantic v2 models (LineItem, OrderOutput, QuickEditCommand, ComboSplitRule, AuditEntry)
├── gemini_client.py            # Unified google-genai client with tenacity retries & multi-model fallback chains
├── parsers.py                  # PDF, image, CSV, XLSX, XLS, and HTML-masked XLS ingestion (10 MB limit)
├── transforms.py               # Deterministic pipeline: coerce -> consolidate -> combo split -> PR map -> recalc -> validate -> sanitize
├── storage.py                  # Hardened GitHub Contents API persistence (timeout=15s, 409 retry/merge, 500-entry cap, example fallback)
├── rate_limit.py               # Thread-safe per-session and shared daily rate limiter for public demo deployments
├── sample_data.py              # Full-feature sample vendor quote & one-click AI Quick Edit presets
└── ui.py                       # Clean light-mode header, Step 1/2/3 UI, sample loader, inline PR quick-add & Audit Log
tests/
├── test_gemini_client.py
├── test_parsers.py
├── test_storage.py
├── test_transforms.py
└── test_ui_helpers.py
```

## Quick Start

### 1. Install dependencies

Using `uv` (recommended):

```bash
uv venv
uv pip install -e ".[dev]"
```

Or using standard `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. *(Optional)* Customize local configuration files

By default, the app automatically falls back to `project_mappings.example.json` and `split_rules.example.json` when local runtime files are not present. Copy them only if you want to customize your own persistent local rules:

```bash
cp project_mappings.example.json project_mappings.json
cp split_rules.example.json split_rules.json
```

*(Optional)* Drop a `logo.png` file in the project root to display a custom logo in the header and login screen. Local runtime files (`project_mappings.json`, `split_rules.json`, `export_history.json`, `logo.png`, and `.streamlit/secrets.toml`) are gitignored.

### 3. Configure Streamlit Secrets

Create `.streamlit/secrets.toml` with at least `GEMINI_API_KEY`:

```toml
GEMINI_API_KEY = "your-gemini-api-key"

# Optional: password gate (omit for passwordless local development or public demos)
# APP_PASSWORD = "your-shared-password"

# Optional: GitHub persistence for project_mappings.json and export_history.json
# GITHUB_TOKEN = "github_pat_..."
# GITHUB_DATA_REPO = "owner/private-data-repo"
# GITHUB_DATA_BRANCH = "data"

# Optional: company name referenced in the prompt's "no PR guessing" rule
# COMPANY_NAME = "Acme Corp"
```

### 4. Run the app

```bash
uv run streamlit run app.py
```

## Testing & Linting

```bash
# Run the full unit test suite (40 tests)
uv run pytest -v

# Lint and format check with Ruff
uvx ruff check .
uvx ruff format --check .
```

## Streamlit Secrets Reference

| Secret | Required | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | Yes | Google Gemini API key used for order extraction and AI Quick Edits via `google-genai`. |
| `GITHUB_TOKEN` | No | GitHub Personal Access Token for reading/syncing `project_mappings.json` and `export_history.json`. Use a **fine-grained PAT** scoped **only** to the target repository with `Contents: Read and write` permission. |
| `GITHUB_REPO` | No | Default GitHub repository in `owner/repo` format used for persistence if `GITHUB_DATA_REPO` is not set. |
| `GITHUB_BRANCH` | No | Default GitHub branch (defaults to `"main"`) used if `GITHUB_DATA_BRANCH` is not set. |
| `GITHUB_DATA_REPO` | No | Optional separate `owner/repo` target for runtime data (`project_mappings.json` and `export_history.json`). Checked first on startup before falling back to local `project_mappings.json`. |
| `GITHUB_DATA_BRANCH` | No | Optional separate branch target for runtime data commits (e.g., `"data"`) so commits do not trigger Streamlit Community Cloud rebuilds on `main`. |
| `APP_PASSWORD` | No | Optional shared password enforced via `hmac.compare_digest` before any API keys, mappings, or UI load. Leave unset for passwordless local development. |
| `COMPANY_NAME` | No | Optional company name referenced as an example in the extraction prompt's "no PR guessing" rule. |
| `SPLIT_RULES` | No | Optional JSON string (or TOML array/table) defining combo PR split rules using the schema `[{"patterns": ["100-1/2"], "targets": ["100-1", "100-2"]}]`. Falls back to a local `split_rules.json` file if unset. |
