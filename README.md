# NetSuite PO Import Generator (v2)

A modular Streamlit application that extracts purchase order line items and shipping costs from PDFs, images, Excel workbooks (`.xlsx`, `.xls`, and HTML-masked `.xls`), CSV files, or pasted text using the official `google-genai` SDK, maps PR numbers to NetSuite Customer/Project and WBS Task values, and exports sanitized NetSuite-ready CSV files.

## v2 Modular Architecture

```text
app.py                          # Thin Streamlit Community Cloud entrypoint
pyproject.toml                  # Package metadata, runtime/dev deps, Ruff & Pytest config
requirements.txt                # Streamlit Community Cloud dependency list
src/netsuite_po/
├── config.py                   # Streamlit Secrets loading (surfaces TOML syntax errors) & HMAC auth gate
├── schemas.py                  # Pydantic v2 models (LineItem, OrderOutput, QuickEditCommand, ComboSplitRule, AuditEntry)
├── gemini_client.py            # Unified google-genai client with tenacity retries & multi-model fallback chain
├── parsers.py                  # PDF, image, CSV, XLSX, XLS, and HTML-masked XLS ingestion (10 MB limit)
├── transforms.py               # Deterministic pipeline: coerce -> consolidate -> combo split -> PR map -> recalc -> sanitize
├── storage.py                  # Hardened GitHub Contents API persistence (timeout=15s, 409 retry/merge, 500-entry cap, remote read fallback)
└── ui.py                       # Cached logo rendering, themed header, Dark/Light theme, Step 1/2/3 UI & Audit Log
tests/
├── test_transforms.py
├── test_storage.py
├── test_gemini_client.py
├── test_parsers.py
└── test_ui_helpers.py
```

## Local Development (`uv` Workflow)

1. Create a virtual environment and install the package with dev dependencies:
   ```bash
   uv venv
   uv pip install -e ".[dev]"
   ```
2. Copy the example configuration templates if needed:
   ```bash
   cp pr_mappings.example.json pr_mappings.json
   cp combo_splits.example.json combo_splits.json
   ```
3. Create `.streamlit/secrets.toml` with at least `GEMINI_API_KEY` (see the table below).
4. Run the Streamlit app locally:
   ```bash
   uv run streamlit run app.py
   ```

## Testing, Linting & Verification

```bash
# Run full unit test suite
uv run pytest -v

# Lint and format check with Ruff
uvx ruff check .
uvx ruff format --check .
```

## Streamlit Secrets Reference

| Secret | Required | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | Yes | Google Gemini API key used for order extraction and AI Quick Edits via `google-genai`. |
| `GITHUB_TOKEN` | No | GitHub Personal Access Token for reading/syncing `pr_mappings.json` and `audit_log.json`. Use a **fine-grained PAT** scoped **only** to the target repository with `Contents: Read and write` permission. |
| `GITHUB_REPO` | No | Default GitHub repository in `owner/repo` format used for persistence if `GITHUB_DATA_REPO` is not set. |
| `GITHUB_BRANCH` | No | Default GitHub branch (defaults to `"main"`) used if `GITHUB_DATA_BRANCH` is not set. |
| `GITHUB_DATA_REPO` | No | Optional separate `owner/repo` target for runtime data (`pr_mappings.json` and `audit_log.json`). Checked first on startup before falling back to local `pr_mappings.json`. |
| `GITHUB_DATA_BRANCH` | No | Optional separate branch target for runtime data commits (e.g., `"data"`) so commits do not trigger Streamlit Community Cloud rebuilds on `main`. |
| `APP_PASSWORD` | No | Optional shared password enforced via `hmac.compare_digest` before any API keys, mappings, or UI load. Leave unset for passwordless local development. |
| `COMPANY_NAME` | No | Optional company name referenced as an example in the extraction prompt's "no PR guessing" rule. |
| `COMBO_SPLITS` | No | Optional JSON string (or TOML array/table) defining combo PR split rules using the schema `[{"patterns": ["100-1/2"], "targets": ["100-1", "100-2"]}]`. Falls back to a local `combo_splits.json` file if unset. |
