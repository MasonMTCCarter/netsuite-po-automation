# KU H1 Human Manual Baseline — Cloudflare Pages + D1 Bundle

Public, zero-ground-truth deployment bundle for running the blinded 10-quote KU H1 Human Manual Baseline study across an external participant cohort via Cloudflare Pages, Pages Functions, and D1.

## Privacy & Blinding Guarantees

- **Zero ground truth or hints in public assets:** `public_manifest.json` and `public/quotes/` contain only `quote_id`, `po_number`, `file_ext`, `preview_url`, `download_url`, and sanitized/pre-rendered quote previews.
- **Zero PII stored:** Only anonymous browser-generated UUIDs (`ku_h1_participant_id`), optional cohort/invite codes, coarse viewport/device metadata, line-item entries, and interaction telemetry are persisted. No names, emails, or IP addresses are stored.
- **Per-participant counterbalancing:** `POST /api/session` deterministically shuffles the authoritative 10-quote pool per `participant_id` (FNV-1a + Mulberry32 Fisher-Yates) to control order and fatigue effects.

## Prerequisites

- Python 3.11+ virtual environment (`.venv`) from the repository root
- Node.js + [Wrangler CLI](https://developers.cloudflare.com/workers/wrangler/) (`npm install -g wrangler` or `npx wrangler`)

## 1. Export the Blinded Public Pack

Run from the repository root (outputs to `benchmarks/human_baseline/cloudflare/public/`, gitignored):

```bash
.venv/bin/python -m benchmarks.human_baseline.export_public_pack \
  --manifest benchmarks/data/real_world/manifest.jsonl \
  --out-dir benchmarks/human_baseline/cloudflare/public \
  --n-per-archetype 2 \
  --seed 2027
```

This pre-renders `.xlsx`/`.xls`/`.html`/`.txt` quotes into sanitized static `.html` previews, copies `.pdf` files directly into `public/quotes/`, writes `public/public_manifest.json`, and asserts zero forbidden keys or metadata values leak into the public bundle.

## 2. Create & Configure the Cloudflare D1 Database

From `benchmarks/human_baseline/cloudflare/`:

```bash
cd benchmarks/human_baseline/cloudflare
wrangler d1 create ku-h1-baseline-db
```

Copy the printed `database_id` UUID into `benchmarks/human_baseline/cloudflare/wrangler.toml`:

```toml
database_id = "<your-d1-database-uuid>"
```

Apply the initial D1 schema migration:

```bash
# Local preview database
wrangler d1 migrations apply ku-h1-baseline-db --local

# Remote production database
wrangler d1 migrations apply ku-h1-baseline-db --remote
```

## 3. Set the Offline Export Secret

Generate a strong random bearer token and configure it as a Cloudflare Pages secret:

```bash
wrangler pages secret put EXPORT_TOKEN --project-name=ku-h1-human-baseline
```

*(For local `wrangler pages dev`, put `EXPORT_TOKEN=<your-local-secret>` in a gitignored `.dev.vars` file inside `benchmarks/human_baseline/cloudflare/`.)*

## 4. Local Preview (Optional)

```bash
wrangler pages dev ./public --d1=DB=ku-h1-baseline-db
```

## 5. Deploy to Cloudflare Pages

From `benchmarks/human_baseline/cloudflare/`:

```bash
wrangler pages deploy ./public --project-name=ku-h1-human-baseline
```

In the Cloudflare Dashboard (**Pages > ku-h1-human-baseline > Settings > Functions > D1 database bindings**), confirm `DB` is bound to `ku-h1-baseline-db` for Production (and Preview if desired).

## 6. Pull & Score Cohort Results Offline

Once participants complete the study, pull the raw submissions from `GET /api/export` and score the cohort locally against the private `manifest.jsonl`:

```bash
export H1_EXPORT_TOKEN="<your-export-token>"

.venv/bin/python -m benchmarks.human_baseline.pull_and_score \
  --manifest benchmarks/data/real_world/manifest.jsonl \
  --api-url https://ku-h1-human-baseline.pages.dev/api/export \
  --output-dir benchmarks/runs/real_world/human/cohort
```

Or score from a saved export JSON snapshot:

```bash
curl -fsSL -H "Authorization: Bearer $H1_EXPORT_TOKEN" \
  https://ku-h1-human-baseline.pages.dev/api/export \
  -o /tmp/h1_export.json

.venv/bin/python -m benchmarks.human_baseline.pull_and_score \
  --manifest benchmarks/data/real_world/manifest.jsonl \
  --export-json /tmp/h1_export.json \
  --output-dir benchmarks/runs/real_world/human/cohort
```

This writes per-participant `h1_predictions.jsonl` and `h1_telemetry.jsonl` plus an aggregate `cohort_summary.json` (mean ± SD, median/IQR, per-field dwell stats, labor ROI, pairwise inter-annotator agreement, and junk-run flags).
