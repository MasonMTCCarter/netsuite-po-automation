"""Export a strictly blinded, pre-rendered static quote pack for Cloudflare Pages."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks.human_baseline.preview import render_quote_preview
from benchmarks.human_baseline.subset import load_jsonl, select_stratified_subset

ALLOWED_QUOTE_KEYS: frozenset[str] = frozenset(
    {"quote_id", "po_number", "file_ext", "preview_url", "download_url"}
)

FORBIDDEN_KEYS: tuple[str, ...] = (
    "ground_truth",
    "edge_cases",
    "split_shipment_mpns",
    "freight_tax_labels",
    "vendor_name",
    "sha256",
)

EXTRA_INTERNAL_KEYS: tuple[str, ...] = (
    "archetype",
    "split",
    "quote_number",
    "template_id",
    "file_path",
)

_ALL_DISALLOWED_KEYS: frozenset[str] = frozenset(FORBIDDEN_KEYS + EXTRA_INTERNAL_KEYS)
_FORBIDDEN_PROP_RE = re.compile(
    r'"(?:' + "|".join(re.escape(k) for k in FORBIDDEN_KEYS + EXTRA_INTERNAL_KEYS) + r')"\s*:'
)
_TEXT_SCAN_EXTS: frozenset[str] = frozenset({".json", ".html", ".htm", ".txt", ".js", ".css"})
_SLUG_KEYS: tuple[str, ...] = ("quote_id", "preview_url", "download_url")
_SCALAR_SENSITIVE_FIELDS: tuple[str, ...] = ("vendor_name", "archetype", "quote_number")
_LIST_SENSITIVE_FIELDS: tuple[str, ...] = ("freight_tax_labels", "split_shipment_mpns")
_GT_SENSITIVE_FIELDS: tuple[str, ...] = ("Manufacturer Part Number", "Item Description")


@dataclass(frozen=True)
class ExportConfig:
    """Configuration for exporting a strictly blinded public quote pack."""

    manifest_path: Path
    out_dir: Path
    n_per_archetype: int = 2
    seed: int = 2027
    quote_ids: list[str] | None = None


def _collect_dict_disallowed_keys(node: dict[str, Any], prefix: str) -> list[str]:
    hits: list[str] = []
    for key, value in node.items():
        path = f"{prefix}.{key}"
        if str(key) in _ALL_DISALLOWED_KEYS:
            hits.append(path)
        hits.extend(_collect_disallowed_keys(value, path))
    return hits


def _collect_disallowed_keys(node: Any, prefix: str = "$") -> list[str]:
    if isinstance(node, dict):
        return _collect_dict_disallowed_keys(node, prefix)
    if isinstance(node, list):
        hits: list[str] = []
        for idx, item in enumerate(node):
            hits.extend(_collect_disallowed_keys(item, f"{prefix}[{idx}]"))
        return hits
    return []


def _redact_quote_slugs(entry: Any) -> None:
    if not isinstance(entry, dict):
        return
    for slug_key in _SLUG_KEYS:
        if slug_key in entry:
            entry[slug_key] = "<REDACTED_SLUG>"


def _scrub_manifest_slugs(manifest_payload: dict[str, Any]) -> str:
    """Redact quote_id/preview_url/download_url slugs before value-leakage substring scans."""
    scrubbed = json.loads(json.dumps(manifest_payload))
    for entry in scrubbed.get("quotes", []):
        _redact_quote_slugs(entry)
    return json.dumps(scrubbed, ensure_ascii=False).lower()


def _collect_scalar_sensitive(rec: dict[str, Any]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for field in _SCALAR_SENSITIVE_FIELDS:
        val = str(rec.get(field, "")).strip()
        if len(val) >= 3:
            out.append((field, val))
    return out


def _collect_list_sensitive(rec: dict[str, Any]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for list_field in _LIST_SENSITIVE_FIELDS:
        for item in rec.get(list_field) or []:
            val = str(item).strip()
            if len(val) >= 3:
                out.append((list_field, val))
    return out


def _collect_gt_item_sensitive(rec: dict[str, Any]) -> list[tuple[str, str]]:
    gt = rec.get("ground_truth") or {}
    out: list[tuple[str, str]] = []
    for gt_item in gt.get("items") or []:
        for item_field in _GT_SENSITIVE_FIELDS:
            val = str(gt_item.get(item_field, "")).strip()
            if len(val) >= 4:
                out.append((f"ground_truth.{item_field}", val))
    return out


def _collect_sensitive_values(source_records: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Extract non-empty ground-truth/hint values that must never appear in public_manifest.json."""
    sensitive: list[tuple[str, str]] = []
    for rec in source_records:
        sensitive.extend(_collect_scalar_sensitive(rec))
        sensitive.extend(_collect_list_sensitive(rec))
        sensitive.extend(_collect_gt_item_sensitive(rec))
    return sensitive


def _scan_output_files_for_leaks(out_dir: Path, sha_values: list[str]) -> None:
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _TEXT_SCAN_EXTS:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        prop_match = _FORBIDDEN_PROP_RE.search(text)
        if prop_match:
            raise AssertionError(
                f"Forbidden JSON property pattern {prop_match.group(0)!r} found in {path}"
            )
        text_lower = text.lower()
        if any(sha and sha in text_lower for sha in sha_values):
            raise AssertionError(f"Source sha256 value leaked in {path}")


def _verify_quote_files(out_dir: Path, quotes: list[dict[str, Any]]) -> None:
    out_resolved = out_dir.resolve()
    for idx, q in enumerate(quotes):
        if set(q.keys()) != ALLOWED_QUOTE_KEYS:
            raise AssertionError(
                f"Quote entry {idx} has keys {sorted(q.keys())}, expected {sorted(ALLOWED_QUOTE_KEYS)}"
            )
        for url_key in ("preview_url", "download_url"):
            rel_url = str(q[url_key]).lstrip("/")
            target = (out_dir / rel_url).resolve()
            if not target.is_relative_to(out_resolved):
                raise AssertionError(f"URL escapes out_dir: {q[url_key]}")
            if not target.is_file() or target.stat().st_size == 0:
                raise AssertionError(f"Referenced file missing or empty for {url_key}: {target}")


def _extract_sha_values(source_records: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for rec in source_records:
        sha = str(rec.get("sha256", "")).strip().lower()
        if sha:
            out.append(sha)
    return out


def _assert_no_sensitive_leaks(
    manifest_payload: dict[str, Any], source_records: list[dict[str, Any]]
) -> None:
    scrubbed_text = _scrub_manifest_slugs(manifest_payload)
    for field_name, sensitive_val in _collect_sensitive_values(source_records):
        if sensitive_val.lower() in scrubbed_text:
            raise AssertionError(
                f"Sensitive metadata {field_name}={sensitive_val!r} leaked in public_manifest.json"
            )


def assert_strictly_blinded(out_dir: Path, source_records: list[dict[str, Any]]) -> None:
    """Assert public_manifest.json and quotes/ contain zero ground truth, hints, or sha256."""
    manifest_file = out_dir / "public_manifest.json"
    if not manifest_file.is_file():
        raise AssertionError(f"Missing public_manifest.json in {out_dir}")

    manifest_payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    key_hits = _collect_disallowed_keys(manifest_payload)
    if key_hits:
        raise AssertionError(f"Disallowed keys found in public_manifest.json: {key_hits}")

    quotes = manifest_payload.get("quotes")
    if not isinstance(quotes, list) or not quotes:
        raise AssertionError("public_manifest.json must contain a non-empty quotes list.")

    _verify_quote_files(out_dir, quotes)
    _scan_output_files_for_leaks(out_dir, _extract_sha_values(source_records))
    _assert_no_sensitive_leaks(manifest_payload, source_records)


def _resolve_source_file(manifest_root: Path, rec: dict[str, Any]) -> Path:
    src_path = (manifest_root / str(rec["file_path"])).resolve()
    if not src_path.is_relative_to(manifest_root):
        raise ValueError(f"Manifest file_path escapes manifest directory: {rec['file_path']}")
    if not src_path.is_file():
        raise FileNotFoundError(f"Quote source file not found: {src_path}")
    return src_path


def _is_valid_export_quote_id(quote_id: str) -> bool:
    if not quote_id:
        return False
    return not any(token in quote_id for token in ("/", "\\", ".."))


def _export_single_quote(
    rec: dict[str, Any],
    manifest_root: Path,
    quotes_dir: Path,
) -> dict[str, Any]:
    quote_id = str(rec["quote_id"]).strip()
    if not _is_valid_export_quote_id(quote_id):
        raise ValueError(f"Invalid quote_id for export: {quote_id!r}")

    src_path = _resolve_source_file(manifest_root, rec)
    ext = src_path.suffix.lower()

    if ext == ".pdf":
        dest_name = f"{quote_id}.pdf"
        shutil.copyfile(src_path, quotes_dir / dest_name)
    else:
        dest_name = f"{quote_id}.html"
        _, body = render_quote_preview(src_path)
        (quotes_dir / dest_name).write_bytes(body)

    url = f"/quotes/{dest_name}"
    return {
        "quote_id": quote_id,
        "po_number": str(rec.get("po_number", "")),
        "file_ext": ext,
        "preview_url": url,
        "download_url": url,
    }


def export_public_pack(config: ExportConfig) -> dict[str, Any]:
    """Select the blinded quote subset, pre-render previews, and write public_manifest.json."""
    manifest_records = load_jsonl(config.manifest_path)
    if not manifest_records:
        raise ValueError(f"Manifest is empty or missing: {config.manifest_path}")

    subset = select_stratified_subset(
        manifest_records,
        n_per_archetype=config.n_per_archetype,
        seed=config.seed,
        quote_ids=config.quote_ids,
    )
    if not subset:
        raise ValueError("No quotes matched selection criteria.")

    quotes_dir = config.out_dir / "quotes"
    if quotes_dir.exists():
        shutil.rmtree(quotes_dir)
    quotes_dir.mkdir(parents=True, exist_ok=True)

    manifest_root = config.manifest_path.parent.resolve()
    public_quotes = [_export_single_quote(rec, manifest_root, quotes_dir) for rec in subset]

    public_manifest = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "seed": config.seed,
        "total": len(public_quotes),
        "quotes": public_quotes,
    }
    (config.out_dir / "public_manifest.json").write_text(
        json.dumps(public_manifest, indent=2) + "\n", encoding="utf-8"
    )
    assert_strictly_blinded(config.out_dir, subset)
    return public_manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a strictly blinded public quote pack for Cloudflare Pages."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("benchmarks/data/real_world/manifest.jsonl"),
        help="Path to private benchmark manifest.jsonl.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmarks/human_baseline/cloudflare/public"),
        help="Output directory where public_manifest.json and quotes/ will be written.",
    )
    parser.add_argument(
        "--n-per-archetype",
        type=int,
        default=2,
        help="Number of quotes per archetype (default 2 -> 10 quotes; 0 = all).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2027,
        help="Deterministic seed for stratified subset selection.",
    )
    parser.add_argument(
        "--quote-ids",
        type=str,
        default="",
        help="Optional comma-separated quote_ids overriding stratified selection.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    explicit_ids = [qid.strip() for qid in args.quote_ids.split(",") if qid.strip()] or None
    manifest = export_public_pack(
        ExportConfig(
            manifest_path=args.manifest,
            out_dir=args.out_dir,
            n_per_archetype=args.n_per_archetype,
            seed=args.seed,
            quote_ids=explicit_ids,
        )
    )
    print(
        f"Exported {manifest['total']} blinded quotes to {args.out_dir} "
        "(strict blinding assertions passed)."
    )


if __name__ == "__main__":
    main()
