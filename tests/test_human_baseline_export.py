"""Unit tests for blinded public pack export and leak assertions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.human_baseline.export_public_pack import (
    ALLOWED_QUOTE_KEYS,
    ExportConfig,
    assert_strictly_blinded,
    export_public_pack,
)
from tests._human_baseline_fixtures import build_export_test_manifest


def test_export_public_pack_generates_blinded_bundle_and_files(tmp_path: Path) -> None:
    manifest_path, records = build_export_test_manifest(tmp_path / "src")
    out_dir = tmp_path / "public_pack"

    public_manifest = export_public_pack(
        ExportConfig(
            manifest_path=manifest_path,
            out_dir=out_dir,
            n_per_archetype=0,
            seed=2027,
        )
    )
    assert public_manifest["schema_version"] == 1
    assert public_manifest["total"] == 3

    manifest_text = (out_dir / "public_manifest.json").read_text(encoding="utf-8")
    assert "Secret Vendor" not in manifest_text
    assert ("a" * 64) not in manifest_text

    for q in public_manifest["quotes"]:
        assert set(q.keys()) == ALLOWED_QUOTE_KEYS
        preview_target = out_dir / q["preview_url"].lstrip("/")
        download_target = out_dir / q["download_url"].lstrip("/")
        assert preview_target.is_file() and preview_target.stat().st_size > 0
        assert download_target.is_file() and download_target.stat().st_size > 0

    assert (out_dir / "quotes" / "q_pdf_1.pdf").read_bytes().startswith(b"%PDF-1.4")
    rendered_html = (out_dir / "quotes" / "q_html_1.html").read_text(encoding="utf-8")
    assert "<script" not in rendered_html.lower()
    assert "HTML Quote Body" in rendered_html
    assert_strictly_blinded(out_dir, records)


def test_assert_strictly_blinded_raises_on_leaked_fields_or_sha256(tmp_path: Path) -> None:
    manifest_path, records = build_export_test_manifest(tmp_path / "src")
    out_dir = tmp_path / "public_pack"
    export_public_pack(
        ExportConfig(manifest_path=manifest_path, out_dir=out_dir, n_per_archetype=0, seed=2027)
    )

    manifest_file = out_dir / "public_manifest.json"
    original_manifest = manifest_file.read_text(encoding="utf-8")

    for forbidden_key, val in (
        ("ground_truth", {"items": []}),
        ("vendor_name", "Leaked"),
        ("sha256", "deadbeef"),
    ):
        tampered = json.loads(original_manifest)
        tampered["quotes"][0][forbidden_key] = val
        manifest_file.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(AssertionError):
            assert_strictly_blinded(out_dir, records)

    manifest_file.write_text(original_manifest, encoding="utf-8")
    txt_preview = out_dir / "quotes" / "q_txt_1.html"
    txt_preview.write_text(txt_preview.read_text(encoding="utf-8") + ("b" * 64), encoding="utf-8")
    with pytest.raises(AssertionError, match="sha256"):
        assert_strictly_blinded(out_dir, records)
