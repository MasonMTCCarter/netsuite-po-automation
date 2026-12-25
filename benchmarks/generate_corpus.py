"""Deterministic synthetic procurement quote corpus generator for KU Spring 2027 benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from faker import Faker

from benchmarks.catalog import ARCHETYPES, get_split_catalog
from benchmarks.renderers import render_scenario
from benchmarks.scenarios import QuoteScenario, build_quote_scenario


def compute_sha256(file_path: Path) -> str:
    """Return the hex SHA-256 checksum matching `shasum -a 256`."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scenario_to_manifest_record(
    scenario: QuoteScenario,
    *,
    split_dir: Path,
    rendered_path: Path,
) -> dict[str, Any]:
    return {
        "quote_id": scenario.quote_id,
        "split": scenario.split,
        "archetype": scenario.archetype,
        "file_path": str(rendered_path.relative_to(split_dir)),
        "sha256": compute_sha256(rendered_path),
        "vendor_name": scenario.vendor.name,
        "po_number": scenario.po_number,
        "quote_number": scenario.quote_number,
        "template_id": scenario.template_id,
        "edge_cases": scenario.edge_cases.to_dict(),
        "split_shipment_mpns": list(scenario.split_shipment_mpns),
        "freight_tax_labels": list(scenario.freight_tax_labels),
        "ground_truth": scenario.ground_truth.model_dump(by_alias=True),
    }


def generate_split(
    *,
    split: str,
    output_dir: Path,
    per_archetype: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Generate one split ('train' or 'test') with `per_archetype` quotes per archetype."""
    split_offset = 0 if split == "train" else 100_000
    rng = random.Random(seed + split_offset)
    fake = Faker("en_US")
    fake.seed_instance(seed + split_offset)
    catalog = get_split_catalog(split)

    split_dir = output_dir / split
    quotes_dir = split_dir / "quotes"
    quotes_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    global_idx = 0
    for archetype in ARCHETYPES:
        for local_idx in range(1, per_archetype + 1):
            global_idx += 1
            quote_id = f"{split}_{archetype}_{local_idx:04d}"
            scenario = build_quote_scenario(
                quote_id=quote_id,
                split=split,
                archetype=archetype,
                index=global_idx,
                catalog=catalog,
                rng=rng,
                fake=fake,
            )
            rendered_path = render_scenario(scenario, quotes_dir, rng)
            records.append(
                _scenario_to_manifest_record(
                    scenario,
                    split_dir=split_dir,
                    rendered_path=rendered_path,
                )
            )

    manifest_path = split_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def build_variance_subset(
    test_records: list[dict[str, Any]],
    *,
    per_archetype: int,
    seed: int,
) -> list[str]:
    """Deterministically sample a stratified subset of test quote IDs (20 per archetype)."""
    rng = random.Random(seed + 999_999)
    by_arch: dict[str, list[str]] = {arch: [] for arch in ARCHETYPES}
    for rec in test_records:
        by_arch[rec["archetype"]].append(rec["quote_id"])

    selected: list[str] = []
    for arch in ARCHETYPES:
        pool = list(by_arch[arch])
        sample_n = min(per_archetype, len(pool))
        selected.extend(sorted(rng.sample(pool, sample_n)))
    return selected


def generate_corpus(
    *,
    output_dir: Path,
    per_archetype: int = 100,
    seed: int = 2027,
    splits: tuple[str, ...] = ("train", "test"),
    variance_per_archetype: int = 20,
) -> dict[str, Any]:
    """Generate requested splits and stratified variance_subset_ids.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"seed": seed, "per_archetype": per_archetype, "splits": {}}
    test_records: list[dict[str, Any]] = []

    for split in splits:
        records = generate_split(
            split=split,
            output_dir=output_dir,
            per_archetype=per_archetype,
            seed=seed,
        )
        summary["splits"][split] = len(records)
        if split == "test":
            test_records = records

    if test_records:
        subset_ids = build_variance_subset(
            test_records,
            per_archetype=variance_per_archetype,
            seed=seed,
        )
        subset_path = output_dir / "variance_subset_ids.json"
        subset_path.write_text(json.dumps(subset_ids, indent=2) + "\n", encoding="utf-8")
        summary["variance_subset_count"] = len(subset_ids)

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic synthetic procurement quotes for NetSuite PO benchmarking."
    )
    parser.add_argument("--seed", type=int, default=2027, help="Deterministic RNG seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/data"),
        help="Destination directory for train/test splits and manifests.",
    )
    parser.add_argument(
        "--per-archetype",
        type=int,
        default=100,
        help="Number of quotes per archetype per split (default: 100 -> 500 per split).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "test"),
        default=["train", "test"],
        help="Which splits to generate.",
    )
    parser.add_argument(
        "--variance-per-archetype",
        type=int,
        default=20,
        help="Number of stratified test quote IDs per archetype in variance_subset_ids.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = generate_corpus(
        output_dir=args.output_dir,
        per_archetype=args.per_archetype,
        seed=args.seed,
        splits=tuple(args.splits),
        variance_per_archetype=args.variance_per_archetype,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
