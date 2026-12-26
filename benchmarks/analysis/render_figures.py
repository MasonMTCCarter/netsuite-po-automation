"""Publication-grade PNG (300 DPI) + SVG figure renderer (isolated via uv run --with matplotlib)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

KU_BLUE = "#0051BA"
KU_CRIMSON = "#E8000D"
KU_GOLD = "#FFC82D"
KU_GRAY = "#85898A"
DARK_TEXT = "#1F2937"

MODALITY_COLORS: dict[str, str] = {
    "cloud_ocr_md": KU_GRAY,
    "page_jpegs": KU_BLUE,
    "native_pdf": KU_CRIMSON,
    "local_ocr": KU_GOLD,
}
MODALITY_LABELS: dict[str, str] = {
    "cloud_ocr_md": "Cloud OCR Markdown",
    "page_jpegs": "Page JPEGs (Vision)",
    "native_pdf": "Native PDF",
    "local_ocr": "Local OCR",
}

_ARCH_ORDER: tuple[str, ...] = (
    "digital_pdf",
    "email_txt",
    "html_xls",
    "multipage_pdf",
    "scanned_pdf",
)
_ARCH_LABELS: dict[str, str] = {
    "digital_pdf": "Digital",
    "email_txt": "Email",
    "html_xls": "HTML/XLS",
    "multipage_pdf": "Multi-Pg",
    "scanned_pdf": "Scanned",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": DARK_TEXT,
            "ytick.color": DARK_TEXT,
            "text.color": DARK_TEXT,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
        }
    )


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def _index_contenders(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {f"{r['split']}:{r['contender_id']}": r for r in summary["contenders"]}


_FIG1_OFFSETS: dict[str, tuple[float, float, str]] = {
    "F3": (-10, -2, "right"),
    "G3": (8, 2, "left"),
    "F2": (-9, -6, "right"),
    "F2-Vision": (9, 8, "left"),
    "G5": (9, -8, "left"),
    "F1": (9, -4, "left"),
    "G6": (-12, -2, "right"),
    "G7": (9, -14, "left"),
    "G8": (-10, 12, "right"),
    "G4": (9, 10, "left"),
    "Cohere-Command-A-Text": (-12, -16, "right"),
    "G10": (0, 28, "center"),
    "F4": (-10, 12, "right"),
    "Cohere-Command-A-Plus-Vision": (-14, -44, "right"),
    "Groq-gpt-oss-120b": (16, -8, "left"),
    "G2": (-10, 18, "right"),
    "CF-Llama4-Scout": (10, 18, "left"),
    "G9": (14, 2, "left"),
    "Cohere-Command-A-Vision": (10, -10, "left"),
    "F5-Vision": (-10, 2, "right"),
    "F5-Text": (9, -4, "left"),
    "G1-TierR": (-10, 4, "right"),
}


def _render_fig1_pareto(summary: dict[str, Any], out_dir: Path) -> None:
    rows = [
        r
        for r in summary["contenders"]
        if r["split"] == "tier_r_35"
        and r["tier"] != "routing_sweep"
        and r["overall"]["latency_s"]["median"] is not None
        and r["overall"]["latency_s"]["median"] > 0
    ]
    fig, ax = plt.subplots(figsize=(10.4, 6.4))
    seen_mod: set[str] = set()

    for r in rows:
        lat = float(r["overall"]["latency_s"]["median"])
        f1 = float(r["overall"]["fields"]["Manufacturer Part Number"]["f1"])
        ci = r["bootstrap_mpn_ci"]
        yerr = [[max(0.0, f1 - ci["low"])], [max(0.0, ci["high"] - f1)]]
        mod = r["modality"]
        color = MODALITY_COLORS.get(mod, KU_GRAY)
        lbl = MODALITY_LABELS.get(mod, mod) if mod not in seen_mod else None
        seen_mod.add(mod)
        ax.errorbar(
            lat,
            f1,
            yerr=yerr,
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.05,
            capsize=2.4,
            markersize=7.2,
            markeredgecolor="white",
            markeredgewidth=0.7,
            alpha=0.9,
            label=lbl,
            zorder=3,
        )
        cid = r["contender_id"]
        dx, dy, ha = _FIG1_OFFSETS.get(cid, (8, 4, "left"))
        short_lbl = cid.replace("Cohere-Command-A-Plus-Vision", "Cohere A+ Vis").replace(
            "Cohere-Command-A-Vision", "Cohere A Vis"
        ).replace("Cohere-Command-A-Text", "Cohere A Text").replace(
            "Groq-gpt-oss-120b", "Groq-120b"
        ).replace("CF-Llama4-Scout", "CF-Scout")
        if r["integrity"]["executed_ok"] < r["integrity"]["total_manifest_quotes"]:
            short_lbl = f"{short_lbl}*"
        ax.annotate(
            short_lbl,
            (lat, f1),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.4,
            ha=ha,
            va="center",
            color=DARK_TEXT,
            arrowprops={"arrowstyle": "-", "color": "#CBD5E1", "lw": 0.6},
            zorder=4,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Median Latency per Quote (s, log scale)")
    ax.set_ylabel("Tier-R Micro MPN F1 (95% Bootstrap CI)")
    ax.set_title("Tier-R (n=35) Accuracy vs. Latency Pareto by Input Modality")
    ax.set_ylim(-0.02, 1.09)
    ax.grid(True, which="both", axis="both", linestyle="--", alpha=0.65, zorder=0)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="lower right", fontsize=8.5)
    fig.text(0.01, -0.02, "*Partial run (scored on fixed n=35 denominator; see Table 5 for executed-only metrics).", fontsize=7.5, color=KU_GRAY)
    _save_both(fig, out_dir, "fig1_tier_r_pareto")


def _render_fig2_hybrid_lift(by_key: dict[str, dict[str, Any]], out_dir: Path) -> None:
    desired = [
        ("tier_s_500:A", "A"),
        ("tier_s_500:B", "B"),
        ("tier_s_500:C", "C"),
        ("tier_s_500:D", "D"),
        ("tier_s_500:E", "E"),
        ("tier_s_500:F1", "F1"),
        ("tier_s_500:F2", "F2"),
        ("tier_s_500:F3", "F3"),
        ("tier_s_500:F4", "F4"),
        ("tier_s_100:F5", "F5"),
        ("tier_s_100:G1_s100", "G1*"),
        ("tier_s_500:G5_s500", "G5"),
    ]
    present = [(by_key[k], lbl) for k, lbl in desired if k in by_key]
    labels = [lbl for _, lbl in present]
    raw_vals = [r["overall"]["hybrid_ablation"]["raw_schema_pass_rate"] * 100.0 for r, _ in present]
    hyb_vals = [
        r["overall"]["hybrid_ablation"]["post_hybrid_validity_rate"] * 100.0 for r, _ in present
    ]

    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    bars_raw = ax.bar(x - width / 2, raw_vals, width, color=KU_GRAY, label="Raw JSON Pass Rate")
    bars_hyb = ax.bar(x + width / 2, hyb_vals, width, color=KU_BLUE, label="Post-Hybrid ERP Validity")

    for i, (rv, hv) in enumerate(zip(raw_vals, hyb_vals, strict=True)):
        lift = hv - rv
        if lift >= 0.5:
            ax.text(
                x[i] + width / 2,
                min(102.5, hv + 1.8),
                f"+{lift:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color=KU_CRIMSON,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Quote Validity Rate (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Tier-S Hybrid Validation Pipeline Lift: Raw JSON vs. Post-Hybrid ERP Validity")
    ax.grid(True, axis="y", linestyle="--", alpha=0.7, zorder=0)
    ax.legend(handles=[bars_raw, bars_hyb], frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper left")
    fig.text(0.01, -0.02, "*G1 denotes n=100 stratified Tier-S subset (F5 also n=100).", fontsize=7.5, color=KU_GRAY)
    _save_both(fig, out_dir, "fig2_hybrid_ablation_lift")


def _plot_max_tokens_panel(ax: plt.Axes, by_key: dict[str, dict[str, Any]]) -> None:
    pairs = [
        ("B (0-shot, 2048)\nvs. E (QLoRA, 4096)", "tier_s_500:B", "tier_s_500:E"),
        ("F2\n(2500 -> 6144)", "tier_s_500:F2_max2500", "tier_s_500:F2"),
        ("F4\n(2500 -> 6144)", "tier_s_500:F4_max2500", "tier_s_500:F4"),
    ]
    labels, low_f1, high_f1 = [], [], []
    for lbl, k_lo, k_hi in pairs:
        if k_lo in by_key and k_hi in by_key:
            labels.append(lbl)
            low_f1.append(by_key[k_lo]["overall"]["fields"]["Manufacturer Part Number"]["f1"])
            high_f1.append(by_key[k_hi]["overall"]["fields"]["Manufacturer Part Number"]["f1"])

    x = np.arange(len(labels))
    w = 0.34
    ax.bar(x - w / 2, low_f1, w, color=KU_GRAY, label="Lower cap (2048 / 2500)")
    ax.bar(x + w / 2, high_f1, w, color=KU_BLUE, label="Higher cap (4096 / 6144)")
    for i, (lv, hv) in enumerate(zip(low_f1, high_f1, strict=True)):
        ax.text(x[i] - w / 2, lv + 0.015, f"{lv:.2f}", ha="center", fontsize=7.5)
        ax.text(x[i] + w / 2, hv + 0.015, f"{hv:.2f}", ha="center", fontsize=7.5, color=KU_BLUE, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Tier-S Micro MPN F1")
    ax.set_title("(a) Output Token Cap Cliff (Tier-S)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.7)
    ax.legend(frameon=True, fontsize=7.8, loc="upper center", ncol=2)


def _plot_modality_panel(ax: plt.Axes, by_key: dict[str, dict[str, Any]]) -> None:
    series = [
        ("F2 Text", "tier_r_35:F2", KU_GRAY, "--"),
        ("F2 Vision", "tier_r_35:F2-Vision", KU_BLUE, "-"),
        ("Cohere A Text", "tier_r_35:Cohere-Command-A-Text", KU_GOLD, "--"),
        ("Cohere A+ Vis", "tier_r_35:Cohere-Command-A-Plus-Vision", KU_CRIMSON, "-"),
    ]
    x = np.arange(len(_ARCH_ORDER))
    for lbl, key, color, ls in series:
        if key not in by_key:
            continue
        by_arch = by_key[key]["by_archetype"]
        ys = [
            by_arch[a]["fields"]["Manufacturer Part Number"]["f1"] if a in by_arch else 0.0
            for a in _ARCH_ORDER
        ]
        ax.plot(x, ys, marker="o", linewidth=2.0, linestyle=ls, color=color, label=lbl, markersize=6)

    ax.set_xticks(x)
    ax.set_xticklabels([_ARCH_LABELS[a] for a in _ARCH_ORDER])
    ax.set_ylim(-0.04, 1.08)
    ax.set_ylabel("Tier-R Micro MPN F1")
    ax.set_title("(b) OCR-Text vs. Native Vision by Archetype")
    ax.grid(True, axis="y", linestyle="--", alpha=0.7)
    ax.legend(frameon=True, fontsize=8, loc="lower left")


def _render_fig3_ablations(by_key: dict[str, dict[str, Any]], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.9))
    _plot_max_tokens_panel(ax1, by_key)
    _plot_modality_panel(ax2, by_key)
    fig.suptitle("Controlled Benchmark Ablations: Output Budget & Input Modality", fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_both(fig, out_dir, "fig3_controlled_ablations")


def _render_fig4_heatmap(by_key: dict[str, dict[str, Any]], out_dir: Path) -> None:
    ordered_keys = [
        "tier_r_35:G2",
        "tier_r_35:G3",
        "tier_r_35:G1-TierR",
        "tier_r_35:G8",
        "tier_r_35:G4",
        "tier_r_35:G5",
        "tier_r_35:G6",
        "tier_r_35:G7",
        "tier_r_35:G9",
        "tier_r_35:G10",
        "tier_r_35:Cohere-Command-A-Plus-Vision",
        "tier_r_35:Cohere-Command-A-Text",
        "tier_r_35:CF-Llama4-Scout",
        "tier_r_35:Groq-gpt-oss-120b",
        "tier_r_35:F2-Vision",
        "tier_r_35:F3",
    ]
    rows = [by_key[k] for k in ordered_keys if k in by_key]
    cols = ["MPN\nF1", "Qty\nF1", "Price\nF1", "PR#\nF1", "Ship\nF1", "1 − PR\nHalluc."]
    matrix = np.zeros((len(rows), len(cols)), dtype=np.float64)
    for i, r in enumerate(rows):
        fields = r["overall"]["fields"]
        matrix[i, 0] = fields["Manufacturer Part Number"]["f1"]
        matrix[i, 1] = fields["Qty"]["f1"]
        matrix[i, 2] = fields["Cost Price"]["f1"]
        matrix[i, 3] = fields["PR #"]["f1"]
        matrix[i, 4] = fields["shipping_cost"]["f1"]
        matrix[i, 5] = 1.0 - r["overall"]["pr_hallucination_rate"]

    fig, ax = plt.subplots(figsize=(9.6, 0.44 * len(rows) + 2.0))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "ku_div", [KU_CRIMSON, "#F8FAFC", KU_BLUE]
    )
    im = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, fontweight="bold", fontsize=8.8)
    ax.set_yticks(np.arange(len(rows)))
    y_labels = [
        (
            r["label"]
            if r["contender_id"].startswith(("CF-", "Groq-", "Cohere-"))
            else f"{r['contender_id']} — {r['label']}"
        )
        + ("*" if r["integrity"]["executed_ok"] < r["integrity"]["total_manifest_quotes"] else "")
        for r in rows
    ]
    ax.set_yticklabels(y_labels, fontsize=8.4)
    ax.set_title("Tier-R Cross-Family Field Specialization & PR# Abstention Heatmap", pad=12)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            txt_color = "white" if (val < 0.25 or val > 0.78) else DARK_TEXT
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=7.6)

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("Score (0.00 - 1.00)")
    fig.text(0.01, -0.02, "*Partial run (scored on fixed n=35 denominator).", fontsize=7.5, color=KU_GRAY)
    fig.tight_layout()
    _save_both(fig, out_dir, "fig4_frontier_field_heatmap")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render KU symposium figures from audit_summary.json.")
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    _configure_style()
    by_key = _index_contenders(summary)
    _render_fig1_pareto(summary, args.output_dir)
    _render_fig2_hybrid_lift(by_key, args.output_dir)
    _render_fig3_ablations(by_key, args.output_dir)
    _render_fig4_heatmap(by_key, args.output_dir)


if __name__ == "__main__":
    main()
