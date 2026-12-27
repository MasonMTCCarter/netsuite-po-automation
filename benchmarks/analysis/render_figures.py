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
    "G3": (0, 14, "center"),
    "G3-Text": (8, -14, "left"),
    "F2": (-10, -8, "right"),
    "F2-Vision": (-10, 18, "right"),
    "F2-Native-PDF": (8, 22, "left"),
    "G5": (-10, -10, "right"),
    "G5-Native-PDF": (8, 34, "left"),
    "F1": (9, -4, "left"),
    "G6": (9, -18, "left"),
    "G7": (-9, -12, "right"),
    "G8": (-10, 16, "right"),
    "G4": (0, 22, "center"),
    "G4-Native-PDF": (6, 26, "left"),
    "CF-Mistral-Small-3.1-24B": (12, 16, "left"),
    "Cohere-Command-A-Text": (0, -78, "center"),
    "F4": (-8, -32, "right"),
    "G10": (4, -46, "left"),
    "Cohere-Command-A-Plus-Vision": (-6, -58, "right"),
    "Groq-gpt-oss-120b": (10, -28, "left"),
    "G2": (-8, 22, "right"),
    "CF-Llama4-Scout": (10, 22, "left"),
    "G9": (14, -4, "left"),
    "Cohere-Command-A-Vision": (10, -8, "left"),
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
        ).replace("CF-Llama4-Scout", "CF-Scout").replace(
            "CF-Mistral-Small-3.1-24B", "CF-Mistral"
        ).replace("-Native-PDF", "-PDF")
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
        ("tier_s_500:G3_s500", "G3"),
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
        "tier_r_35:G3-Text",
        "tier_r_35:G1-TierR",
        "tier_r_35:G8",
        "tier_r_35:G4-Native-PDF",
        "tier_r_35:G4",
        "tier_r_35:G5",
        "tier_r_35:G5-Native-PDF",
        "tier_r_35:G6",
        "tier_r_35:G7",
        "tier_r_35:G9",
        "tier_r_35:G10",
        "tier_r_35:Cohere-Command-A-Plus-Vision",
        "tier_r_35:Cohere-Command-A-Text",
        "tier_r_35:CF-Llama4-Scout",
        "tier_r_35:CF-Mistral-Small-3.1-24B",
        "tier_r_35:Groq-gpt-oss-120b",
        "tier_r_35:F2-Native-PDF",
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


def _top_pr_grounding_rows(guardrail: dict[str, Any], limit: int = 10) -> list[dict[str, Any]]:
    rows = [
        r
        for r in guardrail.get("contenders", [])
        if r.get("split") == "tier_r_35"
        and r["guardrail_a_modes"]["alnum_norm"]["before"]["n4_hallucination_quotes"] > 0
    ]
    rows.sort(
        key=lambda r: r["guardrail_a_modes"]["alnum_norm"]["before"]["n4_hallucination_rate"],
        reverse=True,
    )
    return rows[:limit]


def _plot_pr_grounding_metric(
    ax: plt.Axes,
    rows: list[dict[str, Any]],
    *,
    metric_key: str,
    scale: float,
    ylabel: str,
    title: str,
    ylim: tuple[float, float] | None = None,
    legend_loc: str = "upper right",
) -> None:
    if not rows:
        ax.text(0.5, 0.5, "No Tier-R PR# hallucinations", ha="center", va="center")
        ax.set_title(title)
        return
    labels = [r["contender_id"] for r in rows]
    bef = [r["guardrail_a_modes"]["alnum_norm"]["before"][metric_key] * scale for r in rows]
    aft_strict = [r["guardrail_a_modes"]["strict"]["after"][metric_key] * scale for r in rows]
    aft_alnum = [r["guardrail_a_modes"]["alnum_norm"]["after"][metric_key] * scale for r in rows]
    aft_tok = [r["guardrail_a_modes"]["token_all"]["after"][metric_key] * scale for r in rows]
    x = np.arange(len(labels))
    w = 0.2
    ax.bar(x - 1.5 * w, bef, w, color=KU_CRIMSON, label="Before")
    ax.bar(x - 0.5 * w, aft_strict, w, color=KU_BLUE, label="strict")
    ax.bar(x + 0.5 * w, aft_alnum, w, color=KU_GOLD, label="alnum_norm")
    ax.bar(x + 1.5 * w, aft_tok, w, color=KU_GRAY, label="token_all")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=7.3)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, axis="y", linestyle="--", alpha=0.65)
    ax.legend(frameon=True, fontsize=7.2, ncol=2, loc=legend_loc)


def _plot_evb_taxonomy_panel(ax: plt.Axes, guardrail: dict[str, Any]) -> None:
    forensics = guardrail.get("e_vs_b_forensics", {})
    fe = forensics.get("tier_r_E")
    fb = forensics.get("tier_r_B")
    if not fe or not fb:
        ax.text(0.5, 0.5, "E vs B forensics unavailable", ha="center", va="center")
        ax.set_title("(c) Contender E vs. B MPN Error Taxonomy")
        return
    bucket_labels = {
        "blank_omitted": "Blank / Omitted",
        "vendor_sku_or_wrong_column": "Vendor SKU / Wrong Col",
        "truncation_or_affix_drift": "Truncation / Affix",
        "format_or_char_mutation": "Format / Char Mutation",
        "hallucinated_or_synthetic_drift": "Hallucinated / Synth Drift",
        "item_count_or_alignment_drop": "Row Count / Align Drop",
    }
    buckets = list(fe["buckets"].keys())
    y = np.arange(len(buckets))
    h = 0.36
    e_counts = [fe["buckets"][b]["count"] for b in buckets]
    b_counts = [fb["buckets"][b]["count"] for b in buckets]
    ax.barh(y + h / 2, e_counts, h, color=KU_CRIMSON, label=f"E QLoRA (n={fe['total_errors']}, F1={fe['mpn_f1']:.3f})")
    ax.barh(y - h / 2, b_counts, h, color=KU_BLUE, label=f"B Zero-Shot (n={fb['total_errors']}, F1={fb['mpn_f1']:.3f})")
    for i, (ec, bc) in enumerate(zip(e_counts, b_counts, strict=True)):
        if ec > 0:
            ax.text(ec + 0.8, y[i] + h / 2, str(ec), va="center", fontsize=7.5, color=KU_CRIMSON)
        if bc > 0:
            ax.text(bc + 0.8, y[i] - h / 2, str(bc), va="center", fontsize=7.5, color=KU_BLUE)
    ax.set_yticks(y)
    ax.set_yticklabels([bucket_labels.get(b, b) for b in buckets], fontsize=8.0)
    ax.set_xlabel("Error Count (Item-Level MPN Mismatches + Drops)")
    ax.set_title("(c) Contender E vs. B MPN Failure Taxonomy")
    ax.set_xlim(0, max(max(e_counts, default=1), max(b_counts, default=1)) * 1.18 + 2)
    ax.grid(True, axis="x", linestyle="--", alpha=0.65)
    ax.legend(frameon=True, fontsize=7.4, loc="lower right")


def _render_fig_guardrail_counterfactual(guardrail: dict[str, Any], out_dir: Path) -> None:
    rows = _top_pr_grounding_rows(guardrail, limit=10)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.4))
    _plot_pr_grounding_metric(
        ax1,
        rows,
        metric_key="n4_hallucination_rate",
        scale=100.0,
        ylabel="PR# Hallucination Rate N4 (%)",
        title="(a) PR# Hallucination N4 (3 Modes)",
        ylim=(0.0, 52.0),
        legend_loc="upper right",
    )
    _plot_pr_grounding_metric(
        ax2,
        rows,
        metric_key="pr_f1",
        scale=1.0,
        ylabel="PR# Micro F1",
        title="(b) PR# Micro F1 (3 Modes)",
        ylim=(0.45, 0.92),
        legend_loc="upper left",
    )
    _plot_evb_taxonomy_panel(ax3, guardrail)
    fig.suptitle("Issue #2: Counterfactual PR# Guardrail & Synthetic-to-Real Collapse Forensics", fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_both(fig, out_dir, "fig_guardrail_counterfactual")


def _plot_cascade_policy_points(ax: plt.Axes, cascade: dict[str, Any]) -> None:
    policy_styles: dict[str, tuple[str, str, str]] = {
        "confidence_only": (KU_GRAY, "o", "Confidence-only"),
        "structural_guardrail": (KU_GOLD, "s", "Structural guardrail"),
        "archetype_plus_structural": (KU_BLUE, "^", "Archetype + structural"),
        "hybrid_or": (KU_CRIMSON, "D", "Hybrid OR"),
    }
    seen: set[str] = set()
    for pair in cascade.get("pairs", []):
        if pair.get("tier2_mean_cost_usd") is None:
            continue
        for pt in pair.get("policies", []):
            pol = pt["policy"]
            if pol not in policy_styles or pt.get("blended_cost_per_quote") is None:
                continue
            color, marker, lbl = policy_styles[pol]
            ax.scatter(
                float(pt["blended_cost_per_quote"]) * 1000.0,
                float(pt["blended_mpn_f1"]),
                c=color,
                marker=marker,
                s=26,
                alpha=0.58,
                edgecolors="none",
                label=lbl if pol not in seen else None,
                zorder=2,
            )
            seen.add(pol)


def _plot_cascade_baselines(ax: plt.Axes, cascade: dict[str, Any]) -> None:
    seen_t1 = False
    seen_t2 = False
    seen_t2_ids: set[str] = set()
    seen_t1_ids: set[str] = set()
    for pair in cascade.get("pairs", []):
        if pair.get("tier2_mean_cost_usd") is None:
            continue
        b1 = pair["baseline_tier1_only"]
        if pair["tier1_id"] not in seen_t1_ids and b1.get("blended_cost_per_quote") is not None:
            seen_t1_ids.add(pair["tier1_id"])
            ax.scatter(
                float(b1["blended_cost_per_quote"]) * 1000.0,
                float(b1["blended_mpn_f1"]),
                c="#0F172A",
                marker="X",
                s=52,
                label="Tier-1 solo" if not seen_t1 else None,
                zorder=4,
            )
            seen_t1 = True
        b2 = pair["standalone_tier2"]
        if pair["tier2_id"] not in seen_t2_ids and b2.get("blended_cost_per_quote") is not None:
            seen_t2_ids.add(pair["tier2_id"])
            x2 = float(b2["blended_cost_per_quote"]) * 1000.0
            y2 = float(b2["blended_mpn_f1"])
            ax.scatter(
                x2,
                y2,
                c="#16A34A",
                marker="*",
                s=130,
                label="Tier-2 solo" if not seen_t2 else None,
                zorder=5,
            )
            dx, dy, ha = (8, -10, "left") if pair["tier2_id"] == "G5-Native-PDF" else (-8, -12, "right")
            ax.annotate(pair["tier2_id"], (x2, y2), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, ha=ha)
            seen_t2 = True


def _render_fig_cascade_pareto(cascade: dict[str, Any], out_dir: Path) -> None:
    if cascade.get("skipped"):
        return
    fig, ax = plt.subplots(figsize=(10.2, 6.0))
    _plot_cascade_policy_points(ax, cascade)
    _plot_cascade_baselines(ax, cascade)

    frontier = cascade.get("pareto_frontier_cost", [])
    if frontier:
        fx = [float(p["blended_cost_per_quote"]) * 1000.0 for p in frontier]
        fy = [float(p["blended_mpn_f1"]) for p in frontier]
        ax.plot(fx, fy, color="#0F172A", linewidth=2.0, linestyle="-", label="Deployable Pareto frontier", zorder=6)

    oracle = cascade.get("oracle_frontier_cost", [])
    if oracle:
        ox = [float(p["blended_cost_per_quote"]) * 1000.0 for p in oracle]
        oy = [float(p["blended_mpn_f1"]) for p in oracle]
        ax.plot(ox, oy, color=KU_BLUE, linewidth=1.6, linestyle="--", marker="^", markersize=5, label="Oracle ceiling frontier", zorder=5)

    ax.set_xlabel("Blended API Cost per 1,000 Quotes (USD, logged OpenRouter + $0 free/local)")
    ax.set_ylabel("Tier-R Micro MPN F1")
    ax.set_title("Issue #3: Offline Two-Stage Cascade Routing Pareto Frontier (Tier-R, n=35)")
    ax.set_ylim(0.75, 1.01)
    ax.grid(True, linestyle="--", alpha=0.65, zorder=0)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0, loc="lower right")
    fig.text(
        0.01,
        -0.02,
        "Note: Only cost-logged Tier-2 contenders (G4-Native-PDF, G5-Native-PDF) appear on USD axis; G7/G8/G9 tracked on latency frontier in JSON.",
        fontsize=7.4,
        color=KU_GRAY,
    )
    _save_both(fig, out_dir, "fig_cascade_pareto")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render KU symposium figures from audit_summary.json.")
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--guardrail-json", type=Path, default=None)
    parser.add_argument("--cascade-json", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    _configure_style()
    by_key = _index_contenders(summary)
    _render_fig1_pareto(summary, args.output_dir)
    _render_fig2_hybrid_lift(by_key, args.output_dir)
    _render_fig3_ablations(by_key, args.output_dir)
    _render_fig4_heatmap(by_key, args.output_dir)
    if args.guardrail_json is not None and args.guardrail_json.exists():
        guardrail = json.loads(args.guardrail_json.read_text(encoding="utf-8"))
        _render_fig_guardrail_counterfactual(guardrail, args.output_dir)
    if args.cascade_json is not None and args.cascade_json.exists():
        cascade = json.loads(args.cascade_json.read_text(encoding="utf-8"))
        _render_fig_cascade_pareto(cascade, args.output_dir)


if __name__ == "__main__":
    main()
