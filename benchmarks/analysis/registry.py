"""Verified contender, variance-triplet, and headline-pair registries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TierName = Literal[
    "tier1_local",
    "tier2_azure",
    "tier2b_free",
    "tier3_frontier",
    "routing_sweep",
]
SplitName = Literal["tier_s_500", "tier_s_100", "tier_r_35"]
ModalityName = Literal["local_ocr", "cloud_ocr_md", "page_jpegs", "native_pdf"]


@dataclass(frozen=True)
class ContenderSpec:
    """Metadata and relative prediction path for one benchmark contender."""

    contender_id: str
    label: str
    tier: TierName
    split: SplitName
    modality: ModalityName
    max_tokens: int | None
    path: str


@dataclass(frozen=True)
class VarianceSpec:
    """Metadata and 3-pass prediction paths for TARa@3 determinism audits."""

    contender_id: str
    label: str
    split: SplitName
    paths: tuple[str, str, str]
    tier: TierName = "tier2_azure"
    modality: ModalityName = "cloud_ocr_md"
    max_tokens: int | None = 6144


@dataclass(frozen=True)
class HeadlinePair:
    """Paired statistical comparison between contender A and contender B."""

    pair_id: str
    split_group: Literal["tier_r", "tier_s"]
    label: str
    contender_a: str
    contender_b: str
    key_a: str
    key_b: str


def _tier_s_entries() -> list[ContenderSpec]:
    return [
        ContenderSpec(
            "A",
            "Docling Heuristic",
            "tier1_local",
            "tier_s_500",
            "local_ocr",
            None,
            "benchmarks/runs/synthetic/kaggle/k1_ocr_text_timeout_check/contender_a_docling_predictions.jsonl",
        ),
        ContenderSpec(
            "B",
            "Qwen2.5-7B Zero-Shot",
            "tier1_local",
            "tier_s_500",
            "local_ocr",
            2048,
            "benchmarks/runs/synthetic/kaggle/k1_ocr_text_timeout_check/contender_b_qwen7b_predictions.jsonl",
        ),
        ContenderSpec(
            "C",
            "Qwen2.5-VL-3B Zero-Shot",
            "tier1_local",
            "tier_s_500",
            "page_jpegs",
            2048,
            "benchmarks/runs/synthetic/kaggle/k2_vlm_zeroshot/contender_c_vlm3b_predictions.jsonl",
        ),
        ContenderSpec(
            "D",
            "Qwen2.5-VL-7B Zero-Shot",
            "tier1_local",
            "tier_s_500",
            "page_jpegs",
            2048,
            "benchmarks/runs/synthetic/modal/k2b_vlm_7b/contender_d_vlm7b_predictions.jsonl",
        ),
        ContenderSpec(
            "E",
            "Qwen2.5-7B QLoRA",
            "tier1_local",
            "tier_s_500",
            "local_ocr",
            4096,
            "benchmarks/runs/synthetic/kaggle/k3_qlora/contender_e_qlora_predictions.jsonl",
        ),
        ContenderSpec(
            "F1",
            "Azure Doc Intel",
            "tier2_azure",
            "tier_s_500",
            "cloud_ocr_md",
            None,
            "benchmarks/runs/synthetic/azure/contender_azure_doc_intel_predictions.jsonl",
        ),
        ContenderSpec(
            "F2",
            "Azure GPT-4.1-mini (6144)",
            "tier2_azure",
            "tier_s_500",
            "cloud_ocr_md",
            6144,
            "benchmarks/runs/synthetic/azure/contender_azure_gpt_4_1_mini_predictions.jsonl",
        ),
        ContenderSpec(
            "F2_max2500",
            "Azure GPT-4.1-mini (2500)",
            "tier2_azure",
            "tier_s_500",
            "cloud_ocr_md",
            2500,
            "benchmarks/runs/synthetic/azure/contender_azure_gpt_4_1_mini_max2500_predictions.jsonl",
        ),
        ContenderSpec(
            "F3",
            "Azure gpt-oss-120b",
            "tier2_azure",
            "tier_s_500",
            "cloud_ocr_md",
            6144,
            "benchmarks/runs/synthetic/azure/contender_azure_gpt_oss_120b_predictions.jsonl",
        ),
        ContenderSpec(
            "F4",
            "Azure Llama-3.3-70B (6144)",
            "tier2_azure",
            "tier_s_500",
            "cloud_ocr_md",
            6144,
            "benchmarks/runs/synthetic/azure/contender_azure_llama_3_3_70b_predictions.jsonl",
        ),
        ContenderSpec(
            "F4_max2500",
            "Azure Llama-3.3-70B (2500)",
            "tier2_azure",
            "tier_s_500",
            "cloud_ocr_md",
            2500,
            "benchmarks/runs/synthetic/azure/contender_azure_llama_3_3_70b_max2500_predictions.jsonl",
        ),
        ContenderSpec(
            "F5",
            "Azure Phi-4-Multimodal",
            "tier2_azure",
            "tier_s_100",
            "page_jpegs",
            2048,
            "benchmarks/runs/synthetic/azure/contender_azure_phi_4_multimodal_variance_predictions.jsonl",
        ),
        ContenderSpec(
            "G1_s100",
            "Gemini 3.8 Flash (n=100)",
            "tier3_frontier",
            "tier_s_100",
            "page_jpegs",
            8000,
            "benchmarks/runs/synthetic/kaggle/g1_frontier_v1/kbench_frontier/google__gemini-3.8-flash_predictions.jsonl",
        ),
        ContenderSpec(
            "G3_s500",
            "Gemini 3.5 Flash-Lite",
            "tier3_frontier",
            "tier_s_500",
            "native_pdf",
            16384,
            "benchmarks/runs/synthetic/gemini/contender_gemini_3_5_flash_lite_predictions.jsonl",
        ),
        ContenderSpec(
            "G5_s500",
            "GPT-6 Luna",
            "tier3_frontier",
            "tier_s_500",
            "page_jpegs",
            8000,
            "benchmarks/runs/synthetic/kaggle/gpt6_luna_tier_s_v6/kbench_frontier/openai__gpt-6-luna_tier_s_predictions.jsonl",
        ),
    ]


def _tier_r_entries() -> list[ContenderSpec]:
    return [
        ContenderSpec(
            "F1",
            "Azure Doc Intel",
            "tier2_azure",
            "tier_r_35",
            "cloud_ocr_md",
            None,
            "benchmarks/runs/real_world/azure/contender_azure_doc_intel_predictions.jsonl",
        ),
        ContenderSpec(
            "F2",
            "Azure GPT-4.1-mini Text",
            "tier2_azure",
            "tier_r_35",
            "cloud_ocr_md",
            6144,
            "benchmarks/runs/real_world/azure/contender_azure_gpt_4_1_mini_predictions.jsonl",
        ),
        ContenderSpec(
            "F2-Vision",
            "Azure GPT-4.1-mini Vision",
            "tier2_azure",
            "tier_r_35",
            "page_jpegs",
            6144,
            "benchmarks/runs/real_world/azure/contender_azure_gpt_4_1_mini_vision_predictions.jsonl",
        ),
        ContenderSpec(
            "F2-Native-PDF",
            "Azure GPT-4.1-mini Native PDF",
            "tier2_azure",
            "tier_r_35",
            "native_pdf",
            6144,
            "benchmarks/runs/real_world/azure/contender_azure_gpt_4_1_mini_native_pdf_predictions.jsonl",
        ),
        ContenderSpec(
            "F3",
            "Azure gpt-oss-120b",
            "tier2_azure",
            "tier_r_35",
            "cloud_ocr_md",
            6144,
            "benchmarks/runs/real_world/azure/contender_azure_gpt_oss_120b_predictions.jsonl",
        ),
        ContenderSpec(
            "F4",
            "Azure Llama-3.3-70B",
            "tier2_azure",
            "tier_r_35",
            "cloud_ocr_md",
            4096,
            "benchmarks/runs/real_world/azure/contender_azure_llama_3_3_70b_predictions.jsonl",
        ),
        ContenderSpec(
            "F5-Text",
            "Azure Phi-4-MM Text",
            "tier2_azure",
            "tier_r_35",
            "cloud_ocr_md",
            2048,
            "benchmarks/runs/real_world/azure/contender_azure_phi_4_multimodal_predictions.jsonl",
        ),
        ContenderSpec(
            "F5-Vision",
            "Azure Phi-4-MM Vision",
            "tier2_azure",
            "tier_r_35",
            "page_jpegs",
            2048,
            "benchmarks/runs/real_world/azure/contender_azure_phi_4_multimodal_vision_predictions.jsonl",
        ),
        ContenderSpec(
            "CF-Llama4-Scout",
            "CF Llama-4-Scout-17B",
            "tier2b_free",
            "tier_r_35",
            "cloud_ocr_md",
            4096,
            "benchmarks/runs/real_world/cloudflare/contender_cf_llama_4_scout_17b_16e_instruct_predictions.jsonl",
        ),
        ContenderSpec(
            "CF-Mistral-Small-3.1-24B",
            "CF Mistral-Small-3.1-24B",
            "tier2b_free",
            "tier_r_35",
            "cloud_ocr_md",
            4096,
            "benchmarks/runs/real_world/cloudflare/contender_cf_mistral_small_3_1_24b_instruct_predictions.jsonl",
        ),
        ContenderSpec(
            "Groq-gpt-oss-120b",
            "Groq gpt-oss-120b",
            "tier2b_free",
            "tier_r_35",
            "cloud_ocr_md",
            6144,
            "benchmarks/runs/real_world/groq/contender_groq_gpt_oss_120b_predictions.jsonl",
        ),
        ContenderSpec(
            "Cohere-Command-A-Text",
            "Cohere Command A Text",
            "tier2b_free",
            "tier_r_35",
            "cloud_ocr_md",
            8000,
            "benchmarks/runs/real_world/cohere/contender_cohere_command_a_03_2025_text_predictions.jsonl",
        ),
        ContenderSpec(
            "Cohere-Command-A-Plus-Vision",
            "Cohere Command A+ Vision",
            "tier2b_free",
            "tier_r_35",
            "page_jpegs",
            12096,
            "benchmarks/runs/real_world/cohere/contender_cohere_command_a_plus_05_2026_vision_predictions.jsonl",
        ),
        ContenderSpec(
            "Cohere-Command-A-Vision",
            "Cohere Command A Vision",
            "tier2b_free",
            "tier_r_35",
            "page_jpegs",
            8000,
            "benchmarks/runs/real_world/cohere/contender_cohere_command_a_vision_07_2025_vision_predictions.jsonl",
        ),
        ContenderSpec(
            "G1-TierR",
            "Gemini 3.8 Flash",
            "tier3_frontier",
            "tier_r_35",
            "native_pdf",
            16384,
            "benchmarks/runs/real_world/gemini/contender_gemini_3_8_flash_predictions.jsonl",
        ),
        ContenderSpec(
            "G2",
            "Gemini Helium",
            "tier3_frontier",
            "tier_r_35",
            "native_pdf",
            16384,
            "benchmarks/runs/real_world/gemini/contender_gemini_helium_predictions.jsonl",
        ),
        ContenderSpec(
            "G3",
            "Gemini 3.5 Flash-Lite",
            "tier3_frontier",
            "tier_r_35",
            "native_pdf",
            16384,
            "benchmarks/runs/real_world/gemini/contender_gemini_3_5_flash_lite_predictions.jsonl",
        ),
        ContenderSpec(
            "G3-Text",
            "Gemini 3.5 Flash-Lite Text",
            "tier3_frontier",
            "tier_r_35",
            "local_ocr",
            16384,
            "benchmarks/runs/real_world/gemini/contender_gemini_3_5_flash_lite_text_predictions.jsonl",
        ),
        ContenderSpec(
            "G4",
            "Claude Sonnet 5",
            "tier3_frontier",
            "tier_r_35",
            "page_jpegs",
            8000,
            "benchmarks/runs/real_world/kaggle/claude_sonnet_v3/kbench_frontier/anthropic__claude-sonnet-5@default_predictions.jsonl",
        ),
        ContenderSpec(
            "G4-Native-PDF",
            "Claude Sonnet 5 Native PDF",
            "tier3_frontier",
            "tier_r_35",
            "native_pdf",
            8000,
            "benchmarks/runs/real_world/openrouter/contender_openrouter_anthropic_claude_sonnet_5_native_pdf_predictions.jsonl",
        ),
        ContenderSpec(
            "G5",
            "GPT-6 Luna",
            "tier3_frontier",
            "tier_r_35",
            "page_jpegs",
            8000,
            "benchmarks/runs/real_world/kaggle/openai_gpt6_v5/kbench_frontier/openai__gpt-6-luna_predictions.jsonl",
        ),
        ContenderSpec(
            "G5-Native-PDF",
            "GPT-6 Luna Native PDF",
            "tier3_frontier",
            "tier_r_35",
            "native_pdf",
            8000,
            "benchmarks/runs/real_world/openrouter/contender_openrouter_openai_gpt_6_luna_native_pdf_predictions.jsonl",
        ),
        ContenderSpec(
            "G6",
            "GPT-6.2 Sol",
            "tier3_frontier",
            "tier_r_35",
            "page_jpegs",
            8000,
            "benchmarks/runs/real_world/kaggle/openai_gpt6_v5/kbench_frontier/openai__gpt-6.2-sol_predictions.jsonl",
        ),
        ContenderSpec(
            "G7",
            "GPT-6.3 Astra",
            "tier3_frontier",
            "tier_r_35",
            "page_jpegs",
            8000,
            "benchmarks/runs/real_world/kaggle/openai_gpt6_v5/kbench_frontier/openai__gpt-6.3-astra_predictions.jsonl",
        ),
        ContenderSpec(
            "G8",
            "Claude Opus 5.5",
            "tier3_frontier",
            "tier_r_35",
            "page_jpegs",
            8000,
            "benchmarks/runs/real_world/kaggle/multi_lab_v7/kbench_frontier/anthropic__claude-opus-5-5@default_predictions.jsonl",
        ),
        ContenderSpec(
            "G9",
            "Gemini 4 Neon",
            "tier3_frontier",
            "tier_r_35",
            "page_jpegs",
            8000,
            "benchmarks/runs/real_world/kaggle/multi_lab_v7/kbench_frontier/google__gemini-4-neon_predictions.jsonl",
        ),
        ContenderSpec(
            "G10",
            "Grok 4.7",
            "tier3_frontier",
            "tier_r_35",
            "page_jpegs",
            8000,
            "benchmarks/runs/real_world/kaggle/multi_lab_v7/kbench_frontier/xai__grok-4.7_predictions.jsonl",
        ),
        ContenderSpec(
            "gemini-3.1-flash-lite",
            "Gemini 3.1 Flash-Lite",
            "routing_sweep",
            "tier_r_35",
            "native_pdf",
            16384,
            "benchmarks/runs/real_world/gemini/contender_gemini_3_1_flash_lite_predictions.jsonl",
        ),
        ContenderSpec(
            "gemini-3.1-flash-lite-text",
            "Gemini 3.1 Flash-Lite Text",
            "routing_sweep",
            "tier_r_35",
            "local_ocr",
            16384,
            "benchmarks/runs/real_world/gemini/contender_gemini_3_1_flash_lite_text_predictions.jsonl",
        ),
        ContenderSpec(
            "gemma-4-31b-it",
            "Gemma 4 31B IT",
            "routing_sweep",
            "tier_r_35",
            "native_pdf",
            16384,
            "benchmarks/runs/real_world/gemini/contender_gemini_gemma_4_31b_it_predictions.jsonl",
        ),
        ContenderSpec(
            "E",
            "Qwen2.5-7B QLoRA",
            "tier1_local",
            "tier_r_35",
            "local_ocr",
            4096,
            "benchmarks/runs/real_world/colab/k3b_qlora_tier_r/contender_e_qlora_tier_r_predictions.jsonl",
        ),
        ContenderSpec(
            "B",
            "Qwen2.5-7B Zero-Shot",
            "tier1_local",
            "tier_r_35",
            "local_ocr",
            4096,
            "benchmarks/runs/real_world/colab/k3b_qlora_tier_r/contender_b_qwen7b_tier_r_predictions.jsonl",
        ),
        ContenderSpec(
            "OR-Haiku-5.5-NativePDF",
            "Claude Haiku 5.5 Native PDF",
            "routing_sweep",
            "tier_r_35",
            "native_pdf",
            8000,
            "benchmarks/runs/real_world/openrouter/contender_openrouter_anthropic_claude_haiku_5_5_native_pdf_predictions.jsonl",
        ),
        ContenderSpec(
            "OR-Mistral-5-Flash-Vision",
            "Mistral 5 Flash Vision",
            "routing_sweep",
            "tier_r_35",
            "page_jpegs",
            8192,
            "benchmarks/runs/real_world/openrouter/contender_openrouter_mistralai_mistral_5_flash_vision_predictions.jsonl",
        ),
        ContenderSpec(
            "OR-Llama4-Maverick-Vision",
            "Llama 4 Maverick Vision",
            "routing_sweep",
            "tier_r_35",
            "page_jpegs",
            8192,
            "benchmarks/runs/real_world/openrouter/contender_openrouter_meta_llama_llama_4_maverick_vision_predictions.jsonl",
        ),
        ContenderSpec(
            "OR-Llama4-Maverick-Text",
            "Llama 4 Maverick Text",
            "routing_sweep",
            "tier_r_35",
            "cloud_ocr_md",
            8192,
            "benchmarks/runs/real_world/openrouter/contender_openrouter_meta_llama_llama_4_maverick_text_predictions.jsonl",
        ),
        ContenderSpec(
            "OR-DeepSeek-V4.1-Flash-Text",
            "DeepSeek V4.1 Flash Text",
            "routing_sweep",
            "tier_r_35",
            "cloud_ocr_md",
            8192,
            "benchmarks/runs/real_world/openrouter/contender_openrouter_deepseek_deepseek_v4_1_flash_1214_text_predictions.jsonl",
        ),
        ContenderSpec(
            "OR-Qwen3.8-27B-Vision",
            "Qwen 3.8 27B Vision",
            "routing_sweep",
            "tier_r_35",
            "page_jpegs",
            8192,
            "benchmarks/runs/real_world/openrouter/contender_openrouter_qwen_qwen3_8_27b_vision_predictions.jsonl",
        ),
    ]


def registry_key(spec: ContenderSpec) -> str:
    """Return unique dictionary key distinguishing Tier-S vs Tier-R shared IDs."""
    return f"{spec.split}:{spec.contender_id}"


CONTENDER_REGISTRY: tuple[ContenderSpec, ...] = tuple(_tier_s_entries() + _tier_r_entries())

VARIANCE_SPECS: tuple[VarianceSpec, ...] = (
    VarianceSpec(
        "F2",
        "Azure GPT-4.1-mini Text",
        "tier_s_100",
        (
            "benchmarks/runs/synthetic/azure/contender_azure_gpt_4_1_mini_variance_var_p1_predictions.jsonl",
            "benchmarks/runs/synthetic/azure/contender_azure_gpt_4_1_mini_variance_var_p2_predictions.jsonl",
            "benchmarks/runs/synthetic/azure/contender_azure_gpt_4_1_mini_variance_var_p3_predictions.jsonl",
        ),
    ),
    VarianceSpec(
        "F3",
        "Azure gpt-oss-120b",
        "tier_s_100",
        (
            "benchmarks/runs/synthetic/azure/contender_azure_gpt_oss_120b_variance_var_p1_predictions.jsonl",
            "benchmarks/runs/synthetic/azure/contender_azure_gpt_oss_120b_variance_var_p2_predictions.jsonl",
            "benchmarks/runs/synthetic/azure/contender_azure_gpt_oss_120b_variance_var_p3_predictions.jsonl",
        ),
    ),
    VarianceSpec(
        "F2",
        "Azure GPT-4.1-mini Text",
        "tier_r_35",
        (
            "benchmarks/runs/real_world/azure/contender_azure_gpt_4_1_mini_var_p1_predictions.jsonl",
            "benchmarks/runs/real_world/azure/contender_azure_gpt_4_1_mini_var_p2_predictions.jsonl",
            "benchmarks/runs/real_world/azure/contender_azure_gpt_4_1_mini_var_p3_predictions.jsonl",
        ),
    ),
    VarianceSpec(
        "F3",
        "Azure gpt-oss-120b",
        "tier_r_35",
        (
            "benchmarks/runs/real_world/azure/contender_azure_gpt_oss_120b_var_p1_predictions.jsonl",
            "benchmarks/runs/real_world/azure/contender_azure_gpt_oss_120b_var_p2_predictions.jsonl",
            "benchmarks/runs/real_world/azure/contender_azure_gpt_oss_120b_var_p3_predictions.jsonl",
        ),
    ),
    VarianceSpec(
        "G5-Native-PDF",
        "GPT-6 Luna Native PDF",
        "tier_r_35",
        (
            "benchmarks/runs/real_world/openrouter/contender_openrouter_openai_gpt_6_luna_native_pdf_var_p1_predictions.jsonl",
            "benchmarks/runs/real_world/openrouter/contender_openrouter_openai_gpt_6_luna_native_pdf_var_p2_predictions.jsonl",
            "benchmarks/runs/real_world/openrouter/contender_openrouter_openai_gpt_6_luna_native_pdf_var_p3_predictions.jsonl",
        ),
        tier="tier3_frontier",
        modality="native_pdf",
        max_tokens=8000,
    ),
    VarianceSpec(
        "G3",
        "Gemini 3.5 Flash-Lite",
        "tier_r_35",
        (
            "benchmarks/runs/real_world/gemini/contender_gemini_3_5_flash_lite_var_p1_predictions.jsonl",
            "benchmarks/runs/real_world/gemini/contender_gemini_3_5_flash_lite_var_p2_predictions.jsonl",
            "benchmarks/runs/real_world/gemini/contender_gemini_3_5_flash_lite_var_p3_predictions.jsonl",
        ),
        tier="tier3_frontier",
        modality="native_pdf",
        max_tokens=16384,
    ),
    VarianceSpec(
        "gemini-3.1-flash-lite",
        "Gemini 3.1 Flash-Lite",
        "tier_r_35",
        (
            "benchmarks/runs/real_world/gemini/contender_gemini_3_1_flash_lite_var_p1_predictions.jsonl",
            "benchmarks/runs/real_world/gemini/contender_gemini_3_1_flash_lite_var_p2_predictions.jsonl",
            "benchmarks/runs/real_world/gemini/contender_gemini_3_1_flash_lite_var_p3_predictions.jsonl",
        ),
        tier="routing_sweep",
        modality="native_pdf",
        max_tokens=16384,
    ),
)

HEADLINE_PAIRS: tuple[HeadlinePair, ...] = (
    HeadlinePair(
        "tier_r_f2_vision_vs_text",
        "tier_r",
        "F2-Vision vs. F2",
        "F2-Vision",
        "F2",
        "tier_r_35:F2-Vision",
        "tier_r_35:F2",
    ),
    HeadlinePair(
        "tier_r_f2_native_pdf_vs_vision",
        "tier_r",
        "F2-Native-PDF vs. F2-Vision",
        "F2-Native-PDF",
        "F2-Vision",
        "tier_r_35:F2-Native-PDF",
        "tier_r_35:F2-Vision",
    ),
    HeadlinePair(
        "tier_r_f2_native_pdf_vs_text",
        "tier_r",
        "F2-Native-PDF vs. F2",
        "F2-Native-PDF",
        "F2",
        "tier_r_35:F2-Native-PDF",
        "tier_r_35:F2",
    ),
    HeadlinePair(
        "tier_r_g4_native_pdf_vs_jpegs",
        "tier_r",
        "G4-Native-PDF vs. G4",
        "G4-Native-PDF",
        "G4",
        "tier_r_35:G4-Native-PDF",
        "tier_r_35:G4",
    ),
    HeadlinePair(
        "tier_r_g5_native_pdf_vs_jpegs",
        "tier_r",
        "G5-Native-PDF vs. G5",
        "G5-Native-PDF",
        "G5",
        "tier_r_35:G5-Native-PDF",
        "tier_r_35:G5",
    ),
    HeadlinePair(
        "tier_r_g3_native_pdf_vs_text",
        "tier_r",
        "G3 (native_pdf) vs. G3-Text (local_ocr)",
        "G3",
        "G3-Text",
        "tier_r_35:G3",
        "tier_r_35:G3-Text",
    ),
    HeadlinePair(
        "tier_r_g31_native_pdf_vs_text",
        "tier_r",
        "gemini-3.1-flash-lite (native_pdf) vs. gemini-3.1-flash-lite-text (local_ocr)",
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite-text",
        "tier_r_35:gemini-3.1-flash-lite",
        "tier_r_35:gemini-3.1-flash-lite-text",
    ),
    HeadlinePair(
        "tier_r_g2_vs_g3",
        "tier_r",
        "G2 (gemini-helium) vs. G3 (gemini-3.5-flash-lite)",
        "G2",
        "G3",
        "tier_r_35:G2",
        "tier_r_35:G3",
    ),
    HeadlinePair(
        "tier_r_cf_scout_vs_f2_vision",
        "tier_r",
        "CF-Llama4-Scout vs. F2-Vision",
        "CF-Llama4-Scout",
        "F2-Vision",
        "tier_r_35:CF-Llama4-Scout",
        "tier_r_35:F2-Vision",
    ),
    HeadlinePair(
        "tier_r_g8_vs_g4",
        "tier_r",
        "G8 (claude-opus-5-5) vs. G4 (claude-sonnet-5)",
        "G8",
        "G4",
        "tier_r_35:G8",
        "tier_r_35:G4",
    ),
    HeadlinePair(
        "tier_r_g5_vs_g7",
        "tier_r",
        "G5 (gpt-6-luna) vs. G7 (gpt-6.3-astra)",
        "G5",
        "G7",
        "tier_r_35:G5",
        "tier_r_35:G7",
    ),
    HeadlinePair(
        "tier_r_cohere_plus_vision_vs_text",
        "tier_r",
        "Cohere-Command-A-Plus-Vision vs. Cohere-Command-A-Text",
        "Cohere-Command-A-Plus-Vision",
        "Cohere-Command-A-Text",
        "tier_r_35:Cohere-Command-A-Plus-Vision",
        "tier_r_35:Cohere-Command-A-Text",
    ),
    HeadlinePair(
        "tier_r_e_vs_b",
        "tier_r",
        "E (QLoRA) vs. B (Zero-Shot)",
        "E",
        "B",
        "tier_r_35:E",
        "tier_r_35:B",
    ),
    HeadlinePair(
        "tier_r_maverick_vision_vs_text",
        "tier_r",
        "OR-Llama4-Maverick-Vision vs. OR-Llama4-Maverick-Text",
        "OR-Llama4-Maverick-Vision",
        "OR-Llama4-Maverick-Text",
        "tier_r_35:OR-Llama4-Maverick-Vision",
        "tier_r_35:OR-Llama4-Maverick-Text",
    ),
    HeadlinePair(
        "tier_s_e_vs_b",
        "tier_s",
        "E (QLoRA) vs. B (zero-shot)",
        "E",
        "B",
        "tier_s_500:E",
        "tier_s_500:B",
    ),
    HeadlinePair(
        "tier_s_g5_vs_f2",
        "tier_s",
        "G5_s500 (gpt-6-luna) vs. F2 (gpt-4.1-mini)",
        "G5_s500",
        "F2",
        "tier_s_500:G5_s500",
        "tier_s_500:F2",
    ),
    HeadlinePair(
        "tier_s_f2_6144_vs_2500",
        "tier_s",
        "F2 (6144) vs. F2_max2500",
        "F2",
        "F2_max2500",
        "tier_s_500:F2",
        "tier_s_500:F2_max2500",
    ),
)
