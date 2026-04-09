from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import torch

from .data import preview_text
from .model import count_parameters
from .paths import METRICS_DIR, PLOTS_DIR, ROOT, SAMPLES_DIR
from .system import format_gib, get_system_ram_bytes


def format_millions(count: int) -> str:
    return f"{count / 1_000_000:.3f}M"


def print_run_header(config, dataset_source, dataset_text, vocab_size, train_data, val_data, stoi, device, model) -> None:
    vocab_preview = "".join(sorted(stoi.keys())[:20]).replace("\n", "\\n")
    print("=" * 70)
    print("Mini GPT Demo")
    print("=" * 70)
    print(f"Mode: {config.mode_name}")
    print(f"Dataset source: {dataset_source}")
    print(f"Characters used: {len(dataset_text)}")
    print(f"Dataset preview: {preview_text(dataset_text)}")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Vocabulary preview: {vocab_preview}")
    print(f"Train tokens: {len(train_data)}")
    print(f"Validation tokens: {len(val_data)}")
    print(f"Device: {device}")
    print(f"System RAM: {format_gib(get_system_ram_bytes())}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"GPU VRAM: {format_gib(torch.cuda.get_device_properties(0).total_memory)}")
    parameter_count = count_parameters(model)
    print(f"Model parameters: {parameter_count:,} ({format_millions(parameter_count)})")
    print(
        "Config: "
        f"layers={config.n_layer}, embed={config.n_embed}, heads={config.n_head}, "
        f"block_size={config.block_size}, batch_size={config.batch_size}, epochs={config.epochs}"
    )
    print("Artifacts:")
    print(f"  plots -> {PLOTS_DIR.relative_to(ROOT)}")
    print(f"  metrics -> {METRICS_DIR.relative_to(ROOT)}")
    print(f"  samples -> {SAMPLES_DIR.relative_to(ROOT)}")
    print("-" * 70)


def save_run_summary(summary: Dict[str, object], mode_name: str) -> Path:
    output_path = METRICS_DIR / f"run_summary_{mode_name}.json"
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return output_path


def print_run_footer(metrics_path: Path, analysis_csv_path: Path, summary_path: Path, elapsed_seconds: float, diagnosis: str) -> None:
    print("-" * 70)
    print(f"Saved metrics: {metrics_path.relative_to(ROOT)}")
    print(f"Saved qualitative analysis: {analysis_csv_path.relative_to(ROOT)}")
    print(f"Saved summary: {summary_path.relative_to(ROOT)}")
    print(f"Runtime: {elapsed_seconds:.2f} seconds")
    print(f"Diagnosis: {diagnosis}")
