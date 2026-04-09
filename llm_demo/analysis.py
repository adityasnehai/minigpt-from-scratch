from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import torch

from .config import RunConfig
from .data import decode_tokens
from .paths import METRICS_DIR, PLOTS_DIR, SAMPLES_DIR


QUALITATIVE_PROMPTS = [
    "The capital of France is",
    "2 + 2 =",
    "Once upon a time",
    "The sun rises in the",
    "Quantum entanglement tastes like",
]


def save_metrics_csv(metrics: List[Dict[str, float]], mode_name: str) -> Path:
    output_path = METRICS_DIR / f"metrics_{mode_name}.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_loss", "perplexity"])
        writer.writeheader()
        writer.writerows(metrics)
    return output_path


def plot_curves(metrics: List[Dict[str, float]], mode_name: str) -> List[Path]:
    epochs = [row["epoch"] for row in metrics]
    train_losses = [row["train_loss"] for row in metrics]
    val_losses = [row["val_loss"] for row in metrics]
    perplexities = [row["perplexity"] for row in metrics]

    chart_specs = [
        ("train_loss", train_losses, "Train Loss vs Epoch", "Loss"),
        ("val_loss", val_losses, "Validation Loss vs Epoch", "Loss"),
        ("perplexity", perplexities, "Perplexity vs Epoch", "Perplexity"),
    ]

    saved_paths: List[Path] = []
    for name, values, title, ylabel in chart_specs:
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, values, marker="o")
        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        output_path = PLOTS_DIR / f"{name}_{mode_name}.png"
        plt.savefig(output_path, dpi=150)
        plt.close()
        saved_paths.append(output_path)
    return saved_paths


def generate_text(
    model,
    prompt: str,
    stoi: Dict[str, int],
    itos: Dict[int, str],
    device: torch.device,
    max_new_tokens: int,
) -> str:
    safe_prompt = "".join(ch for ch in prompt if ch in stoi) or "T"
    context = torch.tensor([[stoi[ch] for ch in safe_prompt]], dtype=torch.long, device=device)
    output = model.generate(context, max_new_tokens=max_new_tokens)[0].tolist()
    return decode_tokens(output, itos)


def write_checkpoint_sample(
    epoch: int,
    model,
    stoi: Dict[str, int],
    itos: Dict[int, str],
    device: torch.device,
    config: RunConfig,
) -> None:
    prompts = ["Once upon a time", "The capital of France is"]
    lines = [f"Epoch {epoch} checkpoint samples", "=" * 40]
    for prompt in prompts:
        generated = generate_text(model, prompt, stoi, itos, device, config.generate_tokens)
        lines.extend([f"Prompt: {prompt}", generated, ""])
    (SAMPLES_DIR / f"checkpoint_epoch_{epoch:02d}.txt").write_text("\n".join(lines), encoding="utf-8")


def repeated_ngram_fraction(text: str, n: int = 3) -> float:
    tokens = text.split()
    if len(tokens) < n:
        return 0.0
    ngrams = [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    unique_count = len(set(ngrams))
    return 1.0 - (unique_count / max(1, len(ngrams)))


def label_prompt_output(prompt: str, generated_text: str) -> str:
    lower_text = generated_text.lower()
    if len(lower_text.strip()) < len(prompt.strip()) + 2:
        return "repetitive_or_nonsensical"
    if repeated_ngram_fraction(generated_text) > 0.35:
        return "repetitive_or_nonsensical"
    if prompt == "The capital of France is":
        return "correct" if "paris" in lower_text else "hallucinated"
    if prompt == "2 + 2 =":
        return "correct" if "4" in lower_text or "four" in lower_text else "hallucinated"
    if prompt == "The sun rises in the":
        return "correct" if "east" in lower_text else "hallucinated"
    if prompt == "Once upon a time":
        return "partially_correct"
    return "hallucinated"


def save_qualitative_analysis(
    model,
    stoi: Dict[str, int],
    itos: Dict[int, str],
    device: torch.device,
    config: RunConfig,
) -> Tuple[Path, Path]:
    rows: List[Dict[str, str]] = []
    sample_lines = ["Qualitative Prompt Evaluation", "=" * 40, ""]

    for prompt in QUALITATIVE_PROMPTS:
        generated = generate_text(model, prompt, stoi, itos, device, config.generate_tokens)
        label = label_prompt_output(prompt, generated)
        rows.append(
            {
                "prompt": prompt,
                "generated_text": generated.replace("\n", "\\n"),
                "auto_label": label,
                "manual_review": "",
            }
        )
        sample_lines.extend([f"Prompt: {prompt}", f"Label: {label}", generated, ""])

    csv_path = METRICS_DIR / f"qualitative_analysis_{config.mode_name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["prompt", "generated_text", "auto_label", "manual_review"])
        writer.writeheader()
        writer.writerows(rows)

    txt_path = SAMPLES_DIR / f"qualitative_samples_{config.mode_name}.txt"
    txt_path.write_text("\n".join(sample_lines), encoding="utf-8")
    return csv_path, txt_path


def fit_diagnosis(metrics: List[Dict[str, float]]) -> str:
    first = metrics[0]
    last = metrics[-1]
    train_improvement = first["train_loss"] - last["train_loss"]
    val_improvement = first["val_loss"] - last["val_loss"]
    gap = last["val_loss"] - last["train_loss"]

    if train_improvement < 0.15 and val_improvement < 0.15:
        return "likely underfitting"
    if gap > 0.40 and val_improvement < train_improvement * 0.6:
        return "likely overfitting"
    return "reasonable fit"

