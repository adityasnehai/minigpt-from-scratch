from __future__ import annotations

import argparse
import time

import torch

from .bootstrap import ROOT
from .analysis import fit_diagnosis, plot_curves, save_metrics_csv, save_qualitative_analysis
from .config import build_config
from .data import build_tokenizer, clean_text, encode_text, ensure_directories, load_text_dataset, train_val_split
from .model import MiniGPT, count_parameters
from .reporting import print_run_footer, print_run_header, save_run_summary
from .system import resolve_device, set_seed
from .training import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tiny decoder-only Transformer from scratch.")
    parser.add_argument("--mode", choices=["normal", "underfit", "overfit"], default="normal")
    parser.add_argument("--data-source", choices=["auto", "web", "local"], default="auto")
    parser.add_argument("--device", default="auto", help="auto, cuda, or cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = build_config(args.mode)
    ensure_directories()
    set_seed(config.seed)
    device = resolve_device(args.device)

    dataset_text, dataset_source = load_text_dataset(args.data_source, config.dataset_char_limit)
    dataset_text = clean_text(dataset_text)
    stoi, itos = build_tokenizer(dataset_text)
    data = encode_text(dataset_text, stoi)
    train_data, val_data = train_val_split(data)

    if len(val_data) <= config.block_size + 1:
        raise ValueError("Validation split is too small. Increase dataset_char_limit or reduce block_size.")

    model = MiniGPT(vocab_size=len(stoi), config=config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    print_run_header(config, dataset_source, dataset_text, len(stoi), train_data, val_data, stoi, device, model)
    start_time = time.time()
    metrics = train_model(model, optimizer, train_data, val_data, stoi, itos, config, device)
    elapsed_seconds = time.time() - start_time

    metrics_path = save_metrics_csv(metrics, config.mode_name)
    plot_paths = plot_curves(metrics, config.mode_name)
    analysis_csv_path, analysis_txt_path = save_qualitative_analysis(model, stoi, itos, device, config)
    diagnosis = fit_diagnosis(metrics)

    summary = {
        "mode": config.mode_name,
        "dataset_source": dataset_source,
        "characters_used": len(dataset_text),
        "vocab_size": len(stoi),
        "device": str(device),
        "model_parameters": count_parameters(model),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "diagnosis": diagnosis,
        "metrics_csv": str(metrics_path.relative_to(ROOT)),
        "plot_paths": [str(path.relative_to(ROOT)) for path in plot_paths],
        "analysis_csv": str(analysis_csv_path.relative_to(ROOT)),
        "analysis_txt": str(analysis_txt_path.relative_to(ROOT)),
    }
    summary_path = save_run_summary(summary, config.mode_name)
    print_run_footer(metrics_path, analysis_csv_path, summary_path, elapsed_seconds, diagnosis)


if __name__ == "__main__":
    main()
