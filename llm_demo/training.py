from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch

from .analysis import write_checkpoint_sample
from .config import RunConfig
from .data import get_batch


@torch.no_grad()
def estimate_loss(
    model,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    config: RunConfig,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    losses: Dict[str, List[float]] = {"train": [], "val": []}
    for split_name, split_data in (("train", train_data), ("val", val_data)):
        for _ in range(config.eval_batches):
            xb, yb = get_batch(split_data, config.batch_size, config.block_size, device)
            _, loss = model(xb, yb)
            losses[split_name].append(float(loss.item()))
    return sum(losses["train"]) / len(losses["train"]), sum(losses["val"]) / len(losses["val"])


def train_model(
    model,
    optimizer: torch.optim.Optimizer,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    stoi,
    itos,
    config: RunConfig,
    device: torch.device,
) -> List[Dict[str, float]]:
    metrics: List[Dict[str, float]] = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        for _ in range(config.steps_per_epoch):
            xb, yb = get_batch(train_data, config.batch_size, config.block_size, device)
            _, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        train_loss, val_loss = estimate_loss(model, train_data, val_data, config, device)
        metrics.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "perplexity": round(math.exp(min(val_loss, 20.0)), 6),
            }
        )
        latest = metrics[-1]
        print(
            f"Epoch {epoch:02d}/{config.epochs} | "
            f"train_loss={latest['train_loss']:.4f} | "
            f"val_loss={latest['val_loss']:.4f} | "
            f"perplexity={latest['perplexity']:.2f}"
        )
        write_checkpoint_sample(epoch, model, stoi, itos, device, config)
    return metrics

