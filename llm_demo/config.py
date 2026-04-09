from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RunConfig:
    mode_name: str
    dataset_char_limit: int
    batch_size: int
    block_size: int
    n_embed: int
    n_head: int
    n_layer: int
    dropout: float
    learning_rate: float
    weight_decay: float
    epochs: int
    steps_per_epoch: int
    eval_batches: int
    generate_tokens: int
    seed: int


def build_config(mode: str) -> RunConfig:
    if mode == "underfit":
        return RunConfig(
            mode_name="underfit",
            dataset_char_limit=12000,
            batch_size=16,
            block_size=64,
            n_embed=64,
            n_head=4,
            n_layer=1,
            dropout=0.10,
            learning_rate=3e-4,
            weight_decay=1e-4,
            epochs=2,
            steps_per_epoch=25,
            eval_batches=8,
            generate_tokens=80,
            seed=7,
        )
    if mode == "overfit":
        return RunConfig(
            mode_name="overfit",
            dataset_char_limit=5000,
            batch_size=16,
            block_size=64,
            n_embed=128,
            n_head=4,
            n_layer=3,
            dropout=0.00,
            learning_rate=4e-4,
            weight_decay=0.0,
            epochs=6,
            steps_per_epoch=45,
            eval_batches=10,
            generate_tokens=100,
            seed=7,
        )
    return RunConfig(
        mode_name="normal",
        dataset_char_limit=18000,
        batch_size=16,
        block_size=64,
        n_embed=96,
        n_head=4,
        n_layer=2,
        dropout=0.10,
        learning_rate=3e-4,
        weight_decay=1e-4,
        epochs=4,
        steps_per_epoch=35,
        eval_batches=10,
        generate_tokens=90,
        seed=7,
    )

