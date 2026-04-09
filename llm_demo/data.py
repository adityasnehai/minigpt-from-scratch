from __future__ import annotations

from typing import Dict, Sequence, Tuple
from urllib.error import URLError
from urllib.request import urlopen

import torch

from .paths import DATA_DIR, MPLCONFIG_DIR, PACKAGED_DATASET_PATH, PLOTS_DIR, METRICS_DIR, SAMPLES_DIR


FALLBACK_TEXT = """
From fairest creatures we desire increase,
That thereby beauty's rose might never die,
But as the riper should by time decease,
His tender heir might bear his memory.

The capital of France is Paris.
The sun rises in the east.
Two plus two equals four.

Once upon a time there was a learner training a tiny language model.
The model could sound smooth before it became truly reliable.
Train loss measures how well it fits seen text.
Validation loss checks whether that learning also helps on held-out text.
""".strip()

DATASET_NAME = "Tiny Shakespeare subset"
DATASET_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def ensure_directories() -> None:
    for directory in (PLOTS_DIR, METRICS_DIR, SAMPLES_DIR, DATA_DIR, MPLCONFIG_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def clean_text(raw_text: str) -> str:
    lines = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("*** START OF") or stripped.startswith("*** END OF"):
            continue
        lines.append(stripped)
    return "\n".join(lines).replace("\r", "")


def fetch_web_text(max_chars: int) -> str:
    with urlopen(DATASET_URL, timeout=10) as response:
        raw_text = response.read().decode("utf-8", errors="ignore")
    return clean_text(raw_text)[:max_chars]


def load_local_text() -> str:
    fallback_path = DATA_DIR / "local_fallback.txt"
    if fallback_path.exists():
        return fallback_path.read_text(encoding="utf-8")
    return FALLBACK_TEXT


def load_packaged_dataset(max_chars: int) -> str | None:
    if PACKAGED_DATASET_PATH.exists():
        return PACKAGED_DATASET_PATH.read_text(encoding="utf-8")[:max_chars]
    return None


def load_text_dataset(data_source: str, max_chars: int) -> Tuple[str, str]:
    if data_source == "local":
        return load_local_text()[:max_chars], "local"

    packaged = load_packaged_dataset(max_chars)
    if packaged is not None:
        return packaged, DATASET_NAME

    if data_source == "web":
        return fetch_web_text(max_chars), DATASET_NAME

    try:
        return fetch_web_text(max_chars), DATASET_NAME
    except (URLError, TimeoutError, OSError):
        return load_local_text()[:max_chars], "local"


def build_tokenizer(text: str) -> Tuple[Dict[str, int], Dict[int, str]]:
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def preview_text(text: str, max_chars: int = 240) -> str:
    compact = text.replace("\n", " ")
    return compact[:max_chars] + ("..." if len(compact) > max_chars else "")


def encode_text(text: str, stoi: Dict[str, int]) -> torch.Tensor:
    return torch.tensor([stoi[ch] for ch in text], dtype=torch.long)


def decode_tokens(tokens: Sequence[int], itos: Dict[int, str]) -> str:
    return "".join(itos[int(token)] for token in tokens)


def train_val_split(data: torch.Tensor, split_ratio: float = 0.9) -> Tuple[torch.Tensor, torch.Tensor]:
    split_idx = int(len(data) * split_ratio)
    return data[:split_idx], data[split_idx:]


def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - block_size - 1
    if max_start <= 0:
        raise ValueError("Dataset is too small for the configured block size.")
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[start : start + block_size] for start in starts])
    y = torch.stack([data[start + 1 : start + block_size + 1] for start in starts])
    return x.to(device), y.to(device)

