from __future__ import annotations

from pathlib import Path

from .bootstrap import ROOT


ARTIFACTS_DIR = ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
SAMPLES_DIR = ARTIFACTS_DIR / "samples"
DATA_DIR = ROOT / "data"
MPLCONFIG_DIR = ROOT / ".matplotlib"
PACKAGED_DATASET_PATH = DATA_DIR / "tiny_shakespeare_subset.txt"

