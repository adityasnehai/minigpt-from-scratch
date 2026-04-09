# Mini GPT Fundamentals Demo

Compact PyTorch project for training a small decoder-only Transformer from scratch on a tiny text dataset.

## Project Layout

```text
mini-gpt-fundamentals-demo/
  llm_demo/
    analysis.py
    cli.py
    config.py
    data.py
    model.py
    reporting.py
    system.py
    training.py
  data/
  artifacts/
  mini_gpt_demo.py
  pyproject.toml
  requirements.txt
  setup.ps1
```

## Setup

```powershell
cd "a:\AI Projects\mini-gpt-fundamentals-demo"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you want to keep dependencies isolated in the repo without relying on the virtual environment, use the local package folders:

```powershell
python -m pip install --no-user --target ".python_packages" -r requirements.txt
python -m pip install --no-user --target ".python_packages_cuda" torch --index-url https://download.pytorch.org/whl/cu128
```

## Run

```powershell
python mini_gpt_demo.py --mode normal
python mini_gpt_demo.py --mode underfit
python mini_gpt_demo.py --mode overfit
```

Optional flags:

```powershell
python mini_gpt_demo.py --mode normal --data-source local
python mini_gpt_demo.py --mode normal --device cpu
```

## Outputs

Generated files are written to:

- `artifacts/plots/`
- `artifacts/metrics/`
- `artifacts/samples/`

## Dataset

The default dataset is a small packaged subset of Tiny Shakespeare stored in `data/tiny_shakespeare_subset.txt`. The script can also fall back to `data/local_fallback.txt`.
